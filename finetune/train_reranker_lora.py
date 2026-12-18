"""
Pure PyTorch + PEFT LoRA fine-tuning script for Cross-Encoder Reranker
(`AITeamVN/Vietnamese_Reranker` / `BAAI/bge-reranker-v2-m3`).

Why Listwise Cross-Entropy + Calibrated BCE?
  - Each training group has 1 positive article + K hard negatives (same-law + TF-IDF).
  - Listwise Cross-Entropy (`F.cross_entropy(logits, target=0)`) directly optimizes
    ranking order (MRR@10, Recall@1, Recall@5, nDCG@10).
  - A light BCEWithLogitsLoss term (`bce_weight=0.1`) keeps `sigmoid(logit)` well-calibrated
    because `FlagReranker(..., normalize=True)` feeds sigmoid scores into the bot's
    6-signal Confidence Gate.

After training, merges LoRA weights into the base model (`merge_and_unload()`) so the
output directory is a 100% drop-in replacement for `FlagReranker(model_path)`.

Usage:
    python finetune/train_reranker_lora.py \
        --train-file data/finetune/reranker_train.jsonl \
        --dev-file data/finetune/reranker_dev.jsonl \
        --test-file data/finetune/reranker_test.jsonl \
        --output-dir outputs/vietnamese-reranker-legal-lora
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.bench_metrics import mrr_at_k, ndcg_at_k, recall_at_k

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ── Pure PyTorch Loss & Dataset Utilities (CPU-testable) ─────────────────────


def compute_ranking_loss(
    group_logits: torch.Tensor,
    temperature: float = 1.0,
    bce_weight: float = 0.1,
) -> torch.Tensor:
    """
    Hybrid ranking loss for cross-encoder reranker.

    Args:
        group_logits: shape (batch_size, group_size) where index 0 is the positive
            passage and indices 1..group_size-1 are hard negatives.
        temperature: softmax temperature for listwise cross-entropy.
        bce_weight: weight of calibrated pointwise BCE term (keeps sigmoid scores
            well-separated for the Confidence Gate).
    """
    if group_logits.ndim != 2 or group_logits.size(1) < 2:
        raise ValueError(f"Expected 2D group_logits with >=2 passages, got {tuple(group_logits.shape)}")

    batch_size = group_logits.size(0)
    targets = torch.zeros(batch_size, dtype=torch.long, device=group_logits.device)
    listwise_loss = F.cross_entropy(group_logits / temperature, targets)

    if bce_weight <= 0.0:
        return listwise_loss

    bce_targets = torch.zeros_like(group_logits)
    bce_targets[:, 0] = 1.0
    # Balance positive vs K negatives so BCE doesn't collapse all logits negative
    pos_weight = torch.tensor(float(group_logits.size(1) - 1), device=group_logits.device)
    bce_loss = F.binary_cross_entropy_with_logits(group_logits, bce_targets, pos_weight=pos_weight)
    return listwise_loss + bce_weight * bce_loss


class RerankerGroupDataset(Dataset):
    """Loads JSONL groups: each item has 1 positive + K hard negatives."""

    def __init__(self, jsonl_path: Path, max_negatives: int = 7):
        self.groups: List[Dict] = []
        with Path(jsonl_path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                negs = rec["negatives"][:max_negatives]
                if not negs:
                    continue
                self.groups.append({
                    "query": rec["query"],
                    "passages": [rec["positive"], *negs],
                })
        if not self.groups:
            raise RuntimeError(f"No valid training groups in {jsonl_path}")
        logger.info("Loaded %d reranker training groups from %s", len(self.groups), jsonl_path.name)

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, idx: int) -> Dict:
        return self.groups[idx]


def make_group_collate_fn(tokenizer, max_length: int = 512):
    """Flatten (B, G) query-passage pairs into one tokenized batch + group_size."""
    def collate(batch: List[Dict]) -> Dict:
        group_size = len(batch[0]["passages"])
        queries: List[str] = []
        passages: List[str] = []
        for item in batch:
            # Ensure uniform group_size within a batch
            ps = item["passages"][:group_size]
            while len(ps) < group_size:
                ps.append(ps[-1])
            for p in ps:
                queries.append(item["query"])
                passages.append(p)

        enc = tokenizer(
            queries,
            passages,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["batch_size"] = len(batch)
        enc["group_size"] = group_size
        return enc

    return collate


# ── Evaluation (Recall@{1,5,10}, MRR@10, nDCG@10) ───────────────────────────


@torch.no_grad()
def evaluate_reranker(
    model,
    tokenizer,
    eval_path: Path,
    device: torch.device,
    compute_dtype: torch.dtype,
    max_length: int = 512,
    eval_batch_size: int = 64,
) -> Dict[str, float]:
    """Evaluate cross-encoder on a candidate-pool JSONL (`reranker_dev` / `reranker_test`)."""
    model.eval()
    rows = [
        json.loads(line)
        for line in Path(eval_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    metrics_acc = {"recall@1": 0.0, "recall@5": 0.0, "recall@10": 0.0, "mrr@10": 0.0, "ndcg@10": 0.0}
    n = len(rows)

    for rec in rows:
        query = rec["query"]
        cands = rec["candidates"]
        relevant = {(r[0], r[1]) for r in rec["relevant_ids"]}

        scores: List[float] = []
        for start in range(0, len(cands), eval_batch_size):
            chunk = cands[start : start + eval_batch_size]
            enc = tokenizer(
                [query] * len(chunk),
                [c["passage"] for c in chunk],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
                logits = model(**enc).logits.squeeze(-1)
            scores.extend(logits.float().cpu().tolist())

        ranked = [c for _, c in sorted(zip(scores, cands), key=lambda t: t[0], reverse=True)]
        ranked_ids = [(c["law_id"], c["article_id"]) for c in ranked[:10]]

        metrics_acc["recall@1"] += recall_at_k(ranked_ids, relevant, 1)
        metrics_acc["recall@5"] += recall_at_k(ranked_ids, relevant, 5)
        metrics_acc["recall@10"] += recall_at_k(ranked_ids, relevant, 10)
        metrics_acc["mrr@10"] += mrr_at_k(ranked_ids, relevant, 10)
        metrics_acc["ndcg@10"] += ndcg_at_k(ranked_ids, relevant, 10)

    model.train()
    return {k: round(v / max(n, 1), 4) for k, v in metrics_acc.items()}


# ── Main Training Loop ───────────────────────────────────────────────────────


def train(args: argparse.Namespace) -> Dict:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    logger.info("Device: %s (%s) | compute_dtype: %s", device, gpu_name, compute_dtype)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=1,
        torch_dtype=compute_dtype if device.type == "cuda" else torch.float32,
    ).to(device)

    # 1. Measure Step 0 Baseline BEFORE attaching LoRA
    logger.info("Evaluating Step 0 (Base %s) on dev...", args.model)
    base_dev = evaluate_reranker(
        model, tokenizer, args.dev_file, device, compute_dtype,
        max_length=args.max_length, eval_batch_size=args.eval_batch_size,
    )
    logger.info("Step 0 Base DEV: %s", base_dev)

    base_test: Optional[Dict[str, float]] = None
    if args.test_file and args.test_file.exists():
        base_test = evaluate_reranker(
            model, tokenizer, args.test_file, device, compute_dtype,
            max_length=args.max_length, eval_batch_size=args.eval_batch_size,
        )
        logger.info("Step 0 Base TEST (held-out): %s", base_test)

    # 2. Attach LoRA to all XLM-RoBERTa linear layers + keep classifier head trainable
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["query", "key", "value", "dense"],
        modules_to_save=["classifier"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 3. DataLoader + Optimizer + Cosine Schedule
    train_ds = RerankerGroupDataset(args.train_file, max_negatives=args.num_negatives)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_group_collate_fn(tokenizer, max_length=args.max_length),
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_opt_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    out_dir = Path(args.output_dir)
    best_adapter_dir = out_dir / "best_adapter"
    merged_dir = out_dir / "merged_model"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_mrr = base_dev["mrr@10"]
    history: List[Dict] = [{"epoch": 0.0, "step": 0, "dev": base_dev}]
    global_opt_step = 0
    start_time = time.time()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        micro_count = 0

        for micro_step, batch in enumerate(train_loader, 1):
            bs = batch.pop("batch_size")
            gs = batch.pop("group_size")
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
                logits = model(**batch).logits.view(bs, gs)
                loss = compute_ranking_loss(logits, temperature=args.temperature, bce_weight=args.bce_weight)
                scaled_loss = loss / args.grad_accum

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"NaN/Inf loss at epoch {epoch}, micro_step {micro_step}")

            scaler.scale(scaled_loss).backward()
            running_loss += loss.item()
            micro_count += 1

            is_update = (micro_step % args.grad_accum == 0) or (micro_step == len(train_loader))
            if not is_update:
                continue

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_opt_step += 1
            if global_opt_step % args.log_every == 0 or global_opt_step == total_opt_steps:
                avg_loss = running_loss / max(micro_count, 1)
                logger.info(
                    "Epoch %d/%d | Step %d/%d | train_loss=%.4f | lr=%.2e",
                    epoch, args.epochs, global_opt_step, total_opt_steps,
                    avg_loss, scheduler.get_last_lr()[0],
                )
                running_loss = 0.0
                micro_count = 0

        # End-of-epoch evaluation on dev
        dev_metrics = evaluate_reranker(
            model, tokenizer, args.dev_file, device, compute_dtype,
            max_length=args.max_length, eval_batch_size=args.eval_batch_size,
        )
        logger.info("==> Epoch %d DEV: %s (best_mrr@10=%.4f)", epoch, dev_metrics, best_mrr)
        history.append({"epoch": float(epoch), "step": global_opt_step, "dev": dev_metrics})

        if dev_metrics["mrr@10"] >= best_mrr:
            best_mrr = dev_metrics["mrr@10"]
            model.save_pretrained(best_adapter_dir)
            tokenizer.save_pretrained(best_adapter_dir)
            logger.info("Saved new best LoRA adapter -> %s", best_adapter_dir)

    # 4. Reload best adapter (if saved), merge into standalone FlagReranker model, & evaluate held-out test
    if best_adapter_dir.exists():
        from peft import PeftModel
        base_clean = AutoModelForSequenceClassification.from_pretrained(
            args.model,
            num_labels=1,
            torch_dtype=compute_dtype if device.type == "cuda" else torch.float32,
        ).to(device)
        best_peft = PeftModel.from_pretrained(base_clean, str(best_adapter_dir))
        merged = best_peft.merge_and_unload()
    else:
        merged = model.merge_and_unload()

    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    logger.info("Saved merged drop-in FlagReranker model -> %s", merged_dir)

    lora_test: Optional[Dict[str, float]] = None
    if args.test_file and args.test_file.exists():
        lora_test = evaluate_reranker(
            merged, tokenizer, args.test_file, device, compute_dtype,
            max_length=args.max_length, eval_batch_size=args.eval_batch_size,
        )
        logger.info("Final LoRA TEST (held-out): %s", lora_test)

    elapsed_min = (time.time() - start_time) / 60.0
    summary = {
        "base_model": args.model,
        "gpu": gpu_name,
        "compute_dtype": str(compute_dtype),
        "train_groups": len(train_ds),
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "base_dev": base_dev,
        "best_dev_mrr10": best_mrr,
        "base_test": base_test,
        "lora_test": lora_test,
        "elapsed_minutes": round(elapsed_min, 2),
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Done in %.2f min!", elapsed_min)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PyTorch + LoRA Cross-Encoder Reranker training")
    p.add_argument("--model", type=str, default="AITeamVN/Vietnamese_Reranker")
    p.add_argument("--train-file", type=Path, required=True)
    p.add_argument("--dev-file", type=Path, required=True)
    p.add_argument("--test-file", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/vietnamese-reranker-legal-lora"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2, help="Query groups per micro-batch (each group has 1+K pairs)")
    p.add_argument("--grad-accum", type=int, default=8, help="Effective batch size = batch_size * grad_accum")
    p.add_argument("--num-negatives", type=int, default=7)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--bce-weight", type=float, default=0.1)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    train(build_arg_parser().parse_args())
