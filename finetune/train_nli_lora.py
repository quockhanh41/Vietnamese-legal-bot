"""
Pure PyTorch + PEFT LoRA fine-tuning script for Vietnamese Legal NLI
(`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` or `mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`).

Trains 3-class NLI (`entailment`, `neutral`, `contradiction`) on Vietnamese legal
article-claim pairs, preserves the exact native `id2label`/`label2id` mapping so the
merged model is a 100% drop-in replacement for `HallucinationVerifier` (`NLI_MODEL`).

Tracks RAG-critical metrics at Step 0 (Base) and after every epoch:
  - accuracy, macro_f1
  - per-class F1 & recall (entailment, neutral, contradiction)
  - false_contradiction_rate (% of true entailments wrongly flagged as contradiction)

Usage:
    python finetune/train_nli_lora.py \
        --train-file data/finetune/nli/nli_train.jsonl \
        --dev-file data/finetune/nli/nli_dev.jsonl \
        --test-file data/finetune/nli/nli_test.jsonl \
        --output-dir outputs/mdeberta-legal-nli-v1
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

CANONICAL_LABELS = ("entailment", "neutral", "contradiction")


# ── Pure PyTorch Metrics & Dataset (CPU-testable) ────────────────────────────


def normalize_label2id(raw_label2id: Dict[str, int]) -> Dict[str, int]:
    """Normalize model.config.label2id keys to lowercase canonical NLI labels."""
    norm = {k.lower(): int(v) for k, v in raw_label2id.items()}
    for lbl in CANONICAL_LABELS:
        if lbl not in norm:
            raise ValueError(f"Model label2id missing {lbl!r}: {raw_label2id}")
    return {lbl: norm[lbl] for lbl in CANONICAL_LABELS}


def compute_nli_metrics(
    y_true: List[int],
    y_pred: List[int],
    label2id: Dict[str, int],
) -> Dict[str, float]:
    """Compute accuracy, macro-F1, per-class recall/F1, and false-contradiction rate."""
    n = len(y_true)
    if n == 0:
        raise ValueError("Empty evaluation predictions")

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    metrics: Dict[str, float] = {"accuracy": round(correct / n, 4)}

    f1s: List[float] = []
    for lbl in CANONICAL_LABELS:
        cid = label2id[lbl]
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cid and p == cid)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cid and p == cid)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cid and p != cid)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        metrics[f"{lbl}_recall"] = round(rec, 4)
        metrics[f"{lbl}_f1"] = round(f1, 4)

    metrics["macro_f1"] = round(sum(f1s) / len(f1s), 4)

    # RAG false-refusal killer metric: true entailment misclassified as contradiction
    ent_id = label2id["entailment"]
    con_id = label2id["contradiction"]
    total_ent = sum(1 for t in y_true if t == ent_id)
    false_con = sum(1 for t, p in zip(y_true, y_pred) if t == ent_id and p == con_id)
    metrics["false_contradiction_rate"] = round(false_con / max(total_ent, 1), 4)
    return metrics


class LegalNLIDataset(Dataset):
    """Loads JSONL of {premise, hypothesis, label}."""

    def __init__(self, jsonl_path: Path, label2id: Dict[str, int]):
        self.rows: List[Dict] = []
        with Path(jsonl_path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                lbl = str(rec["label"]).lower()
                if lbl not in label2id:
                    continue
                self.rows.append({
                    "premise": rec["premise"],
                    "hypothesis": rec["hypothesis"],
                    "label_id": label2id[lbl],
                })
        if not self.rows:
            raise RuntimeError(f"No valid NLI samples in {jsonl_path}")
        logger.info("Loaded %d NLI samples from %s", len(self.rows), jsonl_path.name)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict:
        return self.rows[idx]


def make_nli_collate_fn(tokenizer, max_length: int = 512):
    def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        enc = tokenizer(
            [item["premise"] for item in batch],
            [item["hypothesis"] for item in batch],
            padding=True,
            truncation="only_first",
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([item["label_id"] for item in batch], dtype=torch.long)
        return enc

    return collate


# ── Evaluation & Training Loop ───────────────────────────────────────────────


@torch.no_grad()
def evaluate_nli(
    model,
    loader: DataLoader,
    device: torch.device,
    compute_dtype: torch.dtype,
    label2id: Dict[str, int],
) -> Dict[str, float]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    total_loss = 0.0
    steps = 0

    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
            logits = model(**batch).logits
            loss = F.cross_entropy(logits, labels)
        total_loss += loss.item()
        steps += 1
        preds = logits.argmax(dim=-1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(labels.cpu().tolist())

    model.train()
    m = compute_nli_metrics(y_true, y_pred, label2id)
    m["eval_loss"] = round(total_loss / max(steps, 1), 4)
    return m


def train(args: argparse.Namespace) -> Dict:
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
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
        torch_dtype=compute_dtype if device.type == "cuda" else torch.float32,
    ).to(device)

    label2id = normalize_label2id(model.config.label2id)
    logger.info("Using native model label2id: %s", label2id)

    collate_fn = make_nli_collate_fn(tokenizer, max_length=args.max_length)
    train_ds = LegalNLIDataset(args.train_file, label2id)
    dev_ds = LegalNLIDataset(args.dev_file, label2id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_fn)

    test_loader = None
    if args.test_file and args.test_file.exists():
        test_ds = LegalNLIDataset(args.test_file, label2id)
        test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_fn)

    # 1. Step 0 Baseline BEFORE LoRA
    base_dev = evaluate_nli(model, dev_loader, device, compute_dtype, label2id)
    logger.info("Step 0 Base DEV : %s", base_dev)
    base_test = evaluate_nli(model, test_loader, device, compute_dtype, label2id) if test_loader else None
    if base_test:
        logger.info("Step 0 Base TEST: %s", base_test)

    # 2. Attach LoRA (DeBERTa-v3 uses query_proj, key_proj, value_proj, dense)
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["query_proj", "key_proj", "value_proj", "dense"],
        modules_to_save=["classifier", "pooler"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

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

    best_f1 = base_dev["macro_f1"]
    history: List[Dict] = [{"epoch": 0.0, "step": 0, "dev": base_dev}]
    global_opt_step = 0
    start_time = time.time()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        micro_count = 0

        for micro_step, batch in enumerate(train_loader, 1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast(device.type, dtype=compute_dtype, enabled=(device.type == "cuda")):
                logits = model(**batch).logits
                loss = F.cross_entropy(logits, labels, label_smoothing=args.label_smoothing)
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
                logger.info(
                    "Epoch %d/%d | Step %d/%d | train_loss=%.4f | lr=%.2e",
                    epoch, args.epochs, global_opt_step, total_opt_steps,
                    running_loss / max(micro_count, 1), scheduler.get_last_lr()[0],
                )
                running_loss = 0.0
                micro_count = 0

        dev_metrics = evaluate_nli(model, dev_loader, device, compute_dtype, label2id)
        logger.info("==> Epoch %d DEV: %s (best_macro_f1=%.4f)", epoch, dev_metrics, best_f1)
        history.append({"epoch": float(epoch), "step": global_opt_step, "dev": dev_metrics})

        if dev_metrics["macro_f1"] >= best_f1:
            best_f1 = dev_metrics["macro_f1"]
            model.save_pretrained(best_adapter_dir)
            tokenizer.save_pretrained(best_adapter_dir)
            logger.info("Saved new best LoRA adapter -> %s", best_adapter_dir)

    # 3. Merge best adapter into standalone HuggingFace pipeline model
    if best_adapter_dir.exists():
        base_clean = AutoModelForSequenceClassification.from_pretrained(
            args.model,
            torch_dtype=compute_dtype if device.type == "cuda" else torch.float32,
        ).to(device)
        best_peft = PeftModel.from_pretrained(base_clean, str(best_adapter_dir))
        merged = best_peft.merge_and_unload()
    else:
        merged = model.merge_and_unload()

    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    logger.info("Saved merged drop-in NLI model -> %s", merged_dir)

    lora_test = evaluate_nli(merged, test_loader, device, compute_dtype, label2id) if test_loader else None
    if lora_test:
        logger.info("Final LoRA TEST (held-out unseen laws): %s", lora_test)

    elapsed_min = (time.time() - start_time) / 60.0
    summary = {
        "base_model": args.model,
        "gpu": gpu_name,
        "compute_dtype": str(compute_dtype),
        "train_samples": len(train_ds),
        "dev_samples": len(dev_ds),
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lr": args.lr,
        "base_dev": base_dev,
        "best_dev_macro_f1": best_f1,
        "base_test": base_test,
        "lora_test": lora_test,
        "elapsed_minutes": round(elapsed_min, 2),
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Done in %.2f min!", elapsed_min)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PyTorch + LoRA Legal NLI training")
    p.add_argument("--model", type=str, default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
    p.add_argument("--train-file", type=Path, required=True)
    p.add_argument("--dev-file", type=Path, required=True)
    p.add_argument("--test-file", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/mdeberta-legal-nli-v1"))
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    train(build_arg_parser().parse_args())
