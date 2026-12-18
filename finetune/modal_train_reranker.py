"""
Modal.com serverless GPU runner for PyTorch + LoRA Cross-Encoder Reranker training.

Trains `AITeamVN/Vietnamese_Reranker` on Zalo Legal hard negatives (~5-10 min on L4),
measures Base vs LoRA on dev & held-out 321-query test split, and saves the merged
drop-in FlagReranker model to the persistent `vietnamese-legal-bot-lora` Modal Volume.

Usage:
    # 1. Generate hard-negative dataset locally (~10s, CPU)
    .venv/bin/python finetune/prepare_reranker_data.py

    # 2. Train + evaluate Base vs LoRA + merge drop-in model on Modal L4
    .venv/bin/modal run finetune/modal_train_reranker.py::run_train \
        --run-name vn-reranker-legal-v1 --epochs 3
"""

from __future__ import annotations

import json
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent.parent

app = modal.App("vietnamese-legal-bot-reranker-finetune")

hf_cache_vol = modal.Volume.from_name(
    "vietnamese-legal-bot-hf-cache",
    create_if_missing=True,
)
lora_vol = modal.Volume.from_name(
    "vietnamese-legal-bot-lora",
    create_if_missing=True,
)

train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.46.0,<5.0.0",
        "peft>=0.13.0",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
    )
    .env({
        "HF_HOME": "/root/.cache/huggingface",
        "PYTHONPATH": "/app",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(str(ROOT / "finetune"), remote_path="/app/finetune", ignore=["**/__pycache__"])
    .add_local_dir(str(ROOT / "src/eval"), remote_path="/app/src/eval", ignore=["**/__pycache__"])
)


@app.function(
    image=train_image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=60 * 90,  # 90 min safety buffer (~20-25 min for 2 epochs @ batch_size=4)
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/outputs": lora_vol,
    },
)
def train_remote(
    train_bytes: bytes,
    dev_bytes: bytes,
    test_bytes: bytes,
    run_name: str,
    base_model: str = "AITeamVN/Vietnamese_Reranker",
    epochs: int = 2,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 3e-5,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
) -> dict:
    from finetune.train_reranker_lora import build_arg_parser, train

    work_dir = Path("/tmp/reranker_data")
    work_dir.mkdir(parents=True, exist_ok=True)
    train_path = work_dir / "reranker_train.jsonl"
    dev_path = work_dir / "reranker_dev.jsonl"
    test_path = work_dir / "reranker_test.jsonl"
    train_path.write_bytes(train_bytes)
    dev_path.write_bytes(dev_bytes)
    test_path.write_bytes(test_bytes)

    out_dir = Path("/outputs") / run_name
    parser = build_arg_parser()
    args = parser.parse_args([
        "--model", base_model,
        "--train-file", str(train_path),
        "--dev-file", str(dev_path),
        "--test-file", str(test_path),
        "--output-dir", str(out_dir),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--grad-accum", str(grad_accum),
        "--lr", str(lr),
        "--lora-r", str(lora_r),
        "--lora-alpha", str(lora_alpha),
        "--lora-dropout", str(lora_dropout),
    ])

    summary = train(args)
    hf_cache_vol.commit()
    lora_vol.commit()
    return summary


@app.local_entrypoint()
def run_train(
    data_dir: str = "data/finetune",
    run_name: str = "vn-reranker-legal-v1",
    base_model: str = "AITeamVN/Vietnamese_Reranker",
    epochs: int = 2,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 3e-5,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
):
    d = ROOT / data_dir
    summary = train_remote.remote(
        train_bytes=(d / "reranker_train.jsonl").read_bytes(),
        dev_bytes=(d / "reranker_dev.jsonl").read_bytes(),
        test_bytes=(d / "reranker_test.jsonl").read_bytes(),
        run_name=run_name,
        base_model=base_model,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )

    out_local = d / f"metrics_{run_name}.json"
    out_local.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Reranker LoRA Training Summary ===")
    print(f"Base model : {summary['base_model']} | GPU: {summary['gpu']} | Time: {summary['elapsed_minutes']} min")
    print(f"Base TEST  : {summary['base_test']}")
    print(f"LoRA TEST  : {summary['lora_test']}")
    print(f"Saved metrics -> {out_local}")
    print(f"Drop-in merged model on Modal Volume: /outputs/{run_name}/merged_model")
