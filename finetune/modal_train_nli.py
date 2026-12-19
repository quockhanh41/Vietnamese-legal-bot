"""
Modal.com serverless GPU runner for PyTorch + LoRA Legal NLI fine-tuning
(`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`).

Fast & ultra-cheap (~3-5 min on L4 ≈ $0.06), evaluates Base vs LoRA on unseen
Vietnamese laws, and saves the merged drop-in NLI model to `vietnamese-legal-bot-lora`
Modal Volume (`/outputs/<run_name>/merged_model`).

Usage:
    # 1. Generate Legal NLI dataset (~3-5 min via LLMGateway)
    .venv/bin/python finetune/prepare_nli_data.py

    # 2. Train + evaluate Base vs LoRA + merge on Modal L4 (~4 min)
    .venv/bin/modal run finetune/modal_train_nli.py::run_train \
        --run-name mdeberta-legal-nli-v1 --epochs 4
"""

from __future__ import annotations

import json
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent.parent

app = modal.App("vietnamese-legal-bot-nli-finetune")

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
        "torch==2.6.0",
        "transformers==4.49.0",
        "peft==0.14.0",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0,<6.0.0",
        "tiktoken>=0.7.0",
    )
    .env({
        "HF_HOME": "/root/.cache/huggingface",
        "PYTHONPATH": "/app",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(str(ROOT / "finetune"), remote_path="/app/finetune", ignore=["**/__pycache__"])
)


@app.function(
    image=train_image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=60 * 30,  # 30 min safety buffer (~3-5 min actual)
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
    base_model: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    epochs: int = 4,
    batch_size: int = 16,
    grad_accum: int = 2,
    max_length: int = 768,
    lr: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
) -> dict:
    from finetune.train_nli_lora import build_arg_parser, train

    work_dir = Path("/tmp/nli_data")
    work_dir.mkdir(parents=True, exist_ok=True)
    train_path = work_dir / "nli_train.jsonl"
    dev_path = work_dir / "nli_dev.jsonl"
    test_path = work_dir / "nli_test.jsonl"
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
        "--max-length", str(max_length),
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
    data_dir: str = "data/finetune/nli",
    train_filename: str = "nli_train.jsonl",
    run_name: str = "mdeberta-legal-nli-v1",
    base_model: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
    epochs: int = 4,
    batch_size: int = 16,
    grad_accum: int = 2,
    max_length: int = 768,
    lr: float = 1e-4,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
):
    d = ROOT / data_dir
    summary = train_remote.remote(
        train_bytes=(d / train_filename).read_bytes(),
        dev_bytes=(d / "nli_dev.jsonl").read_bytes(),
        test_bytes=(d / "nli_test.jsonl").read_bytes(),
        run_name=run_name,
        base_model=base_model,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        max_length=max_length,
        lr=lr,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )

    out_local = d / f"metrics_{run_name}.json"
    out_local.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Legal NLI LoRA Training Summary ===")
    print(f"Base model : {summary['base_model']} | GPU: {summary['gpu']} | Time: {summary['elapsed_minutes']} min")
    print(f"Base TEST  : {summary['base_test']}")
    print(f"LoRA TEST  : {summary['lora_test']}")
    print(f"Saved metrics -> {out_local}")
    print(f"Drop-in merged NLI model on Modal Volume: /outputs/{run_name}/merged_model")
