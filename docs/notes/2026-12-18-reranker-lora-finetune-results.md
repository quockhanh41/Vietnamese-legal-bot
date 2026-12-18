# Reranker LoRA Fine-Tuning Experiment (`AITeamVN/Vietnamese_Reranker`)

**Date:** 2026-12-18  
**Goal:** Test whether PyTorch + PEFT LoRA fine-tuning on Zalo Legal Text Retrieval 2021 (with mined hard negatives) improves `AITeamVN/Vietnamese_Reranker` over its zero-shot baseline, as a zero-overhead drop-in upgrade for production (`modal_app.py`).

## 1. Setup & Data (Zero Leakage)

- **Corpus & splits:** Zalo Legal 2021 (`61,068` articles across `3,207` laws), strictly adhering to `data/benchmarks/zalo/splits.json` (`train=2,556`, `dev=319`, `test=321` held-out) and excluding all `193` normalized questions in `data/eval/*.json`.
- **Hard-negative mining (`finetune/prepare_reranker_data.py`):**
  - Fitted a word `1–2`-gram TF-IDF index over all `61,068` articles (`max_features=200k`, sublinear TF).
  - For each positive `(law_id, article_id)` in `train`, mined `K=7` hard negatives: ~4 top TF-IDF lexical matches (excluding all positives) + ~3 same-law distractor articles (same `law_id`, different `article_id`).
  - For `dev` and `test`, evaluated on pure top-25 TF-IDF candidate pools (`upper-bound recall@25 = 0.862` on DEV, `0.807` on TEST).
- **Training (`finetune/train_reranker_lora.py`, `finetune/modal_train_reranker.py`):**
  - GPU: Modal NVIDIA L4 (24GB VRAM, `bf16`).
  - Loss: Hybrid **Listwise Cross-Entropy + Calibrated BCE (`bce_weight=0.1`)** over groups of `(1 positive + 7 negatives)` to jointly optimize ranking order (`MRR@10`) and sigmoid probability calibration for the 6-signal Confidence Gate.
  - LoRA targets: `["query", "key", "value", "dense"]` + `modules_to_save=["classifier"]`.

## 2. Runs & Observed Diagnostics

| Run | Hyperparameters | Outcome | Key Observation |
|---|---|---|---|
| **v1** | `r=16, alpha=32, dropout=0.05, lr=1e-4, epochs=3, bs=2, accum=8` (`1.41%` trainable) | Timed out at Step `460/480` (60m limit) | `train_loss` dropped `0.84 → 0.19`; DEV `recall@1` ticked up (`0.7618 → 0.7680` at Ep 2) while `recall@5` slipped (`0.8558 → 0.8433`) and `mrr@10` stayed flat (`0.8044 → 0.8015`) — mild overfitting. |
| **v2-oom** | `r=8, alpha=16, dropout=0.1, lr=3e-5, bs=4, accum=4` | `CUDA OOM` (`22.04 / 22.08 GiB`) on Step 1 | `4 × 8 = 32` 512-token sequences exceeded L4 activation memory without gradient checkpointing. |
| **v2** | `r=8, alpha=16, dropout=0.1, lr=3e-5, epochs=2, bs=2, accum=8` (`0.80%` trainable) | **Completed cleanly** in `42.11 min` | Smooth convergence (`train_loss: 0.88 → 0.44`), no OOM, merged standalone `FlagReranker` saved to Modal Volume (`/outputs/vn-reranker-legal-v2/merged_model`). |

## 3. Measured Results (Base vs LoRA v2)

Metrics saved at `data/finetune/metrics_vn-reranker-legal-v2.json`:

| Split & Model | `recall@1` | `recall@5` | `recall@10` | `mrr@10` | `ndcg@10` |
|---|---|---|---|---|---|
| **DEV (`n=319`, pool ceiling `0.8620`)** | | | | | |
| Base `AITeamVN/Vietnamese_Reranker` | `0.7618` | `0.8558` | `0.8589` | **`0.8044`** | **`0.8183`** |
| LoRA v2 — Epoch 1 | `0.7586` | `0.8527` | `0.8589` | `0.8028` | `0.8171` |
| LoRA v2 — Epoch 2 | `0.7618` | `0.8527` | `0.8589` | `0.8036` | `0.8176` |
| **TEST held-out (`n=321`, pool ceiling `0.8070`)** | | | | | |
| **Base `AITeamVN/Vietnamese_Reranker`** | **`0.6916`** | `0.7882` | **`0.8037`** | **`0.7367`** | **`0.7534`** |
| **LoRA v2 (merged)** | `0.6760` (`-1.56%`) | `0.7882` (`=`) | `0.8006` (`-0.31%`) | `0.7276` (`-0.91%`) | `0.7460` (`-0.74%`) |

## 4. Root-Cause Analysis & Go/No-Go Decision

1. **Domain saturation on Base:** `AITeamVN/Vietnamese_Reranker` is already heavily fine-tuned on Vietnamese retrieval corpora (including legal text). At Step 0 it already reached **99.6% of the candidate-pool ceiling** (`0.8589 / 0.8620` on DEV, `0.8037 / 0.8070` on TEST).
2. **False negatives in lexical mining:** Several Zalo legal queries have multiple relevant articles, while annotations mark only one; penalizing closely related TF-IDF top candidates slightly reduced generalization on held-out TEST (`-0.91% MRR@10`).
3. **Production decision — NO-GO (keep Base):** Keep `AITeamVN/Vietnamese_Reranker` as the default in production. `src/api/main.py` now supports `RERANKER_MODEL` env override so future domain-specific rerankers (e.g., mined from the internal 605-doc Qdrant hybrid retriever rather than Zalo TF-IDF) can be A/B tested with zero code changes.
