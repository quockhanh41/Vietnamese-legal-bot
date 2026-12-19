# Legal NLI LoRA Fine-Tuning Experiment (`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`)

**Date:** 2026-12-18  
**Goal:** Improve Tier 2 Hallucination Verification (`src/rag/verifier.py`) on Vietnamese legal text by fine-tuning `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` with PyTorch + PEFT LoRA, targeting both missed legal contradictions (wrong penalties/numbers/conditions) and false-neutral/contradiction penalties that inflate false-refusal rates.

## 1. Motivation & Model Landscape Audit

Before training, we audited available Vietnamese NLI checkpoints on Hugging Face:
- `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (current baseline, ~278M): trained on general-domain MNLI + XNLI (~79% vi XNLI), never adapted to Vietnamese statutory prose.
- `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (~278M): broader general multilingual NLI, still general domain.
- `lizNguyen235/phobert-nli-vi` (`PhoBERT-base-v2`, ~135M): hard `256`-token context limit (truncates half of typical legal articles) + requires word segmentation.
- `joeddav/xlm-roberta-large-xnli` (~560M): ~2.5× heavier VRAM footprint on T4, still general domain.
- `MoritzLaurer/bge-m3-zeroshot-v2.0` (~568M): 2-class only (`entailment` / `not_entailment`), lacks the 3-way `CONTRADICTION` class required by Tier 2 verification.

**Conclusion:** No off-the-shelf lightweight 3-class Vietnamese Legal NLI model existed, and unlike the already-saturated Reranker, `mDeBERTa-v3-base` had substantial headroom on legal Vietnamese.

## 2. Dataset & Training Setup (Zero Law-Level Leakage)

- **Data generation (`finetune/prepare_nli_data.py`):**
  - Split eligible articles (`220–1,800` chars) from Zalo Legal corpus strictly by **`law_id`** (`80%` train / `10%` dev / `10%` test) so **100% of laws in `test` are unseen during training**.
  - Generated balanced 3-class RAG-style atomic claims per article:
    - `entailment`: accurate legal paraphrase preserving numbers, deadlines, subjects, and conditions.
    - `contradiction`: subtle legal hallucination (wrong fine/prison term, inverted obligation, wrong subject).
    - `neutral`: plausible over-inference/procedure not stated in the article.
  - Final splits: **`1,050` train** (350 articles), **`180` dev** (60 articles), **`300` held-out test** (100 unseen-law articles).
- **Training (`finetune/train_nli_lora.py`, `finetune/modal_train_nli.py`):**
  - Base model: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` (native `label2id`: `entailment=0, neutral=1, contradiction=2`).
  - LoRA: `TaskType.SEQ_CLS`, `r=16, alpha=32, dropout=0.1`, `target_modules=["query_proj", "key_proj", "value_proj", "dense"]`, `modules_to_save=["classifier", "pooler"]` (**1.16% trainable** = `3.27M / 282.67M` params).
  - Optimization: `4 epochs`, `batch_size=16, grad_accum=2` (eff. 32), `lr=1e-4`, cosine schedule with 10% warmup, `label_smoothing=0.05`, `bf16` on Modal NVIDIA L4.
  - Runtime & cost: **`4.18 min`** (~$0.06 Modal credit).
  - Note: pinned `torch==2.6.0` + `transformers==4.49.0` because PyTorch 2.16 removed `torch.jit.script` used by `modeling_deberta_v2.py`.

## 3. Measured Results

Metrics saved at `data/finetune/nli/metrics_mdeberta-legal-nli-v1.json`:

### Validation Progression (`dev`, `n=180`)

| Epoch | `eval_loss` | `accuracy` | `macro_f1` | `entailment_recall` | `contradiction_recall` | `false_contradiction_rate` |
|---|---|---|---|---|---|---|
| **0 (Base)** | `0.8588` | `0.8000` | `0.7976` | `0.8333` | `0.6333` | `0.0167` |
| **1** | `0.3781` | `0.8778` | `0.8779` | `0.8500` | `0.8000` | `0.0167` |
| **2** | `0.3329` | `0.9056` | `0.9058` | `0.8667` | `0.8667` | `0.0167` |
| **3** | `0.3037` | `0.9167` | `0.9170` | `0.8667` | `0.9000` | `0.0167` |
| **4 (Best)** | **`0.3032`** | **`0.9167`** | **`0.9170`** | **`0.8667`** | **`0.9000`** | **`0.0167`** |

### Held-Out Test — 100% Unseen Laws (`test`, `n=300`)

| Metric | Base `mDeBERTa-v3-base-mnli-xnli` | **LoRA Legal NLI (merged)** | Delta |
|---|---|---|---|
| **Accuracy** | `0.8200` | **`0.9200`** | **`+10.0%`** |
| **Macro-F1** | `0.8173` | **`0.9193`** | **`+10.2%`** |
| **Contradiction Recall** | `0.6700` | **`0.8600`** | **`+19.0%`** |
| **Contradiction F1** | `0.7836` | **`0.9005`** | **`+11.7%`** |
| **Entailment Recall** | `0.8100` | **`0.9100`** | **`+10.0%`** |
| **Entailment F1** | `0.8308` | **`0.9146`** | **`+8.4%`** |
| **Neutral F1** | `0.8376` | **`0.9429`** | **`+10.5%`** |
| **Eval Loss** | `0.7855` | **`0.2248`** | **-71.4%** |

## 4. End-to-End Tier-2 Calibration (`n=165`, `0` errors)

Re-ran full Tier-2 E2E evaluation (`criminal` + `general` + `sectors`, `165` questions on `luat_law_ctx_v4_aiteamvn`) with `NLI_MODEL=mdeberta-legal-nli-v1` and swept thresholds via `scripts/calibrate_threshold.py` (`data/eval_reports/20261218T093228Z_calibration.json`):

| Operating point | OOS Refusal Recall | Confidence-Gate False-Refusal | Answer Precision |
|---|---|---|---|
| **Baseline (Base NLI, `t=0.700`)** | `76.2%` (`16/21`) | `9.7%` | — |
| **Legal NLI LoRA (`t=0.675`, Youden `0.833`)** | **`100.0%` (`21/21`)** | `16.7%` (`22/132`) | **`100.0%`** |
| **Legal NLI LoRA (`t=0.600`, Balanced — shipped)** | **`95.2%` (`20/21`, `+19.0%`)** | **`6.8%` (`9/132`, `-2.9%`)** | **`99.2%`** |

## 5. Error-Driven Iteration v2 (`mdeberta-legal-nli-v2`)

Running error analysis on `nli_dev.jsonl` (`15/180` errors in v1, keeping `nli_test.jsonl` strictly blind) revealed two root causes:
1. **Truncation at 512 tokens (~11/15 dev errors):** `33.3%` (`60/180`) of dev pairs exceeded 512 tokens (up to 882), silently cutting off late clauses (`Khoản 3–4`, `Mẫu số 11`). Since `mDeBERTa-v3` uses relative positional embeddings, raising `max_length` to **`768`** with `truncation="only_first"` cuts truncation from `33.3%` to `11.7%` and never truncates the claim.
2. **Three systematic Group C legal traps (~4/15 dev errors):** (C1) swapped authority/subject (*chủ trì* vs *phối hợp*), (C2) fake exceptions added to absolute prohibitions (*nghiêm cấm*), and (C3) ignored exclusions (*trừ trường hợp...*).

Generated `600` targeted Hard-C pairs strictly from the `train` law pool (`finetune/prepare_nli_hard_c.py`), combined with v1 (`1,050 + 600 = 1,650` pairs), and retrained cleanly from Base on Modal L4 (`11.36 min`, `batch_size=8, grad_accum=4, max_length=768`, best checkpoint auto-selected at Epoch 3 with `DEV accuracy = 97.78%`, cutting DEV errors from `15` → `4`).

### Progression on Untouched Blind TEST (`n=300` unseen laws)

| Metric | Base (`512`) | LoRA v1 (`1,050`, `512`) | **LoRA v2** (`1,650` + Hard-C, `768`) | Total Delta |
|---|---|---|---|---|
| **Accuracy** | `0.8200` | `0.9200` | **`0.9400`** | **`+12.0%`** |
| **Macro-F1** | `0.8173` | `0.9193` | **`0.9398`** | **`+12.3%`** |
| **Entailment Recall** | `0.8100` | `0.9100` | **`0.9500`** | **`+14.0%`** |
| **Contradiction Recall** | `0.6700` | `0.8600` | **`0.8900`** | **`+22.0%`** |
| **Neutral F1** | `0.8376` | `0.9429` | **`0.9751`** | **`+13.7%`** |
| **False-Contradiction Rate** | `0.0200` | `0.0500` | **`0.0400`** | `-1.0%` vs v1 |
| **Eval Loss** | `0.7855` | `0.2248` | **`0.1731`** | **-78.0%** |

Metrics saved at `data/finetune/nli/metrics_mdeberta-legal-nli-v2.json`.

## 6. Production Decision — GO (v2 Shipped)

- **Deploy:** Merged v2 LoRA weights (`merge_and_unload()`) stored on Modal Volume `vietnamese-legal-bot-lora` at `/outputs/mdeberta-legal-nli-v2/merged_model`.
- **Integration:** Wired into `modal_app.py` via Volume mount `/lora` and `NLI_MODEL=/lora/mdeberta-legal-nli-v2/merged_model`, updated `src/rag/verifier.py` to `truncation="only_first", max_length=768`, and recalibrated `REFUSAL_THRESHOLD` in `src/rag/confidence.py` from `0.700` → `0.600`.
- **Production overhead:** **0 MB extra VRAM**, **$0 extra inference cost** — exact 1-for-1 drop-in replacement for the base mDeBERTa checkpoint.
