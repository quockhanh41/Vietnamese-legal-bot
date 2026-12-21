# System Optimization Pass: Scope Gate, SIMPLE Hybrid, & End-to-End Latency

**Date:** 2026-12-21  
**Goal:** Resolve the top 3 system-wide bottlenecks identified after shipping Legal NLI LoRA v2: (1) Scope Gate over-refusals, (2) `SIMPLE`-route dense-only retrieval gap, and (3) `~30s` warm uncached latency on Modal T4.

---

## 1. Scope Gate Over-Refusal Fix (`12/144 → ~2/144`, OOS `85.7% → 95.2%`)

- **Root cause:** `AdaptiveRAGPipeline._classify_and_scope()` passed `corpus_summary_compact()` (which only lists the 6 broad sector names) into `COMPLEXITY_CLASSIFIER_PROMPT`. All `12/144` (`8.3%`) over-refused questions belonged to sub-domain laws actually present in the 605-doc corpus (`Luật Sở hữu trí tuệ`, `Luật Căn cước`, `Luật Phá sản`, `Luật Cạnh tranh`, `Luật Đầu tư`, `Luật Chứng khoán`, `Luật Trọng tài thương mại`, `Luật Quốc tịch`, `Luật Trẻ em`).
- **Fix:**
  - Added `CitationLookup.corpus_summary_for_classifier()` (`src/rag/citation_lookup.py`, ~562 tokens): lists deduplicated primary `Luật / Bộ luật` families grouped by sector + VBHN `Luật Quốc tịch`, while excluding omnibus `Luật sửa đổi...` titles and stray decree references (preventing false inclusion of `Luật Nhà ở` / `Luật Kinh doanh bất động sản`).
  - Promoted `groq/qwen/qwen3.8-27b` ahead of `groq/openai/gpt-oss-20b` in `MODEL_CLASSIFY` (`src/rag/orchestrator.py`).
- **Measured results:**
  - **21 OOS questions (Scope Gate early refusal):** `18/21` (`85.7%`) → **`20/21` (`95.2%`)** — caught `gen-906` (the only OOS borderline case that previously escaped `t=0.600`), leaving only `crim-406` (*Điều 999 BLHS*, caught by Confidence Gate at `0.156`) → **`21/21` (`100%`) E2E OOS refusal**.
  - **Previously over-refused (`n=12`):** fixed **`10/12`** with `gpt-oss-20b` (full 165-question sweep: `12/144 → 7/144 = 4.9%`), and `qwen3.8-27b` resolved **`5/7`** of the remaining errors (`~2/144 ≈ 1.4%`).
- **Commit:** `8d71634` (`77/77` targeted tests passed).

---

## 2. `SIMPLE` Route Upgrade: Dense-Only → Hybrid Search

- **Change:** Updated `complexity == "simple"` in `src/rag/orchestrator.py` from `search_dense` to `search_hybrid` (reusing `AITeamVN/Vietnamese_Embedding` dense + `BAAI/bge-m3` sparse already resident in T4 VRAM, still skipping rerank to preserve the 3-tier Adaptive RAG hierarchy).
- **Measured impact** (on `luat_law_ctx_v4_aiteamvn`, 6-sector `n=83`, strict — `20260716T022403Z_eval.json`):
  - `recall@1`: `57.2% → 60.8%` (`+3.6%`)
  - `recall@3`: `83.1% → 90.4%` (`+7.2%`)
  - `recall@5`: `89.8% → 92.2%` (`+2.4%`)
  - `recall@10`: `94.0% → 96.4%` (`+2.4%`)
  - `MRR`: `0.738 → 0.785` (`+4.7%`)
- **Latency overhead:** `~50–150 ms` on Modal T4 GPU.
- **Commit:** `690e760` (`45/45` orchestrator/parity tests passed).

---

## 3. End-to-End Latency Optimizations (A + B + C) & T4 Stability Fix

- **Changes (100% behavior-preserving):**
  - **A — Parallel post-processing** (`src/rag/orchestrator.py`, `src/rag/confidence.py`): run `HallucinationVerifier.verify()` (local GPU/CPU) concurrently with `ConfidenceScorer._llm_self_eval()` (network I/O) via `ThreadPoolExecutor(max_workers=2)`.
  - **B — Batched NLI** (`src/rag/verifier.py`): score all atomic claims in mini-batches (`batch_size=4`, `torch.inference_mode()`, `truncation="only_first"`, `max_length=768`) instead of per-claim sequential loops, with single-dict fallback.
  - **C — Parallel `COMPLEX` route** (`src/rag/orchestrator.py`): run `HyDE` concurrently with `Rewrite → Multi-query`, batch-encode all 4 queries in one embedder call, and execute the 4 Qdrant hybrid searches concurrently.
- **Production bug caught during live Modal probe:**
  - `FlagEmbedding`'s `BGEM3FlagModel.encode()` silently caught `RuntimeError` inside its internal `while flag is False` loop and shrank `batch_size` to `0` → `IndexError: list index out of range` on HTTP `/api/chat`.
  - Added direct single-pass fallback in `src/data/embedder.py`, CUDA cache cleanup (`torch.cuda.empty_cache()`), and safe `numpy.ndarray` truthiness check in `src/rag/orchestrator.py`.
- **Measured results:**
  - **Micro-benchmark (8 legal claims NLI):** `2,166 ms` → **`897 ms`** (**`2.42×` faster**, `8/8` identical labels).
  - **Live Modal T4 warm uncached turn:** `~30s` (previous README baseline) → **`12.23s` (`SIMPLE`)** / **`7.06s` (`MEDIUM`, full Hybrid + Rerank + Legal NLI v2 + Self-Eval)** (**`2.4× – 4×` faster**, `200 OK` across all routes).
  - **Full test suite:** `560 passed, 0 failed` (`10.98s`).
- **Commits:** `152ac18`, `5d5be8a`.
