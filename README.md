# 🏛️ Vietnamese Legal Knowledge Bot

An **Adaptive RAG** chatbot for querying Vietnamese legal documents — with query-complexity
routing, a multi-signal confidence gate that *refuses rather than hallucinate*, two-tier
hallucination verification, and grounded `[n]` citations that tie every claim back to a
specific source passage.

> **Status:** portfolio / research project. Runs on a 605-document Vietnamese legal corpus (60,958 chunks on Qdrant Cloud + `store.db` + `catalog.json`).
>
> 🚀 **Live Demo (Recommended — Modern Web UI + NVIDIA T4 GPU):** [Vietnamese Legal Knowledge Bot on Modal](https://quockhanh41--vietnamese-legal-bot-web-app.us-east.modal.run) — serverless scale-to-zero (`modal_app.py`), no daily visitor GPU quota, streaming SSE UI with interactive `[n]` citations and instant 605-document browser with Thư Viện Pháp Luật links (measured warm uncached P50: **5.3s**, P95: **7.3s** across 165 live E2E queries, cached: ~1.2–1.6s; first cold start after idle loads models from Modal Volume).
>
> 🤗 **Mirror Demo (Gradio + ZeroGPU):** [Vietnamese Legal Knowledge Bot on HF Spaces](https://huggingface.co/spaces/quockhanh41/vietnamese-legal-bot) (free Gradio + ZeroGPU tier, measured warm turn: ~12–15s; subject to HF's 300s/day visitor ZeroGPU quota).
>
> For self-hosted production deployment (Docker, FastAPI, CORS whitelist, per-session rate limit, admin key), see [`README_HF.md`](README_HF.md).

---

## Why it's interesting

Most RAG demos happily answer even when retrieval failed. A legal assistant must not — a
confidently wrong answer about the law is worse than "I don't know." This project is built
around that constraint:

- **Adaptive routing** — a single LLM call classifies each question as `SIMPLE` /
  `MEDIUM` / `COMPLEX` (and screens out-of-scope questions), routing each to a pipeline of
  the right depth instead of paying for the full pipeline every time. Pure citation lookups
  (`"Điều 173 BLHS 2015 quy định gì?"`) skip vector search entirely.
- **Confidence gate** — a 6-signal weighted score (retriever margin, reranker, LLM
  self-eval, context overlap, NLI entailment, citation grounding) decides whether to answer
  or refuse, at a threshold calibrated on 605-doc eval data (`0.600`, recalibrated after Legal NLI LoRA).
- **Hallucination verification** — every answer is checked structurally (does each cited
  `Điều N` actually appear in the retrieved context?), semantically (NLI entailment via
  mDeBERTa), and by **grounding** (each detail claim must cite the numbered source block
  `[n]` it came from).
- **Out-of-scope detection** — questions the corpus can't answer are refused *before*
  retrieval, so the bot doesn't dress up an irrelevant chunk as an answer.

---

## Architecture

```
                          ┌─────────────────────────────────────────────┐
  question ──▶ Citation?  │  no  ▶  Classify + Scope gate (1 LLM call)   │
               │ yes             │        │ OUT ▶ refuse (pre-retrieval) │
               ▼                 │        ▼ IN                            │
        Metadata lookup          │   SIMPLE  MEDIUM  COMPLEX             │
        (Qdrant filter)          │   hybrid  hybrid  rewrite+HyDE+multi  │
               │                 │           +rerank +rerank +compress   │
               └────────┬────────┴───────────────┬─────────────────────-┘
                        ▼                         ▼
                  Build context  [1]…[k]  ──▶  LLM generate (streamed)
                        │                         │
                        ▼                         ▼
        ┌───────────────────────────────────────────────────────────┐
        │  Verify:  structural citations · NLI entailment · [n]       │
        │  Confidence: 6 signals ▶ score ≥ 0.600 ? answer : refuse    │
        └───────────────────────────────────────────────────────────┘
```

**Retrieval** uses `AITeamVN/Vietnamese_Embedding` (dense) + `BAAI/bge-m3` (sparse lexical)
hybrid search over a *contextual* embedding collection — each chunk is prefixed with its
`Luật | Chương | Điều | Khoản` header before embedding — followed by an
`AITeamVN/Vietnamese_Reranker` cross-encoder on MEDIUM/COMPLEX routes (upgraded in M3 from
pure BGE-M3 + `BAAI/bge-reranker-v2-m3`).

**Generation** runs on Groq (Qwen 3 32B) through a LiteLLM gateway with a fallback chain
(`qwen3-32b → llama-3.3-70b → gpt-4o-mini`) and comma-separated multi-key rotation to ride
out free-tier rate limits.

---

## Measured results

### Production corpus — 605 documents (60,958 chunks, `luat_law_ctx_v4_aiteamvn`)

| Eval set & mode | Metric | Score |
|---|---|---|
| 6-sector eval (`n=83`, hybrid, strict) | recall@5 / recall@10 / MRR | **0.922** / **0.964** / **0.785** |
| 6-sector eval (`n=83`, routed, strict) | recall@5 / recall@10 / MRR | **0.849** / **0.940** / **0.778** |
| Criminal eval (`n=34`, routed, strict) | recall@5 | **0.882** |
| E2E safety & calibration (`n=165`, live Modal T4, Legal NLI v2, `t=0.600`) | OOS refusal recall / conf-gate false-refusal / total E2E false-refusal / answer precision | **95.2%** (20/21) / **4.4%** (6/136) / **8.5%** (12/142) / **99.2%** *(pre-opt `t=0.600`: 28.5% total false-refusal; base NLI `t=0.700`: 76.2% OOS / 9.7% conf-gate)* |
| E2E citation & latency (`n=165`, live Modal T4) | Citation accuracy (`criminal` / `sectors`) · warm uncached P50 / P95 | **92.7%** / **97.3%** *(up from 86.4% / 90.5%)* · **5.3s** / **7.3s** *(down from ~30s)* |

### External benchmark — Zalo Legal Text Retrieval 2021 (61,425 articles)

| Split & pipeline | Metric | Score |
|---|---|---|
| Full set (`3,196` queries, hybrid) | recall@5 / recall@10 / MRR@10 | **0.857** / **0.911** / **0.707** |
| Held-out test (`321` queries, hybrid + `bge-reranker-v2-m3`) | recall@1 / recall@5 / recall@10 / MRR@10 / nDCG@10 | **0.685** / **0.838** / **0.875** / **0.757** / **0.786** |

### Domain fine-tuning (PyTorch + PEFT LoRA on Modal L4)

| Component | Base vs LoRA (held-out unseen test) | Decision |
|---|---|---|
| **Legal NLI Verifier v2** (`mDeBERTa-v3-base-mnli-xnli`, `n=300` unseen-law pairs, `1.16%` trainable, error-driven Hard-C + `max_len=768`) | Accuracy **0.820 → 0.940** (`+12.0%`) · Macro-F1 **0.817 → 0.940** (`+12.3%`) · Contradiction recall **0.670 → 0.890** (`+22.0%`) · Entailment recall **0.810 → 0.950** (`+14.0%`) | **GO** — merged & deployed live in `modal_app.py` (0 MB extra VRAM, $0 added cost) · [report](docs/notes/2026-12-18-nli-lora-finetune-results.md) |
| **Legal Reranker** (`AITeamVN/Vietnamese_Reranker`, `n=321` Zalo held-out, TF-IDF + same-law hard negatives) | MRR@10 **0.737 → 0.728** (`-0.9%`); Base already hit `99.6%` of candidate-pool ceiling | **NO-GO** — kept Base in production · [report](docs/notes/2026-12-18-reranker-lora-finetune-results.md) |

> *Historical baseline:* On the initial 6-document criminal-law corpus (1,670 chunks), routed
> retrieval achieved **0.922** recall@5 (`0.976` recall@10, `0.863` MRR) and **29/29** OOS
> refusal accuracy. See [`docs/notes/scale-journey-6-100-600.md`](docs/notes/scale-journey-6-100-600.md)
> and [`docs/notes/external-benchmark-zalo-alqac.md`](docs/notes/external-benchmark-zalo-alqac.md)
> for the full scaling and external benchmark analysis.

Reproduce with `python scripts/eval.py` (Tier 1, retrieval only),
`python scripts/eval.py --answers` (Tier 2), and `python scripts/bench_external.py` (Zalo).
Threshold calibration lives in `scripts/calibrate_threshold.py`.

---

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| API | FastAPI + SSE streaming |
| UI | Custom Web UI (SSE, Modal) · Gradio (HF Spaces) · Streamlit (local) |
| Vector DB | Qdrant (dense + sparse / hybrid) |
| Embeddings | `AITeamVN/Vietnamese_Embedding` (dense) + `BAAI/bge-m3` (sparse) |
| Reranker | `AITeamVN/Vietnamese_Reranker` (`BAAI/bge-reranker-v2-m3` on Zalo benchmark) |
| LLM | Groq Qwen 3 32B via LiteLLM (fallback: Llama 3.3 70B, GPT-4o-mini) |
| NLI verifier | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` + **PyTorch LoRA Legal NLI** (merged, deployed on Modal via `NLI_MODEL`) |
| Tests | pytest |

---

## Quickstart

**Prerequisites:** Python 3.11+, a Groq API key, and a Qdrant instance (Qdrant Cloud, or
local via Docker). Embedding + reranking + NLI models run on CPU and need ~6–8 GB RAM.

```bash
# 1. Install
make install                      # pip install -e ".[dev]"

# 2. Configure
cp .env.example .env              # then fill in GROQ_API_KEY + QDRANT_URL/QDRANT_API_KEY

# 3. (Optional) local Qdrant + Redis instead of Qdrant Cloud
make qdrant                       # docker compose up -d qdrant redis

# 4. Ingest the corpus into Qdrant
make download                     # fetch the dataset
make ingest                       # chunk → contextualize → embed → upsert

# 5. Run — backend + UI
make api                          # FastAPI on :8000
make ui                           # Streamlit on :8501   (separate terminal)
#   or both at once:
make dev
```

Then open **http://localhost:8501** and ask a question. Or hit the API directly:

```bash
curl -s localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"question":"Tội trộm cắp tài sản bị xử phạt như thế nào?","use_adaptive":true}'
```

Full container stack: `docker compose up --build`.

---

## Project structure

```
src/
  api/          FastAPI app (chat, streaming, documents, stats, graph/timeline endpoints)
  ui/           Streamlit chat UI (streaming, citation cards, confidence badges)
  rag/          orchestrator (adaptive routing) · confidence · verifier · citation_lookup
  data/         chunker · contextualizer · embedder (BGE-M3) · metadata_store · constants
  db/           Qdrant client (hybrid search, payload filters)
  llm/          LiteLLM gateway (fallback chain + key rotation) · prompts
  pipeline/     enricher · EnhancedRetriever (graph / timeline / amendment — Phase 2)
  eval/         retrieval + RAGAS metrics
scripts/        ingest · eval · calibrate_threshold · inspect_confidence · reindex · …
finetune/       PyTorch + PEFT LoRA pipelines & Modal L4 runners (Legal NLI + Reranker)
tests/          pytest suite
docs/           evaluation report, production roadmap, design notes
data/eval/      grounded eval sets (criminal + general)
```

📖 **New to the codebase?** Start with [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
(in Vietnamese) — a guided code walkthrough: module map, the life of a query
(file-by-file), the ingest pipeline, and the key design decisions. The knowledge-graph /
versioning layer has its own deep-dive:
[`docs/KNOWLEDGE_GRAPH_VERSIONING.md`](docs/KNOWLEDGE_GRAPH_VERSIONING.md).

---

## Key API endpoints

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | Ask a question (non-streaming) |
| `POST /api/chat/stream` | Ask a question (SSE: pipeline steps, citations, tokens, verification) |
| `GET /api/documents` | Browse ingested documents |
| `GET /api/stats` | Collection / corpus stats |
| `GET /api/article/history` · `/api/timeline/effective` | Temporal / amendment lookups (Phase 2) |
| `GET /api/graph/neighbors` · `/api/graph/stats` | Cross-reference graph (Phase 2) |
| `GET /health` | Liveness |

---

## Evaluation

```bash
python scripts/eval.py                 # Tier 1: retrieval metrics (recall@k, MRR) — no LLM
python scripts/eval.py --answers       # Tier 2: refusal + citation accuracy + confidence dist.
python scripts/calibrate_threshold.py  # sweep the refusal threshold (Youden-optimal)
python scripts/validate_eval_set.py    # schema + grounding checks on the eval sets
```

Reports land in `data/eval_reports/<UTC>_eval.json`. See
[`docs/Danh_Gia_va_Roadmap_Production_2026-07-06.md`](docs/Danh_Gia_va_Roadmap_Production_2026-07-06.md)
for the full evaluation history and the roadmap toward production.

---

## Design notes & limitations

- **Disciplined 100× scaling (6 → 100 → 605 documents).** Every scaling rung was gated
  against retrieval regression, capacity, and refusal calibration rather than shipped blind.
  See [`docs/notes/scale-journey-6-100-600.md`](docs/notes/scale-journey-6-100-600.md).
- **Refusal is a feature (and an explicit trade-off at scale).** At 605-doc scale with
  Legal NLI v2 and dynamic corpus-aware scope gating, shipping
  `CONFIDENCE_REFUSAL_THRESHOLD=0.600` achieves **95.2%** OOS refusal recall (20/21) with
  just **4.4%** confidence-gate false-refusal (**8.5%** total E2E false-refusal, down from
  28.5%); raising to `0.650` recovers **100%** OOS recall at 7.4% confidence-gate
  false-refusal. The threshold remains tunable via `CONFIDENCE_REFUSAL_THRESHOLD`.
- **Phase 2 (temporal / amendment)** is wired into the chat pipeline: superseded laws are
  filtered out of retrieval by default (fail-open on unknown status), and amended articles
  are flagged inline (context + citation cards). The cross-reference graph is still
  API-only (`/api/graph/*`), not yet used for context expansion in chat.
- **Parent-document retrieval.** Retrieval matches at the precise Khoản (clause) level, but
  context sent to the LLM expands to the full parent Điều (article), deduplicated so a
  multi-Khoản hit on one Điều doesn't repeat it as several blocks.
- **Not legal advice.** Outputs are for reference only.

---

## License

[MIT](LICENSE) © 2026 quockhanh41
