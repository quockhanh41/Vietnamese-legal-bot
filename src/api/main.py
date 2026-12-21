"""
FastAPI backend for Vietnamese Legal Knowledge Bot.
Phase 2: Integrated with cross-referencing, temporal versioning, and amendments.
"""

import json
import os
import time
import unicodedata
from collections import Counter, defaultdict, deque
from typing import Optional
from contextlib import asynccontextmanager
from datetime import date as DateType

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, Query, Header, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from src.db.qdrant_client import LegalVectorStore
from src.data.mixed_embedder import build_embedder
from src.data.constants import DEFAULT_COLLECTION_NAME
from src.data.metadata_store import MetadataStore
from src.llm.gateway import LLMGateway
from src.rag.orchestrator import NaiveRAGPipeline, AdaptiveRAGPipeline, RAGResponse
from src.pipeline.retriever import EnhancedRetriever
from src.rag.citation_lookup import CitationLookup
from src.rag.condense import condense_query
from src.rag.session_store import SessionStore
from src.rag.semantic_cache import SemanticCache
from src.rag.chat_turn import run_chat_turn
from src.rag.degraded import (DEGRADED_MSG, INTERRUPTED_MSG, StreamInterrupted,
                              is_exhaustion as _is_exhaustion)


# --- Models ---
class ChatRequest(BaseModel):
    question: str = Field(..., max_length=2000)
    session_id: Optional[str] = None
    # Adaptive is the default: it is the only pipeline with the scope gate,
    # confidence gate and verifier, and the only one every eval number in
    # docs/ was measured against. Naive stays reachable for A/B comparison.
    use_adaptive: bool = True
    expand_context: bool = False  # Phase 2: cross-reference expansion
    expansion_hops: int = 1


class ChatResponse(BaseModel):
    answer: str
    citations: list = []
    confidence: str = "medium"
    confidence_score: float = 0.0   # Phase B: exact score 0.0-1.0
    refused: bool = False            # Phase B: confidence gate refused?
    disclaimer: str = ""
    latency_ms: float = 0
    pipeline_used: str = "naive"
    expanded_results: int = 0  # Phase 2: context expansion count
    cache_hit: bool = False          # M4.2: served from semantic cache?
    condensed_question: str = ""     # M4.1: standalone rewrite of a follow-up
    degraded: bool = False           # M5.3: served a graceful quota-exhaustion notice


class EnrichRequest(BaseModel):
    collection_name: Optional[str] = None


class ArticleHistoryRequest(BaseModel):
    doc_id: int
    article: str


class DocumentFilter(BaseModel):
    legal_type: Optional[str] = None
    keyword: Optional[str] = None
    page: int = 1
    page_size: int = 20


# --- App Lifecycle ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    app.state.vector_store = LegalVectorStore(
        collection_name=DEFAULT_COLLECTION_NAME
    )
    app.state.embedder = None  # Lazy load (mixed embedder is heavy)
    app.state.llm = LLMGateway()
    app.state.metadata_store = MetadataStore()
    app.state.enhanced_retriever = None  # Lazy load
    app.state.reranker = None  # Lazy load
    app.state.citation_lookup = CitationLookup(app.state.vector_store)
    app.state.session_store = SessionStore.from_env()
    app.state.semantic_cache = SemanticCache.from_env(_embed_query)
    app.state.document_catalog = None
    # Warm up the corpus cache, embedder, and reranker model in the background so
    # the server can start accepting connections immediately — all three otherwise
    # load on the first request (the reranker model load alone is ~60s on the
    # complex route). The embedder warm-up matters especially: /ready only
    # reports ready once app.state.embedder is set, and get_embedder() is
    # otherwise only ever called from a real /api/chat(-stream) request — so
    # without this task /ready can never become true on its own, and the UI
    # (which gates sending a question on /ready) would wait forever.
    import asyncio
    import logging
    _log = logging.getLogger("startup.warmup")

    def _warmup_models_sequentially():
        """Load heavy models one by one in a single background thread to avoid
        concurrent HuggingFace/CUDA init races."""
        for name, fn in [
            ("catalog", _get_document_catalog),
            ("corpus_summary", app.state.citation_lookup.corpus_summary_compact),
            ("embedder", get_embedder),
            ("reranker", get_reranker),
        ]:
            try:
                fn()
                _log.info("Warmup done: %s", name)
            except Exception as exc:
                _log.exception("Warmup failed for %s: %s", name, exc)

    asyncio.create_task(run_in_threadpool(_warmup_models_sequentially))
    yield
    # Shutdown
    pass


app = FastAPI(
    title="Vietnamese Legal Knowledge Bot",
    description="Adaptive RAG chatbot for Vietnamese legal documents",
    version="0.1.0",
    lifespan=lifespan,
)

def _parse_origins(raw):
    """Comma-separated origins from env → list. Empty/None → [] (no cross-origin).
    Deploy topology is UI→localhost→API, so cross-origin is normally unused; this
    is defense-in-depth if the API port is ever exposed."""
    if not raw:
        return []
    return [o.strip() for o in raw.split(",") if o.strip()]


ALLOWED_ORIGINS = _parse_origins(os.getenv("ALLOWED_ORIGINS"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

ADMIN_KEY = os.getenv("ADMIN_KEY")


def require_admin(x_admin_key: Optional[str] = Header(None)):
    """Fail-safe admin gate: if ADMIN_KEY is unset the endpoint is DISABLED (403),
    never open. Guards the expensive, state-mutating enrichment endpoint."""
    if not ADMIN_KEY or x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=403, detail="Forbidden")


RATE_LIMIT = int(os.getenv("RATE_LIMIT", "30"))  # requests per minute per session
_RATE_WINDOW = 60.0
_RATE_MAX_KEYS = 10_000  # sweep idle buckets past this so distinct session_ids don't leak
_rate_buckets: dict = defaultdict(deque)  # key -> deque[timestamp]


def rate_limit_session(http_request: Request, request: ChatRequest):
    """Best-effort per-session throttle. Topology is UI→localhost→API so per-IP
    is meaningless (all 127.0.0.1); key on session_id, fall back to IP. Fail-open
    by construction (pure in-memory; a restart resets buckets)."""
    key = request.session_id or (http_request.client.host if http_request.client else "anon")
    now = time.time()
    # Bound memory: idle sessions never revisited would each leave an empty deque
    # behind. Once the dict grows past the cap, drop buckets whose newest timestamp
    # is outside the window (fail-open — worst case resets a stale session's count).
    if len(_rate_buckets) > _RATE_MAX_KEYS:
        for k in [k for k, b in _rate_buckets.items() if not b or now - b[-1] > _RATE_WINDOW]:
            del _rate_buckets[k]
    bucket = _rate_buckets[key]
    while bucket and now - bucket[0] > _RATE_WINDOW:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Too many requests")
    bucket.append(now)





import threading

_MODEL_LOAD_LOCK = threading.Lock()


def get_embedder():
    """Lazy-load the production embedder — AITeamVN mixed hybrid (AITeamVN dense
    + BGE-M3 sparse). Heavy; instantiated on first use. Serialized with
    _MODEL_LOAD_LOCK so concurrent cold-start requests never race on HuggingFace's
    thread-unsafe `torch.device('meta')` initialization context."""
    if app.state.embedder is None:
        with _MODEL_LOAD_LOCK:
            if app.state.embedder is None:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
                app.state.embedder = build_embedder("mixed", "AITeamVN/Vietnamese_Embedding", device=device)
    return app.state.embedder


def get_enhanced_retriever() -> EnhancedRetriever:
    """Lazy-load enhanced retriever with Phase 2 capabilities."""
    if app.state.enhanced_retriever is None:
        app.state.enhanced_retriever = EnhancedRetriever(
            vector_store=app.state.vector_store,
            metadata_store=app.state.metadata_store,
            embedder=get_embedder(),
        )
    return app.state.enhanced_retriever


def get_reranker():
    """Lazy-load the reranker model globally (thread-safe)."""
    if getattr(app.state, "reranker", None) is None:
        with _MODEL_LOAD_LOCK:
            if getattr(app.state, "reranker", None) is None:
                try:
                    from FlagEmbedding import FlagReranker
                    import torch
                    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
                    reranker_model = os.getenv("RERANKER_MODEL", "AITeamVN/Vietnamese_Reranker")
                    app.state.reranker = FlagReranker(
                        reranker_model,
                        use_fp16=True,
                        device=device,
                    )
                except Exception as e:
                    print(f"Reranker not available (skip): {e}")
                    app.state.reranker = False  # Sentinel
    return app.state.reranker if app.state.reranker else None


def _embed_query(text: str):
    """Dense query embedding for the semantic cache. Normalized (dot == cosine),
    matches the collection's distance metric."""
    out = get_embedder().encode([text], return_dense=True, return_sparse=False)
    return out["dense_vecs"][0].tolist()


def _replay_events(resp: RAGResponse, start_time: float):
    """Render a cached RAGResponse as the SSE event sequence the UI expects."""
    events = []
    if resp.citations:
        events.append({"event": "citations",
                       "data": json.dumps(resp.citations, ensure_ascii=False)})
    events.append({"event": "token",
                   "data": json.dumps({"token": resp.answer}, ensure_ascii=False)})
    events.append({"event": "verification",
                   "data": json.dumps({"confidence": resp.confidence,
                                       "confidence_score": resp.confidence_score,
                                       "refused": resp.refused},
                                      ensure_ascii=False)})
    events.append({"event": "done",
                   "data": json.dumps({
                       "full_answer": resp.answer, "citations": resp.citations,
                       "confidence": resp.confidence, "confidence_score": resp.confidence_score,
                       "refused": resp.refused,
                       "latency_ms": (time.time() - start_time) * 1000, "cache_hit": True,
                   }, ensure_ascii=False)})
    return events


def get_naive_pipeline() -> NaiveRAGPipeline:
    return NaiveRAGPipeline(
        vector_store=app.state.vector_store,
        embedder=get_embedder(),
        llm_gateway=app.state.llm,
        metadata_store=app.state.metadata_store,
        citation_lookup=app.state.citation_lookup,
    )


def get_adaptive_pipeline() -> AdaptiveRAGPipeline:
    return AdaptiveRAGPipeline(
        vector_store=app.state.vector_store,
        embedder=get_embedder(),
        llm_gateway=app.state.llm,
        metadata_store=app.state.metadata_store,
        reranker_model=os.getenv("RERANKER_MODEL", "AITeamVN/Vietnamese_Reranker"),
        reranker=get_reranker(),
        citation_lookup=app.state.citation_lookup,
    )


# --- Routes ---
@app.get("/health")
async def health():
    return {"status": "ok", "version": "0.1.0"}


@app.get("/ready")
async def ready():
    """Readiness (vs liveness /health): true once heavy models are loaded.
    Lifespan background-loads embedder+reranker; the UI uses this to show a
    cold-start state and to gate sending queries that would otherwise time out."""
    emb = getattr(app.state, "embedder", None)
    rr = getattr(app.state, "reranker", None)
    loaded = {"embedder": emb is not None, "reranker": rr is not None}
    return {"ready": all(loaded.values()), "models_loaded": loaded}


@app.post("/api/chat", response_model=ChatResponse,
          dependencies=[Depends(rate_limit_session)])
def chat(request: ChatRequest):
    """Non-streaming chat. Sync `def` so FastAPI runs it in the threadpool.
    Threads session memory + condensation + semantic cache around the pipeline."""
    try:
        pipeline = get_adaptive_pipeline() if request.use_adaptive else get_naive_pipeline()
        result = run_chat_turn(
            pipeline=pipeline,
            store=app.state.session_store,
            cache=app.state.semantic_cache,
            llm=app.state.llm,
            collection=DEFAULT_COLLECTION_NAME,
            session_id=request.session_id,
            question=request.question,
        )
        r = result.response
        return ChatResponse(
            answer=r.answer, citations=r.citations, confidence=r.confidence,
            confidence_score=r.confidence_score, refused=r.refused,
            disclaimer=r.disclaimer, latency_ms=r.latency_ms,
            pipeline_used=r.pipeline_used,
            cache_hit=result.cache_hit, condensed_question=result.condensed_question,
        )
    except Exception as e:
        if _is_exhaustion(e):
            return ChatResponse(answer=DEGRADED_MSG, degraded=True,
                                confidence="low", refused=False,
                                pipeline_used="degraded")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/stream", dependencies=[Depends(rate_limit_session)])
async def chat_stream(request: ChatRequest):
    """Streaming chat (SSE). Cache HIT → replay cached response as SSE (<500ms);
    MISS → stream normally, then persist to memory + cache."""
    try:
        pipeline = get_adaptive_pipeline() if request.use_adaptive else get_naive_pipeline()
        store = app.state.session_store
        cache = app.state.semantic_cache

        history = await run_in_threadpool(store.get_history, request.session_id)
        condensed = await run_in_threadpool(condense_query, history, request.question, app.state.llm)
        cached = None
        if cache is not None:
            cached = await run_in_threadpool(cache.get, condensed, DEFAULT_COLLECTION_NAME)

        async def event_generator():
            start_time = time.time()

            if cached is not None:
                for event in _replay_events(cached, start_time):
                    yield event
                await run_in_threadpool(store.append_turn, request.session_id,
                                        request.question, cached.answer)
                return

            full_answer = ""
            citations = []
            # Falls back to these when the pipeline never emits __VERIFICATION__
            # (e.g. NaiveRAGPipeline, which has no confidence/verification step
            # — hence "unverified", not a fabricated level).
            confidence_label = "unverified"
            confidence_score = 0.0
            refused = False

            # pipeline.query_stream is a sync generator (blocking model/network
            # calls) — run its iteration in the threadpool so it doesn't block
            # the event loop while other requests are being served.
            try:
                async for token in iterate_in_threadpool(pipeline.query_stream(condensed)):
                    # Intercept step marker
                    if token.startswith("__STEP__"):
                        try:
                            step_data = json.loads(token[len("__STEP__"):])
                            yield {"event": "step", "data": json.dumps(step_data, ensure_ascii=False)}
                        except json.JSONDecodeError:
                            pass
                        continue

                    # Intercept citations marker
                    if token.startswith("__CITATIONS__"):
                        try:
                            citations = json.loads(token[len("__CITATIONS__"):])
                            yield {"event": "citations", "data": json.dumps(citations, ensure_ascii=False)}
                        except json.JSONDecodeError:
                            pass
                        continue

                    # Intercept verification marker (confidence + hallucination check,
                    # computed after the full answer has streamed)
                    if token.startswith("__VERIFICATION__"):
                        try:
                            verification = json.loads(token[len("__VERIFICATION__"):])
                            confidence_label = verification.get("confidence", confidence_label)
                            confidence_score = verification.get("confidence_score", confidence_score)
                            refused = verification.get("refused", refused)
                            yield {"event": "verification", "data": json.dumps(verification, ensure_ascii=False)}
                        except json.JSONDecodeError:
                            pass
                        continue

                    full_answer += token
                    yield {"event": "token", "data": json.dumps({"token": token}, ensure_ascii=False)}
            except StreamInterrupted:
                # NOT `degraded: True` — that flag renders in the UI as a
                # quota-exhaustion notice (see src/ui/pages/chat.py
                # is_degraded), a different, retryable-later failure. A
                # dropped stream is retry-now; INTERRUPTED_MSG already reaches
                # the answer bubble via `full_answer`, so no separate flag is
                # needed here.
                yield {"event": "token",
                       "data": json.dumps({"token": INTERRUPTED_MSG}, ensure_ascii=False)}
                yield {"event": "done", "data": json.dumps({
                    "full_answer": full_answer + INTERRUPTED_MSG, "citations": citations,
                    "confidence": "low", "refused": False,
                    "latency_ms": (time.time() - start_time) * 1000, "cache_hit": False,
                }, ensure_ascii=False)}
                return  # do NOT persist/cache a truncated answer
            except Exception as e:
                if _is_exhaustion(e):
                    yield {"event": "token",
                           "data": json.dumps({"token": DEGRADED_MSG}, ensure_ascii=False)}
                    yield {"event": "done", "data": json.dumps({
                        "full_answer": DEGRADED_MSG, "citations": [], "confidence": "low",
                        "refused": False, "degraded": True,
                        "latency_ms": (time.time() - start_time) * 1000, "cache_hit": False,
                    }, ensure_ascii=False)}
                    return  # do NOT persist/cache
                raise

            # Final event with metadata
            yield {"event": "done", "data": json.dumps({
                "full_answer": full_answer, "citations": citations,
                "confidence": confidence_label, "confidence_score": confidence_score,
                "latency_ms": (time.time() - start_time) * 1000, "cache_hit": False,
            }, ensure_ascii=False)}

            # Persist AFTER streaming completes (fail-open).
            await run_in_threadpool(store.append_turn, request.session_id,
                                    request.question, full_answer)
            if cache is not None and full_answer and not refused:
                reconstructed = RAGResponse(
                    answer=full_answer, citations=citations, confidence=confidence_label,
                    disclaimer="", latency_ms=(time.time() - start_time) * 1000,
                    pipeline_used="stream", confidence_score=confidence_score, refused=refused,
                )
                await run_in_threadpool(cache.set, condensed, DEFAULT_COLLECTION_NAME, reconstructed)

        return EventSourceResponse(event_generator())

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _strip_accents(text: str) -> str:
    """Fold Vietnamese diacritics for fast accent-insensitive search."""
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn").lower()


_CATALOG_SNAPSHOT_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "metadata" / "catalog.json"


def _get_document_catalog() -> list:
    """Load and cache all unique indexed documents once.
    Reads from the local snapshot (data/metadata/catalog.json) in <5ms with
    0 Qdrant Cloud calls; falls back to scrolling Qdrant only if the snapshot
    file is missing."""
    cached = getattr(app.state, "document_catalog", None)
    if cached is not None:
        return cached

    if _CATALOG_SNAPSHOT_PATH.is_file():
        try:
            raw = json.loads(_CATALOG_SNAPSHOT_PATH.read_text(encoding="utf-8"))
            docs = raw.get("documents", raw) if isinstance(raw, dict) else raw
            catalog = []
            for d in docs:
                title = d.get("title", "") or ""
                doc_num = d.get("document_number", "") or ""
                catalog.append({
                    **d,
                    "_search": _strip_accents(f"{title} {doc_num}"),
                })
            app.state.document_catalog = catalog
            return catalog
        except Exception:
            pass  # Fall through to Qdrant scroll

    store = app.state.vector_store
    meta_docs = {}
    try:
        meta_docs = app.state.metadata_store.get_all_documents()
    except Exception:
        pass

    seen = {}
    offset = None
    fields = ["document_id", "document_title", "legal_type", "issuance_date", "document_number", "url"]
    while True:
        points, offset = store.client.scroll(
            collection_name=store.collection_name,
            limit=2000,
            offset=offset,
            with_payload=fields,
        )
        if not points:
            break
        for p in points:
            doc_id = p.payload.get("document_id")
            if doc_id and doc_id not in seen:
                title = p.payload.get("document_title", "") or ""
                doc_num = p.payload.get("document_number", "") or ""
                meta = meta_docs.get(doc_id)
                seen[doc_id] = {
                    "document_id": doc_id,
                    "title": title,
                    "legal_type": p.payload.get("legal_type", "") or "",
                    "issuance_date": p.payload.get("issuance_date", "") or "",
                    "document_number": doc_num,
                    "url": p.payload.get("url", "") or "",
                    "is_in_effect": getattr(meta, "is_in_effect", None) if meta else None,
                    "_search": _strip_accents(f"{title} {doc_num}"),
                }
        if offset is None:
            break

    catalog = sorted(seen.values(), key=lambda d: d["title"].lower())
    app.state.document_catalog = catalog
    return catalog


@app.get("/api/documents")
async def list_documents(
    legal_type: Optional[str] = None,
    keyword: Optional[str] = None,
    page: int = 1,
    page_size: int = 20,
):
    """List/search all indexed documents (cached, accent-insensitive, with TVPL links)."""
    try:
        catalog = await run_in_threadpool(_get_document_catalog)
        type_counts = dict(Counter(d["legal_type"] for d in catalog if d["legal_type"]).most_common())

        filtered = catalog
        if legal_type:
            filtered = [d for d in filtered if d["legal_type"] == legal_type]
        if keyword:
            q_norm = _strip_accents(keyword.strip())
            tokens = [t for t in q_norm.split() if t]
            filtered = [d for d in filtered if all(t in d["_search"] for t in tokens)]

        total = len(filtered)
        start = max(0, (page - 1) * page_size)
        end = start + page_size
        paged = [{k: v for k, v in d.items() if k != "_search"} for d in filtered[start:end]]

        return {
            "total": total,
            "corpus_total": len(catalog),
            "type_counts": type_counts,
            "page": page,
            "page_size": page_size,
            "documents": paged,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def stats():
    """Get system statistics (Phase 2 enhanced)."""
    try:
        store = app.state.vector_store
        info = store.get_collection_info()

        # Add Phase 2 stats if enrichment has been run
        phase2 = {}
        try:
            index = app.state.metadata_store.get_index()
            phase2 = {
                "documents_enriched": index.get("total_documents", 0),
                "currently_in_effect": index.get("currently_in_effect", 0),
                "amendment_laws": index.get("amendment_laws", 0),
                "graph_nodes": index.get("total_graph_nodes", 0),
                "graph_edges": index.get("total_graph_edges", 0),
                "total_amendments": index.get("total_amendments", 0),
                "last_enriched": index.get("last_enriched"),
            }
        except Exception:
            pass  # Enrichment not yet run

        return {
            "indexed_documents": info.get("points_count", 0),
            "collection_name": info.get("name", ""),
            "phase2": phase2,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════
# Phase 2 Endpoints
# ═══════════════════════════════════════════════════════════════

@app.post("/api/pipeline/enrich", dependencies=[Depends(require_admin)])
async def run_enrichment(request: EnrichRequest = None):
    """
    Run the Phase 2 enrichment pipeline on all documents.

    Extracts cross-references, timelines, and amendment data,
    storing results in the metadata store.
    """
    try:
        from src.pipeline.enricher import EnrichmentPipeline

        pipeline = EnrichmentPipeline(
            vector_store=app.state.vector_store,
            metadata_store=app.state.metadata_store,
        )

        result = pipeline.run()

        return {
            "status": "completed" if not result.errors else "completed_with_errors",
            "docs_processed": result.docs_processed,
            "total_docs": result.total_docs,
            "base_laws": result.base_laws,
            "amendment_laws": result.amendment_laws,
            "graph_nodes": result.graph_nodes,
            "graph_edges": result.graph_edges,
            "with_effective_date": result.with_effective_date,
            "currently_in_effect": result.currently_in_effect,
            "total_amendments": result.total_amendments,
            "articles_amended": result.articles_amended,
            "elapsed_seconds": result.elapsed_seconds,
            "errors": result.errors,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/pipeline/status")
async def enrichment_status():
    """Get Phase 2 enrichment status and index."""
    try:
        index = app.state.metadata_store.get_index()
        return {
            "enriched": index.get("total_documents", 0) > 0,
            "index": index,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/article/history")
async def article_history(
    doc_id: int = Query(..., description="Document ID"),
    article: str = Query(..., description="Article number, e.g. 'Điều 123'"),
):
    """Get amendment history for a specific article."""
    try:
        retriever = get_enhanced_retriever()
        history = retriever.get_article_history(doc_id, article)
        return history
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/graph/stats")
async def graph_stats():
    """Get knowledge graph statistics."""
    try:
        graph_data = app.state.metadata_store.get_graph()
        nodes = graph_data.get("nodes", [])
        edges = graph_data.get("edges", [])

        # Count by type
        node_types = {}
        for n in nodes:
            nt = n.get("node_type", "unknown")
            node_types[nt] = node_types.get(nt, 0) + 1

        edge_types = {}
        for e in edges:
            et = e.get("ref_type", "unknown")
            edge_types[et] = edge_types.get(et, 0) + 1

        return {
            "nodes": len(nodes),
            "edges": len(edges),
            "node_types": node_types,
            "edge_types": edge_types,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/graph/neighbors")
async def graph_neighbors(
    doc_id: int = Query(..., description="Document ID"),
    article: str = Query(..., description="Article number"),
    hops: int = Query(1, description="Number of hops (1-2)"),
):
    """Get neighboring articles in the cross-reference graph."""
    try:
        node_id = f"doc_{doc_id}_{article.lower().replace(' ', '_')}"
        neighbors = app.state.metadata_store.get_article_neighbors(node_id, hops)
        return {
            "node_id": node_id,
            "hops": hops,
            "neighbors": neighbors[:20],
            "count": len(neighbors),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/timeline/effective")
async def effective_laws(
    at_date: Optional[str] = Query(None, description="Date in YYYY-MM-DD format (default: today)"),
):
    """Get laws effective at a given date."""
    try:
        from datetime import date as dt

        target_date = dt.fromisoformat(at_date) if at_date else dt.today()

        effective = app.state.metadata_store.get_effective_laws(target_date)

        return {
            "at_date": target_date.isoformat(),
            "count": len(effective),
            "laws": [
                {
                    "doc_id": tl.get("doc_id"),
                    "law_name": tl.get("law_name"),
                    "effective_date": tl.get("effective_date"),
                }
                for tl in effective[:50]
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/search/enhanced")
async def enhanced_search(
    query: str = Query(..., description="Search query"),
    top_k: int = Query(5, description="Number of results"),
    expand_context: bool = Query(False, description="Enable cross-reference expansion"),
    expansion_hops: int = Query(1, description="Number of expansion hops"),
):
    """Enhanced search with Phase 2 context expansion and metadata."""
    try:
        retriever = get_enhanced_retriever()
        results = retriever.retrieve(
            query=query,
            top_k=top_k,
            expand_context=expand_context,
            expansion_hops=expansion_hops,
        )
        return {
            "query": query,
            "results": [r.to_dict() for r in results],
            "expand_context": expand_context,
            "total": len(results),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ═══════════════════════════════════════════════════════════════
# Modern Web UI (served at / and /static when web/ exists)
# ═══════════════════════════════════════════════════════════════
_WEB_DIR = Path(__file__).resolve().parent.parent.parent / "web"
if _WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_WEB_DIR), html=True), name="web-ui")
