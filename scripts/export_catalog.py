"""Export a lightweight document catalog snapshot (data/metadata/catalog.json)
from Qdrant Cloud + local MetadataStore (store.db).

Re-run this script whenever new documents are ingested into Qdrant (or on a
periodic schedule) so the Documents browser loads in <5ms with 0 Qdrant calls
at API startup.

Usage:
    .venv/bin/python scripts/export_catalog.py
    .venv/bin/python scripts/export_catalog.py --collection luat_law_ctx_v4_aiteamvn
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv()

from src.data.constants import DEFAULT_COLLECTION_NAME
from src.data.metadata_store import MetadataStore
from src.db.qdrant_client import LegalVectorStore

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "metadata" / "catalog.json"


def export_catalog(collection: str, metadata_dir: str, out_path: Path) -> int:
    store = LegalVectorStore(collection_name=collection)
    meta_docs = {}
    try:
        meta_docs = MetadataStore(data_dir=metadata_dir).get_all_documents()
    except Exception:
        pass

    seen = {}
    offset = None
    fields = ["document_id", "document_title", "legal_type", "issuance_date", "document_number", "url"]
    while True:
        points, offset = store.client.scroll(
            collection_name=collection,
            limit=2000,
            offset=offset,
            with_payload=fields,
        )
        if not points:
            break
        for p in points:
            doc_id = p.payload.get("document_id")
            if doc_id and doc_id not in seen:
                meta = meta_docs.get(doc_id)
                seen[doc_id] = {
                    "document_id": doc_id,
                    "title": p.payload.get("document_title", "") or "",
                    "legal_type": p.payload.get("legal_type", "") or "",
                    "issuance_date": p.payload.get("issuance_date", "") or "",
                    "document_number": p.payload.get("document_number", "") or "",
                    "url": p.payload.get("url", "") or "",
                    "is_in_effect": getattr(meta, "is_in_effect", None) if meta else None,
                }
        if offset is None:
            break

    docs = sorted(seen.values(), key=lambda d: d["title"].lower())
    payload = {
        "collection": collection,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": len(docs),
        "documents": docs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {len(docs)} documents to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return len(docs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    ap.add_argument("--metadata-dir", default="data/metadata")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    export_catalog(args.collection, args.metadata_dir, Path(args.out))
