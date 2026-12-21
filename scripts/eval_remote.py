"""
Run full Tier-2 E2E evaluation (criminal + general + sectors, n=165) against a live
deployed `/api/chat` endpoint (e.g. Modal T4), save standard `tier2_answers` reports
to `data/eval_reports/`, and run `scripts/calibrate_threshold.py`.

Usage:
    .venv/bin/python scripts/eval_remote.py \
        --base-url https://quockhanh41--vietnamese-legal-bot-web-app.us-east.modal.run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import citation_accuracy, false_refusal_rate, refusal_accuracy

SETS = [
    ("criminal", ROOT / "data/eval/eval_set_criminal_v1.json"),
    ("general", ROOT / "data/eval/eval_set_general_v1.json"),
    ("sectors", ROOT / "data/eval/eval_set_sectors_v2.json"),
]
REPORT_DIR = ROOT / "data/eval_reports"


def _percentile(xs: List[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return round(s[idx], 1)


def eval_one_set(
    client: httpx.Client,
    base_url: str,
    set_name: str,
    eval_path: Path,
    run_tag: str,
    sleep_s: float,
) -> Path:
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    questions = data if isinstance(data, list) else data.get("questions", data.get("items", []))

    rows: List[Dict] = []
    latencies_ms: List[float] = []
    cit_scores: List[float] = []
    n_errors = 0
    n_cache_hits = 0

    print(f"\n=== [{set_name}] Evaluating {len(questions)} questions against {base_url} ===", flush=True)
    for idx, q in enumerate(questions, 1):
        qid = q["id"]
        question = q["question"]
        expected_behavior = q.get("expected_behavior") or q.get("expected_behavior_current") or "answer"
        expected_articles = q.get("expected_articles", [])

        row: Dict = {
            "id": qid,
            "question": question,
            "expected_behavior": expected_behavior,
            "refused": None,
            "confidence_score": None,
            "pipeline_used": None,
            "latency_ms": None,
            "cache_hit": False,
            "error": None,
        }

        for attempt in range(2):
            try:
                t0 = time.perf_counter()
                resp = client.post(
                    f"{base_url}/api/chat",
                    json={
                        "question": question,
                        "session_id": f"e2e-{run_tag}-{qid}-{attempt}",
                        "use_adaptive": True,
                    },
                    timeout=180.0,
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}")
                payload = resp.json()
                if payload.get("degraded"):
                    if attempt == 0:
                        time.sleep(5.0)
                        continue
                    raise RuntimeError("degraded_quota_exhausted")

                row["refused"] = bool(payload.get("refused", False))
                row["confidence_score"] = float(payload.get("confidence_score", 0.0))
                row["pipeline_used"] = payload.get("pipeline_used")
                row["latency_ms"] = round(float(payload.get("latency_ms", wall_ms)), 1)
                row["wall_ms"] = round(wall_ms, 1)
                row["cache_hit"] = bool(payload.get("cache_hit", False))
                row["error"] = None

                if row["cache_hit"]:
                    n_cache_hits += 1
                else:
                    latencies_ms.append(row["latency_ms"])

                if expected_behavior == "answer" and expected_articles and not row["refused"]:
                    cit_acc = citation_accuracy(payload.get("answer", ""), expected_articles)
                    row["citation_accuracy"] = round(cit_acc, 4)
                    cit_scores.append(cit_acc)
                break
            except Exception as exc:
                if attempt == 0:
                    time.sleep(3.0)
                else:
                    row["error"] = str(exc)
                    n_errors += 1

        rows.append(row)
        if idx % 10 == 0 or idx == len(questions):
            print(
                f"  [{set_name}] {idx}/{len(questions)} | last={qid} "
                f"pipe={row['pipeline_used']} conf={row['confidence_score']} "
                f"refused={row['refused']} ms={row['latency_ms']} err={row['error']}",
                flush=True,
            )
        if sleep_s > 0:
            time.sleep(sleep_s)

    usable = [r for r in rows if r["error"] is None]
    ref_acc = refusal_accuracy(usable) if any(r["expected_behavior"] == "refuse" for r in usable) else None
    false_ref = false_refusal_rate(usable) if any(r["expected_behavior"] == "answer" for r in usable) else None

    ts = datetime.now(timezone.utc)
    ts_slug = ts.strftime("%Y%m%dT%H%M%SZ")
    report = {
        "config": {
            "set": set_name,
            "limit": None,
            "collection": "luat_law_ctx_v4_aiteamvn",
            "tier": "tier2_answers",
            "remote_base_url": base_url,
            "nli_model": "mdeberta-legal-nli-v2",
            "generated_at_utc": ts.isoformat(),
            "sleep_s": sleep_s,
        },
        "tier2": {
            "aggregate": {
                "n": len(rows),
                "n_errors": n_errors,
                "n_cache_hits": n_cache_hits,
                "refusal_accuracy": round(ref_acc, 4) if ref_acc is not None else None,
                "false_refusal_rate": round(false_ref, 4) if false_ref is not None else None,
                "mean_citation_accuracy": round(sum(cit_scores) / len(cit_scores), 4) if cit_scores else None,
                "latency_ms_p50_uncached": _percentile(latencies_ms, 50),
                "latency_ms_p95_uncached": _percentile(latencies_ms, 95),
            },
            "rows": rows,
        },
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / f"{ts_slug}_eval.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"💾 Saved {set_name} report -> {out_path}", flush=True)
    print(f"   Summary: {report['tier2']['aggregate']}", flush=True)
    return out_path


def main():
    p = argparse.ArgumentParser(description="Run full E2E Tier-2 eval against live Modal endpoint")
    p.add_argument(
        "--base-url",
        default="https://quockhanh41--vietnamese-legal-bot-web-app.us-east.modal.run",
    )
    p.add_argument("--sleep", type=float, default=0.3)
    args = p.parse_args()

    base_url = args.base_url.rstrip("/")
    run_tag = datetime.now(timezone.utc).strftime("%m%d%H%M")

    with httpx.Client() as client:
        print(f"Warming up {base_url}/health ...", flush=True)
        r = client.get(f"{base_url}/health", timeout=120.0)
        print(f"Health: {r.status_code}", flush=True)

        report_paths: List[Path] = []
        for set_name, eval_path in SETS:
            out_p = eval_one_set(client, base_url, set_name, eval_path, run_tag, args.sleep)
            report_paths.append(out_p)

    # Run calibrate_threshold.py on the 3 freshly generated reports
    import subprocess
    cmd = [
        sys.executable,
        str(ROOT / "scripts/calibrate_threshold.py"),
    ]
    for p in report_paths:
        cmd.extend(["--reports", str(p)])
    print("\nRunning calibrate_threshold.py...", flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
