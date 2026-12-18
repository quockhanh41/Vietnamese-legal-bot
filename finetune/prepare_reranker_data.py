"""
Prepare PyTorch + LoRA Cross-Encoder Reranker training & evaluation datasets
from Zalo Legal Text Retrieval 2021 (61,425 articles, 3,196 queries).

Zero Data Leakage:
- Strictly follows `data/benchmarks/zalo/splits.json` (`train`: 2,556, `dev`: 319, `test`: 321).
- Also excludes any normalized question overlapping with `data/eval/*.json` from `train`.

Hard-Negative Mining (no external API calls needed, runs on CPU in ~10s):
- Fits a Vietnamese word-ngram TF-IDF index over all 61,425 Zalo articles.
- For each `train` query + positive article, mines `K=7` hard negatives:
    * Top TF-IDF lexically-confusing articles across the corpus (excluding positives)
    * Same-law distractor articles (same `law_id`, different `article_id`)
- For `dev` and `test`, saves top-25 TF-IDF candidate pools with exact ground-truth
  `(law_id, article_id)` sets so training/evaluation measures real Recall@{1,5,10},
  MRR@10, and nDCG@10 directly.

Usage:
    .venv/bin/python finetune/prepare_reranker_data.py
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def normalize_question(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


def load_eval_questions(eval_dir: Path) -> Set[str]:
    """Collect normalized questions from data/eval/*.json to prevent leakage."""
    seen: Set[str] = set()
    if not eval_dir.exists():
        return seen
    for path in sorted(eval_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = data if isinstance(data, list) else data.get("questions", data.get("items", []))
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in ("question", "query"):
                if isinstance(item.get(key), str):
                    seen.add(normalize_question(item[key]))
            for turn in item.get("turns", []):
                if isinstance(turn, dict) and isinstance(turn.get("question"), str):
                    seen.add(normalize_question(turn["question"]))
    return seen


def format_article_text(law_id: str, article_id: str, title: str, text: str, max_chars: int = 1600) -> str:
    """Consistent passage representation for cross-encoder reranking."""
    clean_title = title.strip()
    if clean_title and not clean_title.lower().startswith("điều"):
        clean_title = f"Điều {article_id}. {clean_title}"
    elif not clean_title:
        clean_title = f"Điều {article_id}"
    return f"{law_id} — {clean_title}\n{text.strip()[:max_chars]}"


def load_zalo_corpus(corpus_path: Path) -> Tuple[List[Dict], Dict[Tuple[str, str], int], Dict[str, List[int]]]:
    """
    Load Zalo legal_corpus.json into:
      - articles: list of dicts with `key`, `law_id`, `article_id`, `passage`
      - key_to_idx: (law_id, article_id) -> index in `articles`
      - law_to_idxs: law_id -> list of indices in `articles`
    """
    raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    articles: List[Dict] = []
    key_to_idx: Dict[Tuple[str, str], int] = {}
    law_to_idxs: Dict[str, List[int]] = {}

    for law in raw:
        law_id = str(law["law_id"])
        for art in law.get("articles", []):
            art_id = str(art["article_id"])
            text = str(art.get("text") or "").strip()
            if not text:
                continue
            title = str(art.get("title") or "")
            idx = len(articles)
            passage = format_article_text(law_id, art_id, title, text)
            articles.append({
                "law_id": law_id,
                "article_id": art_id,
                "passage": passage,
            })
            key_to_idx[(law_id, art_id)] = idx
            law_to_idxs.setdefault(law_id, []).append(idx)

    return articles, key_to_idx, law_to_idxs


def top_k_tfidf_indices(
    query_matrix,
    doc_matrix,
    top_k: int = 40,
    batch_size: int = 256,
) -> List[List[int]]:
    """Fast batched sparse TF-IDF top-k retrieval for all queries."""
    n_queries = query_matrix.shape[0]
    all_top: List[List[int]] = []

    for start in range(0, n_queries, batch_size):
        end = min(start + batch_size, n_queries)
        scores = (query_matrix[start:end] @ doc_matrix.T).toarray()
        for row in scores:
            if top_k >= len(row):
                top_idx = np.argsort(-row)
            else:
                part = np.argpartition(-row, top_k)[:top_k]
                top_idx = part[np.argsort(-row[part])]
            all_top.append(top_idx.tolist())
    return all_top


def mine_hard_negatives(
    pos_idx: int,
    rel_idxs: Set[int],
    tfidf_candidates: List[int],
    law_to_idxs: Dict[str, List[int]],
    articles: List[Dict],
    num_negatives: int,
    rng: random.Random,
) -> List[int]:
    """
    Mine `num_negatives` hard negatives for one positive article:
      - Up to ~half from top TF-IDF lexical matches (excluding all positives)
      - Up to ~half from the same law (different articles, excluding all positives)
      - Topped up from remaining TF-IDF candidates, then random corpus articles.
    """
    chosen: List[int] = []
    chosen_set: Set[int] = set(rel_idxs)

    tfidf_target = (num_negatives + 1) // 2  # e.g. 4 of 7
    for idx in tfidf_candidates:
        if len(chosen) >= tfidf_target:
            break
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)

    # Same-law hard negatives
    pos_law = articles[pos_idx]["law_id"]
    same_law = [i for i in law_to_idxs.get(pos_law, []) if i not in chosen_set]
    rng.shuffle(same_law)
    for idx in same_law:
        if len(chosen) >= num_negatives:
            break
        chosen.append(idx)
        chosen_set.add(idx)

    # Top up from remaining TF-IDF pool
    for idx in tfidf_candidates:
        if len(chosen) >= num_negatives:
            break
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)

    # Final fallback: random articles
    n_articles = len(articles)
    while len(chosen) < num_negatives:
        idx = rng.randrange(n_articles)
        if idx not in chosen_set:
            chosen.append(idx)
            chosen_set.add(idx)

    return chosen


def main():
    parser = argparse.ArgumentParser(description="Prepare Zalo Legal reranker train/dev/test JSONL")
    parser.add_argument("--num-negatives", type=int, default=7, help="Hard negatives per positive in train")
    parser.add_argument("--eval-pool", type=int, default=25, help="Top-K TF-IDF candidates per dev/test query")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/finetune")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    zalo_dir = ROOT / "data/benchmarks/zalo"
    splits = json.loads((zalo_dir / "splits.json").read_text(encoding="utf-8"))
    raw_qa = json.loads((zalo_dir / "train_question_answer.json").read_text(encoding="utf-8"))
    qa_items = raw_qa.get("items", raw_qa) if isinstance(raw_qa, dict) else raw_qa
    qa_by_id = {str(it["question_id"]): it for it in qa_items}

    eval_questions = load_eval_questions(ROOT / "data/eval")
    logger.info("Loaded %d unique eval questions for leakage guard", len(eval_questions))

    logger.info("Loading Zalo legal corpus...")
    articles, key_to_idx, law_to_idxs = load_zalo_corpus(zalo_dir / "legal_corpus.json")
    logger.info("Loaded %d articles across %d laws", len(articles), len(law_to_idxs))

    logger.info("Fitting TF-IDF vectorizer for hard-negative mining & candidate pools...")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=200_000,
    )
    doc_matrix = vectorizer.fit_transform([a["passage"] for a in articles])
    logger.info("TF-IDF doc matrix shape: %s", doc_matrix.shape)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build TRAIN groups (1 positive + K hard negatives)
    train_items = [qa_by_id[qid] for qid in splits["train"] if qid in qa_by_id]
    train_items = [it for it in train_items if normalize_question(it["question"]) not in eval_questions]
    train_q_mat = vectorizer.transform([it["question"] for it in train_items])
    train_top = top_k_tfidf_indices(train_q_mat, doc_matrix, top_k=40)

    train_path = args.out_dir / "reranker_train.jsonl"
    train_groups = 0
    with train_path.open("w", encoding="utf-8") as f:
        for item, cand_idxs in zip(train_items, train_top):
            rel_idxs = [
                key_to_idx[(str(ra["law_id"]), str(ra["article_id"]))]
                for ra in item.get("relevant_articles", [])
                if (str(ra["law_id"]), str(ra["article_id"])) in key_to_idx
            ]
            if not rel_idxs:
                continue
            rel_set = set(rel_idxs)
            for pos_idx in rel_idxs:
                neg_idxs = mine_hard_negatives(
                    pos_idx=pos_idx,
                    rel_idxs=rel_set,
                    tfidf_candidates=cand_idxs,
                    law_to_idxs=law_to_idxs,
                    articles=articles,
                    num_negatives=args.num_negatives,
                    rng=rng,
                )
                rec = {
                    "question_id": str(item["question_id"]),
                    "query": str(item["question"]).strip(),
                    "positive": articles[pos_idx]["passage"],
                    "negatives": [articles[ni]["passage"] for ni in neg_idxs],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                train_groups += 1
    logger.info("Wrote %d training groups -> %s", train_groups, train_path)

    # 2. Build DEV & TEST reranking evaluation pools (pure top-K TF-IDF candidates)
    for split_name in ("dev", "test"):
        split_items = [qa_by_id[qid] for qid in splits[split_name] if qid in qa_by_id]
        q_mat = vectorizer.transform([it["question"] for it in split_items])
        top_lists = top_k_tfidf_indices(q_mat, doc_matrix, top_k=args.eval_pool)

        out_path = args.out_dir / f"reranker_{split_name}.jsonl"
        hits_in_pool = 0
        written = 0
        with out_path.open("w", encoding="utf-8") as f:
            for item, cand_idxs in zip(split_items, top_lists):
                relevant_ids = [
                    [str(ra["law_id"]), str(ra["article_id"])]
                    for ra in item.get("relevant_articles", [])
                ]
                rel_set = {(r[0], r[1]) for r in relevant_ids}
                candidates = [
                    {
                        "law_id": articles[i]["law_id"],
                        "article_id": articles[i]["article_id"],
                        "passage": articles[i]["passage"],
                    }
                    for i in cand_idxs
                ]
                if any((c["law_id"], c["article_id"]) in rel_set for c in candidates):
                    hits_in_pool += 1
                rec = {
                    "question_id": str(item["question_id"]),
                    "query": str(item["question"]).strip(),
                    "relevant_ids": relevant_ids,
                    "candidates": candidates,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
        logger.info(
            "Wrote %d %s eval queries (pool=%d, upper-bound recall@%d=%.3f) -> %s",
            written, split_name, args.eval_pool, args.eval_pool,
            hits_in_pool / max(written, 1), out_path,
        )


if __name__ == "__main__":
    main()
