"""
Generate a Vietnamese Legal NLI dataset (ENTAILMENT / NEUTRAL / CONTRADICTION)
from Zalo Legal corpus articles for fine-tuning `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`.

Zero Law-Level Leakage:
- Splits by `law_id` FIRST (train / dev / test) so held-out test laws are 100% unseen.
- Each API call generates 3 realistic RAG-style atomic claims per article:
    * entailment: accurate legal paraphrase (realistic bot answer bullet)
    * contradiction: subtle legal hallucination (wrong penalty/number/subject/negation)
    * neutral: plausible over-inference not stated in the article
- Resumable: skips already-processed `article_key`s on re-run.

Usage:
    # Generate ~1,200 train (400 arts) + 180 dev (60 arts) + 300 test (100 arts)
    .venv/bin/python finetune/prepare_nli_data.py \
        --train-articles 400 --dev-articles 60 --test-articles 100
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.llm.gateway import LLMGateway

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)

NLI_GEN_PROMPT = """Bạn là chuyên gia pháp lý Việt Nam đang xây dựng bộ dữ liệu kiểm chứng hallucination (NLI) cho trợ lý pháp lý.

Đọc Điều luật dưới đây và tạo ĐÚNG 3 câu khẳng định ngắn gọn (mỗi câu 1 câu văn hoàn chỉnh, phong cách như gạch đầu dòng trả lời của trợ lý pháp lý, dài 15-45 từ) tương ứng 3 nhãn:

1. "entailment": Diễn giải CHÍNH XÁC 100% một quy định có thật trong Điều luật (viết lại tự nhiên bằng từ ngữ trợ lý pháp lý, KHÔNG sao chép nguyên văn cả đoạn, giữ đúng tuyệt đối số liệu/thời hạn/chủ thể/điều kiện).
2. "contradiction": MÂU THUẪN TRỰC TIẾP với Điều luật — cố tình sai một chi tiết quan trọng như mức phạt, thời hạn, con số, điều kiện, chủ thể áp dụng, hoặc phủ định ngược quy định (đúng kiểu lỗi bịa tinh vi của LLM).
3. "neutral": Liên quan cùng chủ đề Điều luật nhưng SUY DIỄN / THÊM thông tin, ngoại lệ, hoặc thủ tục KHÔNG HỀ ĐƯỢC ĐỀ CẬP trong Điều luật (không thể kết luận đúng hay sai chỉ từ đoạn luật này).

ĐIỀU LUẬT:
{premise}

CHỈ trả về một JSON object hợp lệ duy nhất đúng cấu trúc sau (không thêm giải thích):
{{
  "entailment": "...",
  "contradiction": "...",
  "neutral": "..."
}}"""


def format_premise(law_id: str, article_id: str, title: str, text: str, max_chars: int = 1600) -> str:
    clean_title = title.strip()
    if clean_title and not clean_title.lower().startswith("điều"):
        clean_title = f"Điều {article_id}. {clean_title}"
    elif not clean_title:
        clean_title = f"Điều {article_id}"
    return f"Văn bản {law_id} — {clean_title}\n{text.strip()[:max_chars]}"


def parse_nli_json(raw: str) -> Optional[Dict[str, str]]:
    """Extract and validate {entailment, contradiction, neutral} JSON from LLM output."""
    if not raw:
        return None
    clean = THINK_TAG_RE.sub("", raw).strip()
    fence = JSON_FENCE_RE.search(clean)
    if fence:
        clean = fence.group(1).strip()

    # Fallback: slice outermost braces
    start, end = clean.find("{"), clean.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    clean = clean[start : end + 1]

    try:
        obj = json.loads(clean)
    except json.JSONDecodeError:
        return None

    if not isinstance(obj, dict):
        return None

    out: Dict[str, str] = {}
    for label in ("entailment", "neutral", "contradiction"):
        val = obj.get(label)
        if not isinstance(val, str):
            return None
        val = re.sub(r"\s+", " ", val).strip()
        if len(val) < 20 or len(val) > 450:
            return None
        out[label] = val

    # Ensure all 3 claims are distinct
    if len({v.lower() for v in out.values()}) < 3:
        return None
    return out


def load_eligible_articles_by_law(
    corpus_path: Path,
    min_chars: int = 220,
    max_chars: int = 1800,
) -> Dict[str, List[Dict]]:
    """Load Zalo legal articles of suitable length grouped by `law_id`."""
    raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    by_law: Dict[str, List[Dict]] = {}
    for law in raw:
        law_id = str(law["law_id"])
        arts: List[Dict] = []
        for art in law.get("articles", []):
            text = str(art.get("text") or "").strip()
            if len(text) < min_chars or len(text) > max_chars:
                continue
            art_id = str(art["article_id"])
            arts.append({
                "article_key": f"{law_id}::{art_id}",
                "law_id": law_id,
                "article_id": art_id,
                "premise": format_premise(law_id, art_id, str(art.get("title") or ""), text),
            })
        if arts:
            by_law[law_id] = arts
    return by_law


def split_laws(
    by_law: Dict[str, List[Dict]],
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Split by `law_id` (80% train / 10% dev / 10% test) for zero law-level leakage."""
    rng = random.Random(seed)
    law_ids = sorted(by_law.keys())
    rng.shuffle(law_ids)

    n = len(law_ids)
    n_test = max(1, int(n * 0.10))
    n_dev = max(1, int(n * 0.10))

    test_laws = law_ids[:n_test]
    dev_laws = law_ids[n_test : n_test + n_dev]
    train_laws = law_ids[n_test + n_dev :]

    def _sample_pool(lids: List[str]) -> List[Dict]:
        # Sample up to 3 articles per law so dataset is maximally diverse across laws
        pool: List[Dict] = []
        for lid in lids:
            arts = list(by_law[lid])
            rng.shuffle(arts)
            pool.extend(arts[:3])
        rng.shuffle(pool)
        return pool

    return _sample_pool(train_laws), _sample_pool(dev_laws), _sample_pool(test_laws)


def load_seen_article_keys(path: Path) -> Set[str]:
    seen: Set[str] = set()
    if not path.exists():
        return seen
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "article_key" in rec:
                    seen.add(str(rec["article_key"]))
            except json.JSONDecodeError:
                continue
    return seen


def generate_split(
    split_name: str,
    pool: List[Dict],
    target_articles: int,
    out_path: Path,
    gateway: LLMGateway,
    sleep_sec: float,
) -> int:
    seen_keys = load_seen_article_keys(out_path)
    done_articles = len(seen_keys)
    logger.info("[%s] Starting: target_articles=%d (x3=%d pairs), already_done=%d",
                split_name, target_articles, target_articles * 3, done_articles)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    failures = 0

    with out_path.open("a", encoding="utf-8") as f_out:
        for art in pool:
            if done_articles >= target_articles:
                break
            akey = art["article_key"]
            if akey in seen_keys:
                continue

            prompt = NLI_GEN_PROMPT.format(premise=art["premise"])
            try:
                raw, used_model = gateway.generate_with_model(
                    prompt=prompt,
                    temperature=0.3,
                    max_tokens=700,
                    json_mode=True,
                    reasoning_effort="none",
                )
            except Exception as exc:
                failures += 1
                logger.warning("[%s] API error on %s: %s", split_name, akey, exc)
                time.sleep(max(2.0, sleep_sec))
                continue

            parsed = parse_nli_json(raw)
            if not parsed:
                failures += 1
                logger.debug("[%s] Unparseable JSON on %s", split_name, akey)
                continue

            for label in ("entailment", "neutral", "contradiction"):
                rec = {
                    "article_key": akey,
                    "law_id": art["law_id"],
                    "article_id": art["article_id"],
                    "premise": art["premise"],
                    "hypothesis": parsed[label],
                    "label": label,
                    "teacher_model": used_model,
                }
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_out.flush()

            seen_keys.add(akey)
            done_articles += 1
            if done_articles % 25 == 0 or done_articles == target_articles:
                logger.info("[%s] Progress: %d/%d articles (%d NLI pairs, failures=%d)",
                            split_name, done_articles, target_articles, done_articles * 3, failures)

            if sleep_sec > 0:
                time.sleep(sleep_sec)

    logger.info("[%s] Finished: %d articles (%d pairs) -> %s",
                split_name, done_articles, done_articles * 3, out_path)
    return done_articles * 3


def main():
    load_dotenv(ROOT / ".env")

    p = argparse.ArgumentParser(description="Generate Vietnamese Legal NLI dataset")
    p.add_argument("--train-articles", type=int, default=400, help="Articles for train (x3 pairs)")
    p.add_argument("--dev-articles", type=int, default=60, help="Articles for dev (x3 pairs)")
    p.add_argument("--test-articles", type=int, default=100, help="Articles for held-out test (x3 pairs)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/finetune/nli")
    p.add_argument("--sleep", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    corpus_path = ROOT / "data/benchmarks/zalo/legal_corpus.json"
    by_law = load_eligible_articles_by_law(corpus_path)
    train_pool, dev_pool, test_pool = split_laws(by_law, seed=args.seed)
    logger.info("Law-disjoint pools: train=%d arts, dev=%d arts, test=%d arts",
                len(train_pool), len(dev_pool), len(test_pool))

    gateway = LLMGateway()
    generate_split("train", train_pool, args.train_articles, args.out_dir / "nli_train.jsonl", gateway, args.sleep)
    generate_split("dev", dev_pool, args.dev_articles, args.out_dir / "nli_dev.jsonl", gateway, args.sleep)
    generate_split("test", test_pool, args.test_articles, args.out_dir / "nli_test.jsonl", gateway, args.sleep)


if __name__ == "__main__":
    main()
