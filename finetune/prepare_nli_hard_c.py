"""
Generate targeted Group C hard examples (swapped authority/subject, fake exceptions
to prohibited rules, ignored exclusions/exceptions, and late-clause entailments)
from the TRAIN law pool ONLY (strictly disjoint from dev & test laws).

Merges existing `nli_train.jsonl` (v1) + `nli_train_hard_c.jsonl` into
`nli_train_v2.jsonl` so v2 trains cleanly from Base with zero catastrophic forgetting.

Usage:
    .venv/bin/python finetune/prepare_nli_hard_c.py --target-articles 200
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Set

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from finetune.prepare_nli_data import (
    load_eligible_articles_by_law,
    load_seen_article_keys,
    parse_nli_json,
    split_laws,
)
from src.llm.gateway import LLMGateway

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

HARD_C_PROMPT = """Bạn là chuyên gia pháp lý Việt Nam tạo các mẫu kiểm chứng NLI KHÓ (adversarial legal NLI) để khắc phục 3 lỗi tinh vi của model hiện tại.

Đọc KỸ toàn bộ Điều luật dưới đây (kể cả các khoản cuối) và tạo ĐÚNG 3 câu khẳng định ngắn gọn (15-45 từ mỗi câu):

1. "entailment": Diễn giải CHÍNH XÁC 100% một quy định cụ thể nằm ở phần GIỮA hoặc CUỐI của Điều luật (paraphrase tự nhiên, giữ đúng tuyệt đối chủ thể, ngoại lệ, thời hạn, con số).
2. "contradiction": Tạo lỗi MÂU THUẪN TINH VI theo ĐÚNG MỘT trong 3 kiểu sau (chọn kiểu khớp nhất với Điều luật):
   - (C1) HOÁN ĐỔI CHỦ THỂ / THẨM QUYỀN: đổi cơ quan "chủ trì" thành cơ quan "phối hợp", hoặc đổi quyền/nghĩa vụ của đối tượng A sang đối tượng B.
   - (C2) THÊM NGOẠI LỆ GIẢ VÀO QUY ĐỊNH BẮT BUỘC / NGHIÊM CẤM: biến hành vi bị nghiêm cấm tuyệt đối thành "được phép nếu có thỏa thuận/văn bản", hoặc biến nghĩa vụ bắt buộc thành "chỉ cần khi...".
   - (C3) BỎ SÓT NGOẠI LỆ / LOẠI TRỪ: nếu luật ghi "trừ trường hợp X / không áp dụng cho X", viết thành "áp dụng cho cả X / mọi trường hợp".
3. "neutral": Liên quan cùng chủ đề Điều luật nhưng thêm thủ tục, lệ phí, chế tài, hoặc điều kiện KHÔNG HỀ CÓ trong đoạn luật này.

ĐIỀU LUẬT:
{premise}

CHỈ trả về một JSON object hợp lệ duy nhất đúng cấu trúc sau:
{{
  "entailment": "...",
  "contradiction": "...",
  "neutral": "..."
}}"""


def main():
    load_dotenv(ROOT / ".env")

    p = argparse.ArgumentParser(description="Generate Group C hard NLI examples (train pool only)")
    p.add_argument("--target-articles", type=int, default=200, help="New hard-case articles (x3 pairs)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data/finetune/nli")
    p.add_argument("--sleep", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    corpus_path = ROOT / "data/benchmarks/zalo/legal_corpus.json"
    by_law = load_eligible_articles_by_law(corpus_path)
    # Exact same seed=42 law-disjoint split as v1 -> 100% guaranteed zero overlap with dev/test!
    train_pool, _, _ = split_laws(by_law, seed=args.seed)

    v1_train_path = args.out_dir / "nli_train.jsonl"
    hard_path = args.out_dir / "nli_train_hard_c.jsonl"
    v2_train_path = args.out_dir / "nli_train_v2.jsonl"

    v1_keys: Set[str] = load_seen_article_keys(v1_train_path)
    hard_keys: Set[str] = load_seen_article_keys(hard_path)
    done = len(hard_keys)

    logger.info("Train pool=%d arts | v1_used=%d | hard_c_done=%d / target=%d",
                len(train_pool), len(v1_keys), done, args.target_articles)

    gateway = LLMGateway()
    failures = 0

    with hard_path.open("a", encoding="utf-8") as f_out:
        for art in train_pool:
            if done >= args.target_articles:
                break
            akey = art["article_key"]
            if akey in v1_keys or akey in hard_keys:
                continue

            try:
                raw, used_model = gateway.generate_with_model(
                    prompt=HARD_C_PROMPT.format(premise=art["premise"]),
                    temperature=0.35,
                    max_tokens=700,
                    json_mode=True,
                    reasoning_effort="none",
                )
            except Exception as exc:
                failures += 1
                logger.warning("API error on %s: %s", akey, exc)
                time.sleep(max(2.0, args.sleep))
                continue

            parsed = parse_nli_json(raw)
            if not parsed:
                failures += 1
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
                    "subset": "hard_c",
                }
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_out.flush()

            hard_keys.add(akey)
            done += 1
            if done % 25 == 0 or done == args.target_articles:
                logger.info("Hard-C progress: %d/%d articles (%d pairs, failures=%d)",
                            done, args.target_articles, done * 3, failures)
            if args.sleep > 0:
                time.sleep(args.sleep)

    # Combine v1 + hard_c into nli_train_v2.jsonl (shuffled cleanly by DataLoader during training)
    v1_lines = [ln for ln in v1_train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hard_lines = [ln for ln in hard_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    v2_train_path.write_text("\n".join(v1_lines + hard_lines) + "\n", encoding="utf-8")
    logger.info("Combined v2 train set: %d (v1) + %d (hard_c) = %d pairs -> %s",
                len(v1_lines), len(hard_lines), len(v1_lines) + len(hard_lines), v2_train_path)


if __name__ == "__main__":
    main()
