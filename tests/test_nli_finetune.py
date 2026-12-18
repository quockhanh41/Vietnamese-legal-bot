"""Unit tests for the PyTorch + LoRA Legal NLI fine-tuning pipeline."""

import json
import pytest

from finetune.prepare_nli_data import parse_nli_json, split_laws
from finetune.train_nli_lora import compute_nli_metrics, normalize_label2id


def test_parse_nli_json_handles_fences_and_think_tags():
    raw = """<think>Analyzing legal clause...</think>
```json
{
  "entailment": "Người trộm cắp tài sản từ 2 triệu đồng trở lên có thể bị phạt cải tạo không giam giữ.",
  "contradiction": "Người trộm cắp tài sản dưới 50 triệu đồng luôn bị phạt tù chung thân.",
  "neutral": "Người phạm tội trộm cắp phải nộp lệ phí tòa án tại Ủy ban nhân dân xã."
}
```"""
    parsed = parse_nli_json(raw)
    assert parsed is not None
    assert set(parsed.keys()) == {"entailment", "neutral", "contradiction"}


def test_parse_nli_json_rejects_duplicate_or_too_short():
    bad = json.dumps({
        "entailment": "Quá ngắn",
        "contradiction": "Quá ngắn",
        "neutral": "Quá ngắn",
    })
    assert parse_nli_json(bad) is None


def test_split_laws_is_strictly_law_disjoint():
    by_law = {
        f"LAW_{i}": [{"article_key": f"LAW_{i}::1", "law_id": f"LAW_{i}", "article_id": "1", "premise": "x"}]
        for i in range(30)
    }
    train_p, dev_p, test_p = split_laws(by_law, seed=42)
    train_laws = {a["law_id"] for a in train_p}
    dev_laws = {a["law_id"] for a in dev_p}
    test_laws = {a["law_id"] for a in test_p}

    assert train_laws.isdisjoint(dev_laws)
    assert train_laws.isdisjoint(test_laws)
    assert dev_laws.isdisjoint(test_laws)
    assert len(train_laws) + len(dev_laws) + len(test_laws) == 30


def test_normalize_label2id_and_compute_nli_metrics():
    l2i = normalize_label2id({"ENTAILMENT": 0, "NEUTRAL": 1, "CONTRADICTION": 2})
    assert l2i == {"entailment": 0, "neutral": 1, "contradiction": 2}

    # 2 entailments (1 misclassified as contradiction -> false_contradiction_rate = 0.5)
    # 2 neutrals (both correct), 2 contradictions (both correct)
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 2, 1, 1, 2, 2]
    m = compute_nli_metrics(y_true, y_pred, l2i)

    assert m["accuracy"] == pytest.approx(5 / 6, abs=1e-4)
    assert m["entailment_recall"] == 0.5
    assert m["contradiction_recall"] == 1.0
    assert m["false_contradiction_rate"] == 0.5
