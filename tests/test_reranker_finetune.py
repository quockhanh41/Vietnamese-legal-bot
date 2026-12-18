"""Unit tests for the PyTorch + LoRA Cross-Encoder Reranker fine-tuning pipeline."""

import json
import random
from pathlib import Path

import pytest
import torch

from finetune.prepare_reranker_data import format_article_text, mine_hard_negatives
from finetune.train_reranker_lora import RerankerGroupDataset, compute_ranking_loss


def test_format_article_text_prefixes_dieu_when_missing():
    out = format_article_text("100/2015/QH13", "173", "Tội trộm cắp tài sản", "Nội dung điều luật.")
    assert out.startswith("100/2015/QH13 — Điều 173. Tội trộm cắp tài sản\n")

    out2 = format_article_text("100/2015/QH13", "173", "Điều 173. Tội trộm cắp", "Nội dung.")
    assert out2.startswith("100/2015/QH13 — Điều 173. Tội trộm cắp\n")
    assert "Điều 173. Điều 173" not in out2


def test_mine_hard_negatives_excludes_all_positives_and_uses_same_law():
    articles = [
        {"law_id": "L1", "article_id": str(i), "passage": f"L1 art {i}"} for i in range(6)
    ] + [
        {"law_id": "L2", "article_id": str(i), "passage": f"L2 art {i}"} for i in range(6)
    ]
    law_to_idxs = {"L1": list(range(6)), "L2": list(range(6, 12))}
    rel_idxs = {0, 1}
    tfidf_cands = [0, 6, 7, 1, 8, 9, 10, 11]

    negs = mine_hard_negatives(
        pos_idx=0,
        rel_idxs=rel_idxs,
        tfidf_candidates=tfidf_cands,
        law_to_idxs=law_to_idxs,
        articles=articles,
        num_negatives=6,
        rng=random.Random(42),
    )
    assert len(negs) == 6
    assert len(set(negs)) == 6
    assert not (set(negs) & rel_idxs)
    # Includes both cross-law TF-IDF hard negatives and same-law L1 distractors
    assert any(i in law_to_idxs["L1"] for i in negs)
    assert any(i in law_to_idxs["L2"] for i in negs)


def test_compute_ranking_loss_prefers_positive_ranked_first():
    good_logits = torch.tensor([[5.0, -2.0, -3.0, -4.0], [4.0, -1.0, -2.0, -3.0]])
    bad_logits = torch.tensor([[-3.0, 4.0, 2.0, 1.0], [-2.0, 3.0, 1.0, 0.5]])

    good_loss = compute_ranking_loss(good_logits, bce_weight=0.1)
    bad_loss = compute_ranking_loss(bad_logits, bce_weight=0.1)
    assert good_loss.item() < bad_loss.item()
    assert good_loss.item() < 0.1


def test_compute_ranking_loss_rejects_invalid_shape():
    with pytest.raises(ValueError):
        compute_ranking_loss(torch.tensor([1.0, 2.0]))
    with pytest.raises(ValueError):
        compute_ranking_loss(torch.tensor([[1.0]]))


def test_reranker_group_dataset_loads_jsonl(tmp_path: Path):
    p = tmp_path / "train.jsonl"
    rec = {
        "question_id": "q1",
        "query": "Trộm cắp bị phạt gì?",
        "positive": "Điều 173...",
        "negatives": ["Điều 174...", "Điều 175...", "Điều 176..."],
    }
    p.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")

    ds = RerankerGroupDataset(p, max_negatives=2)
    assert len(ds) == 1
    assert ds[0]["query"] == "Trộm cắp bị phạt gì?"
    assert len(ds[0]["passages"]) == 3  # 1 positive + 2 negatives
