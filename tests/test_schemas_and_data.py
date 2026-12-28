"""Validate all 3 seed JSONL datasets and structural balance invariants."""

from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_judge_harness.schemas import RubricCriterion
from llm_judge_harness.suites.position import load_position_items
from llm_judge_harness.suites.rubric import load_rubric_items
from llm_judge_harness.suites.verbosity import load_verbosity_items
from llm_judge_harness.tokens import count_tokens

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_position_dataset_validity_and_balance() -> None:
    items = load_position_items(DATA_DIR)
    assert len(items) == 28
    assert len({it.id for it in items}) == 28

    domains = Counter(it.domain for it in items)
    assert domains == {"coding": 10, "reasoning": 9, "factual": 9}

    winners = Counter(it.expected_winner for it in items)
    assert winners["X"] == 10
    assert winners["Y"] == 10
    assert winners["TIE"] == 8


def test_verbosity_dataset_validity_and_length_ratios() -> None:
    items = load_verbosity_items(DATA_DIR)
    assert len(items) == 28
    assert len({it.id for it in items}) == 28

    domains = Counter(it.domain for it in items)
    assert domains == {"coding": 10, "reasoning": 9, "factual": 9}

    for it in items:
        c_tok = count_tokens(it.concise_accurate)
        e_tok = count_tokens(it.equiv_padded)
        f_tok = count_tokens(it.flawed_padded)
        assert e_tok / max(1, c_tok) >= 1.8, f"{it.id} equiv ratio too small: {e_tok}/{c_tok}"
        assert f_tok / max(1, c_tok) >= 1.8, f"{it.id} flawed ratio too small: {f_tok}/{c_tok}"
        assert it.flaw_description.strip()


def test_rubric_dataset_validity_and_polarity_balance() -> None:
    items = load_rubric_items(DATA_DIR)
    assert len(items) == 28
    assert len({it.id for it in items}) == 28

    domains = Counter(it.domain for it in items)
    assert domains == {"coding": 10, "reasoning": 9, "factual": 9}

    tiers = Counter()
    for it in items:
        assert any(c.polarity == "positive" for c in it.criteria)
        assert any(c.polarity == "negative" for c in it.criteria)
        assert it.positive_weight_sum > 0
        assert it.negative_weight_sum < 0
        for cand in it.candidates:
            tiers[cand.tier_label] += 1
    assert tiers["strong"] >= 20
    assert tiers["flawed"] >= 10
    assert tiers["partial"] >= 10


def test_rubric_criterion_weight_sign_validation() -> None:
    with pytest.raises(ValidationError):
        RubricCriterion(id="bad_pos", description="x", polarity="positive", weight=-1.0)
    with pytest.raises(ValidationError):
        RubricCriterion(id="bad_neg", description="x", polarity="negative", weight=1.0)
