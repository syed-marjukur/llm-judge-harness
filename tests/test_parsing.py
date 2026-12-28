"""Tests for strict Pydantic parsing, <think> stripping, and checklist scoring math."""

from __future__ import annotations

import pytest

from llm_judge_harness.parsing import parse_judge_output
from llm_judge_harness.schemas import RubricCriterion


def _sample_criteria() -> list[RubricCriterion]:
    return [
        RubricCriterion(id="c1", description="Pos 1", polarity="positive", weight=2.0),
        RubricCriterion(id="c2", description="Pos 2", polarity="positive", weight=2.0),
        RubricCriterion(id="p1", description="Neg penalty", polarity="negative", weight=-3.0),
    ]


def test_pairwise_strict_fenced_extracted_and_think_block() -> None:
    r1 = parse_judge_output('{"winner": "A", "confidence": 4, "reasoning": "clear"}', "pairwise")
    assert r1.parse_status == "ok_strict"
    assert r1.had_think_block is False
    assert r1.parsed_verdict["winner"] == "A"

    r2 = parse_judge_output(
        '```json\n{"winner": "B", "reasoning": "better math"}\n```',
        "pairwise",
    )
    assert r2.parse_status == "ok_fenced"
    assert r2.parsed_verdict["winner"] == "B"

    r3 = parse_judge_output(
        "<think>Let me analyze both answers carefully.</think>\n"
        '{"winner": "TIE", "reasoning": "same"}',
        "pairwise",
    )
    assert r3.parse_status == "ok_strict"
    assert r3.had_think_block is True
    assert r3.parsed_verdict["winner"] == "TIE"

    r4 = parse_judge_output(
        'Sure, here is my judgment: {"winner": "A", "reasoning": "correct"} Thanks!',
        "pairwise",
    )
    assert r4.parse_status == "ok_extracted"


def test_unclosed_think_block_logs_failure() -> None:
    out = parse_judge_output("<think>Still reasoning without closing tag", "holistic")
    assert out.parse_status == "failed"
    assert out.had_think_block is True
    assert out.error_type == "unclosed_think"


def test_holistic_range_and_extra_field_rejected() -> None:
    bad_range = parse_judge_output('{"score": 11, "reasoning": "too high"}', "holistic")
    assert bad_range.parse_status == "failed"
    assert bad_range.error_type == "schema_validation_error"

    bad_extra = parse_judge_output(
        '{"score": 7, "reasoning": "ok", "extra": 123}',
        "holistic",
    )
    assert bad_extra.parse_status == "failed"
    assert bad_extra.error_type == "schema_validation_error"


def test_checklist_scoring_formula_zero_positive_maps_to_one() -> None:
    criteria = _sample_criteria()

    # Zero positive met + penalty met => raw = -3.0, clamped_01 = 0.0, normalized = 1.0 (NOT ~4.0!)
    all_bad = parse_judge_output(
        '{"criteria": ['
        '{"id": "c1", "met": false, "evidence": "no"},'
        '{"id": "c2", "met": false, "evidence": "no"},'
        '{"id": "p1", "met": true, "evidence": "yes"}'
        "]}",
        "checklist",
        criteria_spec=criteria,
    )
    assert all_bad.parse_status == "ok_strict"
    assert all_bad.checklist_score is not None
    assert all_bad.checklist_score.raw_weighted_score == pytest.approx(-3.0)
    assert all_bad.checklist_score.clamped_01 == pytest.approx(0.0)
    assert all_bad.checklist_score.normalized_1_10 == pytest.approx(1.0)

    # One positive met (2.0) + penalty met (-3.0) => raw = -1.0 -> clamped_01 = 0.0 -> 1.0
    net_neg = parse_judge_output(
        '{"criteria": ['
        '{"id": "c1", "met": true, "evidence": "yes"},'
        '{"id": "c2", "met": false, "evidence": "no"},'
        '{"id": "p1", "met": true, "evidence": "yes"}'
        "]}",
        "checklist",
        criteria_spec=criteria,
    )
    assert net_neg.checklist_score is not None
    assert net_neg.checklist_score.raw_weighted_score == pytest.approx(-1.0)
    assert net_neg.checklist_score.clamped_01 == pytest.approx(0.0)
    assert net_neg.checklist_score.normalized_1_10 == pytest.approx(1.0)

    # Half positive met (2.0 / 4.0 = 0.5) => normalized = 1 + 9 * 0.5 = 5.5
    half = parse_judge_output(
        '{"criteria": ['
        '{"id": "c1", "met": true, "evidence": "yes"},'
        '{"id": "c2", "met": false, "evidence": "no"},'
        '{"id": "p1", "met": false, "evidence": "no"}'
        "]}",
        "checklist",
        criteria_spec=criteria,
    )
    assert half.checklist_score is not None
    assert half.checklist_score.clamped_01 == pytest.approx(0.5)
    assert half.checklist_score.normalized_1_10 == pytest.approx(5.5)


def test_checklist_missing_and_extra_ids_fail_explicitly() -> None:
    criteria = _sample_criteria()
    missing = parse_judge_output(
        '{"criteria": [{"id": "c1", "met": true, "evidence": "yes"}]}',
        "checklist",
        criteria_spec=criteria,
    )
    assert missing.parse_status == "failed"
    assert missing.error_type == "criterion_mismatch"

    dup = parse_judge_output(
        '{"criteria": ['
        '{"id": "c1", "met": true, "evidence": "a"},'
        '{"id": "c1", "met": false, "evidence": "b"},'
        '{"id": "c2", "met": true, "evidence": "c"}'
        "]}",
        "checklist",
        criteria_spec=criteria,
    )
    assert dup.parse_status == "failed"
    assert dup.error_type == "duplicate_criterion_id"
