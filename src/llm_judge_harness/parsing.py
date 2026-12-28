"""Strict Pydantic v2 structured output parsing with <think> stripping and error logging."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from llm_judge_harness.schemas import (
    ChecklistScoreBreakdown,
    ChecklistVerdict,
    HolisticScoreVerdict,
    JudgeMode,
    PairwiseVerdict,
    ParseStatus,
    RubricCriterion,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ParseOutcome:
    """Result of parsing a raw LLM judge completion."""

    parse_status: ParseStatus
    had_think_block: bool
    parsed_verdict: dict[str, Any] | None = None
    checklist_score: ChecklistScoreBreakdown | None = None
    error_type: str | None = None
    error_message: str | None = None


def strip_think_blocks(raw_text: str) -> tuple[str, bool]:
    """Strip <think>...</think> wrappers before JSON extraction.

    Returns (cleaned_text, had_think_block).
    If an opening <think> tag has no closing tag, returns ("", True) so the caller
    records a parse failure while flagging had_think_block=True.
    """
    if not raw_text:
        return "", False
    if _THINK_BLOCK_RE.search(raw_text):
        cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
        return cleaned, True
    if _UNCLOSED_THINK_RE.search(raw_text):
        return "", True
    return raw_text.strip(), False


def _extract_balanced_json_object(text: str) -> str | None:
    """Extract the first balanced top-level JSON object respecting string escapes."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def extract_json_candidate(cleaned_text: str) -> tuple[str | None, ParseStatus]:
    """Locate a JSON object and classify extraction strictness."""
    if not cleaned_text:
        return None, "failed"
    if cleaned_text.startswith("{") and cleaned_text.endswith("}"):
        return cleaned_text, "ok_strict"
    fenced = _FENCED_JSON_RE.search(cleaned_text)
    if fenced:
        return fenced.group(1).strip(), "ok_fenced"
    extracted = _extract_balanced_json_object(cleaned_text)
    if extracted is not None:
        return extracted.strip(), "ok_extracted"
    return None, "failed"


def score_checklist(
    verdict: ChecklistVerdict,
    criteria_spec: list[RubricCriterion],
) -> ChecklistScoreBreakdown:
    """Compute raw weighted score, clipped [0,1] score, and normalized [1,10] score.

    Formula:
      raw_weighted_score = sum(weight for c in criteria if c.met)
      clamped_01 = clip(raw_weighted_score / sum(pos_weights), 0.0, 1.0)
      normalized_1_10 = 1.0 + 9.0 * clamped_01
    """
    spec_by_id = {c.id: c for c in criteria_spec}
    pos_sum = sum(c.weight for c in criteria_spec if c.polarity == "positive")
    neg_sum = sum(c.weight for c in criteria_spec if c.polarity == "negative")

    raw_score = 0.0
    pos_met = 0
    neg_met = 0
    for decision in verdict.criteria:
        spec = spec_by_id[decision.id]
        if decision.met:
            raw_score += spec.weight
            if spec.polarity == "positive":
                pos_met += 1
            else:
                neg_met += 1

    ratio = raw_score / pos_sum if pos_sum > 0 else 0.0
    clamped_01 = max(0.0, min(1.0, ratio))
    normalized_1_10 = 1.0 + 9.0 * clamped_01

    return ChecklistScoreBreakdown(
        raw_weighted_score=round(raw_score, 6),
        positive_weight_sum=round(pos_sum, 6),
        negative_weight_sum=round(neg_sum, 6),
        clamped_01=round(clamped_01, 6),
        normalized_1_10=round(normalized_1_10, 6),
        positive_met_count=pos_met,
        negative_met_count=neg_met,
    )


def parse_judge_output(
    raw_text: str,
    mode: JudgeMode,
    criteria_spec: list[RubricCriterion] | None = None,
) -> ParseOutcome:
    """Parse raw model completion strictly according to evaluation mode."""
    cleaned, had_think = strip_think_blocks(raw_text)
    if not cleaned:
        return ParseOutcome(
            parse_status="failed",
            had_think_block=had_think,
            error_type="unclosed_think" if had_think else "empty_output",
            error_message=(
                "Output contained an unclosed <think> block with no final JSON."
                if had_think
                else "Model returned an empty completion."
            ),
        )

    candidate, status = extract_json_candidate(cleaned)
    if candidate is None:
        return ParseOutcome(
            parse_status="failed",
            had_think_block=had_think,
            error_type="no_json_found",
            error_message="No JSON object found in completion.",
        )

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return ParseOutcome(
            parse_status="failed",
            had_think_block=had_think,
            error_type="invalid_json",
            error_message=str(exc),
        )

    if not isinstance(payload, dict):
        return ParseOutcome(
            parse_status="failed",
            had_think_block=had_think,
            error_type="not_json_object",
            error_message=f"Expected JSON object, got {type(payload).__name__}.",
        )

    try:
        if mode == "pairwise":
            verdict = PairwiseVerdict.model_validate(payload)
            return ParseOutcome(
                parse_status=status,
                had_think_block=had_think,
                parsed_verdict=verdict.model_dump(),
            )
        if mode == "holistic":
            verdict_h = HolisticScoreVerdict.model_validate(payload)
            return ParseOutcome(
                parse_status=status,
                had_think_block=had_think,
                parsed_verdict=verdict_h.model_dump(),
            )
        if mode == "checklist":
            verdict_c = ChecklistVerdict.model_validate(payload)
            if criteria_spec is not None:
                expected_ids = [c.id for c in criteria_spec]
                actual_ids = [d.id for d in verdict_c.criteria]
                if len(actual_ids) != len(set(actual_ids)):
                    return ParseOutcome(
                        parse_status="failed",
                        had_think_block=had_think,
                        error_type="duplicate_criterion_id",
                        error_message=f"Duplicate criterion IDs returned: {actual_ids}",
                    )
                missing = sorted(set(expected_ids) - set(actual_ids))
                extra = sorted(set(actual_ids) - set(expected_ids))
                if missing or extra:
                    return ParseOutcome(
                        parse_status="failed",
                        had_think_block=had_think,
                        error_type="criterion_mismatch",
                        error_message=f"Missing IDs: {missing}; extra IDs: {extra}",
                    )
                score = score_checklist(verdict_c, criteria_spec)
            else:
                score = None
            return ParseOutcome(
                parse_status=status,
                had_think_block=had_think,
                parsed_verdict=verdict_c.model_dump(),
                checklist_score=score,
            )
    except ValidationError as exc:
        return ParseOutcome(
            parse_status="failed",
            had_think_block=had_think,
            error_type="schema_validation_error",
            error_message=exc.errors().__repr__(),
        )

    raise ValueError(f"Unsupported judge mode: {mode}")
