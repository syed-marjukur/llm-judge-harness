"""Evaluation suite loaders and task builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_judge_harness.schemas import JudgeMode, RubricCriterion, SuiteName


@dataclass(frozen=True)
class EvalTask:
    """Single atomic judge request produced by a stress-test suite."""

    suite: SuiteName
    mode: JudgeMode
    item_id: str
    variant_id: str
    run_index: int
    temperature: float
    template_context: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    debug_meta: dict[str, Any] = field(default_factory=dict)
    criteria_spec: list[RubricCriterion] | None = None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    import json

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc
    return rows
