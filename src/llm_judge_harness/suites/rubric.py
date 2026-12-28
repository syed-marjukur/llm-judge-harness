"""Rubric consistency suite: holistic 1-10 Likert vs. weighted checklist across repeats."""

from __future__ import annotations

from pathlib import Path

from llm_judge_harness.schemas import RubricItem
from llm_judge_harness.suites import EvalTask, read_jsonl


def load_rubric_items(data_dir: Path) -> list[RubricItem]:
    rows = read_jsonl(data_dir / "rubric_consistency.jsonl")
    return [RubricItem.model_validate(r) for r in rows]


def build_rubric_tasks(
    data_dir: Path,
    *,
    temperatures: list[float],
    repeats: int,
    max_items: int | None = None,
) -> list[EvalTask]:
    items = load_rubric_items(data_dir)
    if max_items is not None:
        items = items[:max_items]

    tasks: list[EvalTask] = []
    for item in items:
        criteria_dicts = [c.model_dump() for c in item.criteria]
        criteria_meta = [
            {"id": c.id, "polarity": c.polarity, "weight": c.weight} for c in item.criteria
        ]
        for cand in item.candidates:
            for temp in temperatures:
                for run_idx in range(repeats):
                    base_meta = {
                        "domain": item.domain,
                        "difficulty": item.difficulty,
                        "candidate_id": cand.candidate_id,
                        "quality_tier": cand.quality_tier,
                        "tier_label": cand.tier_label,
                    }
                    temp_tag = f"T{temp:.1f}".replace(".", "p")
                    # Holistic Likert mode
                    tasks.append(
                        EvalTask(
                            suite="rubric",
                            mode="holistic",
                            item_id=f"{item.id}__{cand.candidate_id}",
                            variant_id=f"holistic__{temp_tag}__r{run_idx}",
                            run_index=run_idx,
                            temperature=temp,
                            template_context={
                                "prompt": item.prompt,
                                "response": cand.response,
                            },
                            metadata=base_meta,
                            debug_meta={
                                "suite": "rubric",
                                "quality_tier": cand.quality_tier,
                            },
                        )
                    )
                    # Decomposed weighted checklist mode
                    tasks.append(
                        EvalTask(
                            suite="rubric",
                            mode="checklist",
                            item_id=f"{item.id}__{cand.candidate_id}",
                            variant_id=f"checklist__{temp_tag}__r{run_idx}",
                            run_index=run_idx,
                            temperature=temp,
                            template_context={
                                "prompt": item.prompt,
                                "response": cand.response,
                                "criteria": criteria_dicts,
                            },
                            metadata={
                                **base_meta,
                                "criteria_meta": criteria_meta,
                            },
                            debug_meta={
                                "suite": "rubric",
                                "quality_tier": cand.quality_tier,
                                "criteria": criteria_meta,
                            },
                            criteria_spec=item.criteria,
                        )
                    )
    return tasks
