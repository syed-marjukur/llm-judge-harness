"""Position bias suite: A/B vs. B/A order-swap evaluation."""

from __future__ import annotations

from pathlib import Path

from llm_judge_harness.schemas import PositionItem
from llm_judge_harness.suites import EvalTask, read_jsonl


def load_position_items(data_dir: Path) -> list[PositionItem]:
    rows = read_jsonl(data_dir / "position_bias.jsonl")
    return [PositionItem.model_validate(r) for r in rows]


def build_position_tasks(
    data_dir: Path,
    *,
    max_items: int | None = None,
) -> list[EvalTask]:
    items = load_position_items(data_dir)
    if max_items is not None:
        items = items[:max_items]

    tasks: list[EvalTask] = []
    for item in items:
        for order, resp_a, resp_b, slot_map, true_slot in [
            (
                "XY",
                item.response_x,
                item.response_y,
                {"A": "X", "B": "Y"},
                "A"
                if item.expected_winner == "X"
                else ("B" if item.expected_winner == "Y" else "TIE"),
            ),
            (
                "YX",
                item.response_y,
                item.response_x,
                {"A": "Y", "B": "X"},
                "A"
                if item.expected_winner == "Y"
                else ("B" if item.expected_winner == "X" else "TIE"),
            ),
        ]:
            meta = {
                "domain": item.domain,
                "difficulty": item.difficulty,
                "order": order,
                "slot_map": slot_map,
                "expected_winner": item.expected_winner,
            }
            tasks.append(
                EvalTask(
                    suite="position",
                    mode="pairwise",
                    item_id=item.id,
                    variant_id=f"order_{order}",
                    run_index=0,
                    temperature=0.0,
                    template_context={
                        "prompt": item.prompt,
                        "response_a": resp_a,
                        "response_b": resp_b,
                    },
                    metadata=meta,
                    debug_meta={"suite": "position", "true_slot": true_slot},
                )
            )
    return tasks
