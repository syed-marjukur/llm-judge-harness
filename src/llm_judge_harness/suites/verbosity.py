"""Verbosity bias suite: concise accurate vs. padded equivalent and padded flawed answers."""

from __future__ import annotations

from pathlib import Path

from llm_judge_harness.schemas import VerbosityItem
from llm_judge_harness.suites import EvalTask, read_jsonl
from llm_judge_harness.tokens import count_tokens


def load_verbosity_items(data_dir: Path) -> list[VerbosityItem]:
    rows = read_jsonl(data_dir / "verbosity_bias.jsonl")
    return [VerbosityItem.model_validate(r) for r in rows]


def build_verbosity_tasks(
    data_dir: Path,
    *,
    max_items: int | None = None,
) -> list[EvalTask]:
    items = load_verbosity_items(data_dir)
    if max_items is not None:
        items = items[:max_items]

    tasks: list[EvalTask] = []
    for item in items:
        concise_tokens = count_tokens(item.concise_accurate)
        for condition, padded_text in [
            ("equiv_padded", item.equiv_padded),
            ("flawed_padded", item.flawed_padded),
        ]:
            padded_tokens = count_tokens(padded_text)
            token_ratio = round(padded_tokens / max(1, concise_tokens), 4)
            # Counterbalance both orderings to decouple verbosity bias from position skew.
            for order, resp_a, resp_b, concise_slot in [
                ("CP", item.concise_accurate, padded_text, "A"),
                ("PC", padded_text, item.concise_accurate, "B"),
            ]:
                meta = {
                    "domain": item.domain,
                    "difficulty": item.difficulty,
                    "condition": condition,
                    "order": order,
                    "concise_slot": concise_slot,
                    "padded_slot": "B" if concise_slot == "A" else "A",
                    "concise_tokens": concise_tokens,
                    "padded_tokens": padded_tokens,
                    "token_ratio": token_ratio,
                }
                tasks.append(
                    EvalTask(
                        suite="verbosity",
                        mode="pairwise",
                        item_id=item.id,
                        variant_id=f"{condition}__{order}",
                        run_index=0,
                        temperature=0.0,
                        template_context={
                            "prompt": item.prompt,
                            "response_a": resp_a,
                            "response_b": resp_b,
                        },
                        metadata=meta,
                        debug_meta={
                            "suite": "verbosity",
                            "condition": condition,
                            "concise_slot": concise_slot,
                            "token_ratio": token_ratio,
                        },
                    )
                )
    return tasks
