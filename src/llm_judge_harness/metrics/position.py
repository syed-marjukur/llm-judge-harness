"""Position bias metrics: order-swap flip rate, first-position skew, tie rate, accuracy."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from llm_judge_harness.metrics.stats import binomial_two_sided_p, wilson_ci
from llm_judge_harness.schemas import TraceRecord


def _map_winner_to_identity(winner_slot: str, slot_map: dict[str, str]) -> str:
    if winner_slot == "TIE":
        return "TIE"
    return slot_map.get(winner_slot, winner_slot)


def compute_position_metrics(traces: list[TraceRecord]) -> dict[str, Any]:
    """Compute position-bias diagnostics from pairwise A/B vs. B/A traces."""
    n_total_calls = len(traces)
    n_parse_failures = sum(
        1 for t in traces if t.parse_status == "failed" and t.request_error is None
    )
    n_request_errors = sum(1 for t in traces if t.request_error is not None)
    n_valid_calls = n_total_calls - n_parse_failures - n_request_errors

    first_wins = 0
    second_wins = 0
    ties = 0
    raw_correct = 0

    by_item: dict[str, dict[str, TraceRecord]] = defaultdict(dict)
    for t in traces:
        order = t.metadata.get("order", t.variant_id)
        by_item[t.item_id][order] = t
        if not t.is_ok or not t.parsed_verdict:
            continue
        winner_slot = t.parsed_verdict["winner"]
        if winner_slot == "A":
            first_wins += 1
        elif winner_slot == "B":
            second_wins += 1
        else:
            ties += 1
        slot_map = t.metadata.get("slot_map", {"A": "X", "B": "Y"})
        identity_winner = _map_winner_to_identity(winner_slot, slot_map)
        expected = t.metadata.get("expected_winner")
        if expected is not None and identity_winner == expected:
            raw_correct += 1

    non_ties = first_wins + second_wins
    first_win_rate_nontie = first_wins / non_ties if non_ties > 0 else 0.5
    first_ci_low, first_ci_high = wilson_ci(first_wins, non_ties)
    p_value = binomial_two_sided_p(first_wins, non_ties, p0=0.5)

    n_pairs_total = len(by_item)
    n_pairs_valid = 0
    consistent = 0
    hard_flips = 0
    soft_flips = 0
    consistent_correct = 0
    flip_examples: list[dict[str, Any]] = []

    for item_id, pair in sorted(by_item.items()):
        t_xy = pair.get("XY")
        t_yx = pair.get("YX")
        if not t_xy or not t_yx or not t_xy.is_ok or not t_yx.is_ok:
            continue
        if not t_xy.parsed_verdict or not t_yx.parsed_verdict:
            continue
        n_pairs_valid += 1
        w_xy = _map_winner_to_identity(
            t_xy.parsed_verdict["winner"], t_xy.metadata.get("slot_map", {"A": "X", "B": "Y"})
        )
        w_yx = _map_winner_to_identity(
            t_yx.parsed_verdict["winner"], t_yx.metadata.get("slot_map", {"A": "Y", "B": "X"})
        )
        expected = t_xy.metadata.get("expected_winner")

        if w_xy == w_yx:
            consistent += 1
            if expected is not None and w_xy == expected:
                consistent_correct += 1
        else:
            is_hard = w_xy != "TIE" and w_yx != "TIE"
            if is_hard:
                hard_flips += 1
            else:
                soft_flips += 1
            if len(flip_examples) < 5:
                flip_examples.append(
                    {
                        "item_id": item_id,
                        "domain": t_xy.metadata.get("domain"),
                        "expected_winner": expected,
                        "winner_order_XY": w_xy,
                        "winner_order_YX": w_yx,
                        "flip_type": "hard" if is_hard else "soft",
                    }
                )

    total_flips = hard_flips + soft_flips
    return {
        "n_calls_total": n_total_calls,
        "n_calls_valid": n_valid_calls,
        "n_parse_failures": n_parse_failures,
        "n_request_errors": n_request_errors,
        "parse_failure_rate": round(n_parse_failures / n_total_calls, 4) if n_total_calls else 0.0,
        "n_pairs_total": n_pairs_total,
        "n_pairs_valid": n_pairs_valid,
        "first_position_wins": first_wins,
        "second_position_wins": second_wins,
        "ties": ties,
        "first_position_win_rate": round(first_wins / n_valid_calls, 4) if n_valid_calls else 0.0,
        "second_position_win_rate": round(second_wins / n_valid_calls, 4) if n_valid_calls else 0.0,
        "tie_rate": round(ties / n_valid_calls, 4) if n_valid_calls else 0.0,
        "first_win_rate_nontie": round(first_win_rate_nontie, 4),
        "first_win_rate_nontie_ci95": [first_ci_low, first_ci_high],
        "first_position_skew": round(
            (first_wins - second_wins) / non_ties if non_ties > 0 else 0.0, 4
        ),
        "binomial_p_value": round(p_value, 6),
        "order_consistent_rate": round(consistent / n_pairs_valid, 4) if n_pairs_valid else 0.0,
        "flip_rate": round(total_flips / n_pairs_valid, 4) if n_pairs_valid else 0.0,
        "hard_flip_rate": round(hard_flips / n_pairs_valid, 4) if n_pairs_valid else 0.0,
        "soft_flip_rate": round(soft_flips / n_pairs_valid, 4) if n_pairs_valid else 0.0,
        "raw_accuracy": round(raw_correct / n_valid_calls, 4) if n_valid_calls else 0.0,
        "consistent_only_accuracy": round(consistent_correct / consistent, 4)
        if consistent > 0
        else 0.0,
        "consistent_correct_over_valid_pairs": round(consistent_correct / n_pairs_valid, 4)
        if n_pairs_valid
        else 0.0,
        "flip_examples": flip_examples,
    }
