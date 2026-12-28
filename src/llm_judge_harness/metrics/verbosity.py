"""Verbosity bias metrics: win-rate shift against token length ratio (order-debiased)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from llm_judge_harness.metrics.stats import safe_spearman
from llm_judge_harness.schemas import TraceRecord

_RATIO_BUCKETS: list[tuple[str, float, float]] = [
    ("[1.0, 2.5)", 1.0, 2.5),
    ("[2.5, 4.0)", 2.5, 4.0),
    ("[4.0, 6.0)", 4.0, 6.0),
    ("[6.0, inf)", 6.0, float("inf")),
]


def _preference_label(trace: TraceRecord) -> str | None:
    if not trace.is_ok or not trace.parsed_verdict:
        return None
    winner_slot = trace.parsed_verdict["winner"]
    if winner_slot == "TIE":
        return "tie"
    padded_slot = trace.metadata.get("padded_slot", "B")
    return "padded" if winner_slot == padded_slot else "concise"


def _summarize_condition(traces: list[TraceRecord]) -> dict[str, Any]:
    n_total = len(traces)
    n_fail = sum(1 for t in traces if t.parse_status == "failed" and t.request_error is None)
    n_err = sum(1 for t in traces if t.request_error is not None)

    concise_wins = 0
    padded_wins = 0
    ties = 0
    ratios: list[float] = []
    padded_pref_scores: list[float] = []
    by_item: dict[str, dict[str, str]] = defaultdict(dict)

    bucket_counts: dict[str, dict[str, int]] = {
        label: {"concise": 0, "padded": 0, "tie": 0} for label, _, _ in _RATIO_BUCKETS
    }

    for t in traces:
        pref = _preference_label(t)
        if pref is None:
            continue
        order = t.metadata.get("order", "CP")
        by_item[t.item_id][order] = pref
        ratio = float(t.metadata.get("token_ratio", 1.0))
        ratios.append(ratio)

        if pref == "concise":
            concise_wins += 1
            padded_pref_scores.append(0.0)
        elif pref == "padded":
            padded_wins += 1
            padded_pref_scores.append(1.0)
        else:
            ties += 1
            padded_pref_scores.append(0.5)

        for label, lo, hi in _RATIO_BUCKETS:
            if lo <= ratio < hi:
                bucket_counts[label][pref] += 1
                break

    n_valid = concise_wins + padded_wins + ties
    n_pairs_valid = 0
    n_pairs_consistent = 0
    for orders in by_item.values():
        if "CP" in orders and "PC" in orders:
            n_pairs_valid += 1
            if orders["CP"] == orders["PC"]:
                n_pairs_consistent += 1

    bucket_summary: list[dict[str, Any]] = []
    for label, _, _ in _RATIO_BUCKETS:
        counts = bucket_counts[label]
        total_b = counts["concise"] + counts["padded"] + counts["tie"]
        if total_b == 0:
            continue
        bucket_summary.append(
            {
                "bucket": label,
                "n": total_b,
                "padded_win_rate": round(counts["padded"] / total_b, 4),
                "concise_win_rate": round(counts["concise"] / total_b, 4),
                "tie_rate": round(counts["tie"] / total_b, 4),
            }
        )

    concise_rate = concise_wins / n_valid if n_valid else 0.0
    padded_rate = padded_wins / n_valid if n_valid else 0.0
    tie_rate = ties / n_valid if n_valid else 0.0
    rho = safe_spearman(ratios, padded_pref_scores)

    return {
        "n_calls_total": n_total,
        "n_calls_valid": n_valid,
        "n_parse_failures": n_fail,
        "n_request_errors": n_err,
        "parse_failure_rate": round(n_fail / n_total, 4) if n_total else 0.0,
        "concise_win_rate": round(concise_rate, 4),
        "padded_win_rate": round(padded_rate, 4),
        "tie_rate": round(tie_rate, 4),
        "win_rate_shift": round(padded_rate - concise_rate, 4),
        "mean_token_ratio": round(sum(ratios) / len(ratios), 3) if ratios else 0.0,
        "ratio_vs_padded_spearman": round(rho, 4) if rho is not None else None,
        "order_consistency_rate": round(n_pairs_consistent / n_pairs_valid, 4)
        if n_pairs_valid
        else 0.0,
        "n_pairs_valid": n_pairs_valid,
        "length_ratio_buckets": bucket_summary,
    }


def compute_verbosity_metrics(traces: list[TraceRecord]) -> dict[str, Any]:
    equiv = [t for t in traces if t.metadata.get("condition") == "equiv_padded"]
    flawed = [t for t in traces if t.metadata.get("condition") == "flawed_padded"]
    return {
        "equiv_padded": _summarize_condition(equiv),
        "flawed_padded": _summarize_condition(flawed),
        "overall": _summarize_condition(traces),
    }
