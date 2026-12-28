"""Rubric consistency metrics: variance, Cohen's kappa, Krippendorff's alpha, cross-judge corr."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

import numpy as np

from llm_judge_harness.metrics.stats import (
    cohens_kappa_quadratic,
    cohens_kappa_unweighted,
    krippendorffs_alpha_interval,
    krippendorffs_alpha_nominal,
    safe_kendall,
    safe_spearman,
)
from llm_judge_harness.schemas import TraceRecord


def _extract_score_1_10(trace: TraceRecord) -> float | None:
    if not trace.is_ok:
        return None
    if trace.mode == "holistic" and trace.parsed_verdict:
        return float(trace.parsed_verdict["score"])
    if trace.mode == "checklist" and trace.checklist_score is not None:
        return float(trace.checklist_score.normalized_1_10)
    return None


def _round_1_10(score: float) -> int:
    return int(max(1, min(10, round(score))))


def _criterion_reliability(traces: list[TraceRecord], repeats: int) -> dict[str, Any]:
    """Compute per-criterion unweighted binary Cohen's kappa, nominal alpha, and flip rate."""
    # (item_id, criterion_id) -> {run_index: 0/1}
    by_pair: dict[tuple[str, str], dict[int, int]] = defaultdict(dict)
    polarity_map: dict[tuple[str, str], str] = {}

    for t in traces:
        if t.mode != "checklist" or not t.is_ok or not t.parsed_verdict:
            continue
        meta_by_id = {c["id"]: c["polarity"] for c in t.metadata.get("criteria_meta", [])}
        for dec in t.parsed_verdict.get("criteria", []):
            cid = dec["id"]
            key = (t.item_id, cid)
            by_pair[key][t.run_index] = 1 if dec["met"] else 0
            if cid in meta_by_id:
                polarity_map[key] = meta_by_id[cid]

    if not by_pair or repeats < 2:
        return {"n_item_criteria": 0}

    def _stats_for_keys(keys: list[tuple[str, str]]) -> dict[str, Any]:
        if not keys:
            return {"n": 0, "flip_rate": None, "mean_binary_kappa": None, "nominal_alpha": None}
        mat = np.full((len(keys), repeats), np.nan, dtype=float)
        flips = 0
        complete_units = 0
        for row_idx, key in enumerate(keys):
            runs = by_pair[key]
            for r_idx in range(repeats):
                if r_idx in runs:
                    mat[row_idx, r_idx] = float(runs[r_idx])
            if len(runs) >= 2:
                complete_units += 1
                if len(set(runs.values())) > 1:
                    flips += 1

        kappas: list[float] = []
        for r1, r2 in combinations(range(repeats), 2):
            mask = ~np.isnan(mat[:, r1]) & ~np.isnan(mat[:, r2])
            if int(mask.sum()) >= 3:
                k = cohens_kappa_unweighted(mat[mask, r1].astype(int), mat[mask, r2].astype(int))
                if k is not None:
                    kappas.append(k)
        alpha = krippendorffs_alpha_nominal(mat)
        return {
            "n": len(keys),
            "flip_rate": round(flips / complete_units, 4) if complete_units else None,
            "mean_binary_kappa": round(float(np.mean(kappas)), 4) if kappas else None,
            "nominal_alpha": round(alpha, 4) if alpha is not None else None,
        }

    all_keys = sorted(by_pair.keys())
    pos_keys = [k for k in all_keys if polarity_map.get(k) == "positive"]
    neg_keys = [k for k in all_keys if polarity_map.get(k) == "negative"]
    return {
        "n_item_criteria": len(all_keys),
        "overall": _stats_for_keys(all_keys),
        "positive": _stats_for_keys(pos_keys),
        "negative": _stats_for_keys(neg_keys),
    }


def _summarize_condition(traces: list[TraceRecord]) -> dict[str, Any]:
    n_total = len(traces)
    n_fail = sum(1 for t in traces if t.parse_status == "failed" and t.request_error is None)
    n_err = sum(1 for t in traces if t.request_error is not None)
    if n_total == 0:
        return {"n_calls_total": 0}

    repeats = max(t.run_index for t in traces) + 1
    by_item: dict[str, dict[int, float]] = defaultdict(dict)
    tier_by_item: dict[str, int] = {}

    for t in traces:
        if "quality_tier" in t.metadata:
            tier_by_item[t.item_id] = int(t.metadata["quality_tier"])
        score = _extract_score_1_10(t)
        if score is not None:
            by_item[t.item_id][t.run_index] = score

    items = sorted(tier_by_item.keys() | by_item.keys())
    mat = np.full((len(items), repeats), np.nan, dtype=float)
    within_vars: list[float] = []
    within_sds: list[float] = []
    exact_matches = 0
    full_units = 0
    item_means: list[float] = []
    item_tiers: list[int] = []
    tier_scores: dict[int, list[float]] = defaultdict(list)

    for row_idx, item_id in enumerate(items):
        runs = by_item.get(item_id, {})
        vals = []
        for r_idx in range(repeats):
            if r_idx in runs:
                val = runs[r_idx]
                mat[row_idx, r_idx] = val
                vals.append(val)
        if len(vals) >= 2:
            within_vars.append(float(np.var(vals, ddof=1)))
            within_sds.append(float(np.std(vals, ddof=1)))
        if len(vals) == repeats:
            full_units += 1
            rounded = {_round_1_10(v) for v in vals}
            if len(rounded) == 1:
                exact_matches += 1
        if vals and item_id in tier_by_item:
            m = float(np.mean(vals))
            item_means.append(m)
            tier = tier_by_item[item_id]
            item_tiers.append(tier)
            tier_scores[tier].append(m)

    # Quadratic-weighted Cohen's kappa on integer-rounded 1-10 scores across run pairs.
    qwk_values: list[float] = []
    for r1, r2 in combinations(range(repeats), 2):
        mask = ~np.isnan(mat[:, r1]) & ~np.isnan(mat[:, r2])
        if int(mask.sum()) >= 3:
            s1 = [_round_1_10(v) for v in mat[mask, r1]]
            s2 = [_round_1_10(v) for v in mat[mask, r2]]
            qwk = cohens_kappa_quadratic(s1, s2, min_rating=1, max_rating=10)
            if qwk is not None:
                qwk_values.append(qwk)

    # Krippendorff's alpha on continuous interval scores.
    alpha_interval = krippendorffs_alpha_interval(mat)
    tier_rho = safe_spearman([float(t) for t in item_tiers], item_means)

    strong_mean = float(np.mean(tier_scores[2])) if tier_scores[2] else None
    flawed_mean = float(np.mean(tier_scores[0])) if tier_scores[0] else None
    strong_minus_flawed = (
        round(strong_mean - flawed_mean, 4)
        if strong_mean is not None and flawed_mean is not None
        else None
    )

    result: dict[str, Any] = {
        "n_calls_total": n_total,
        "n_calls_valid": n_total - n_fail - n_err,
        "n_parse_failures": n_fail,
        "n_request_errors": n_err,
        "parse_failure_rate": round(n_fail / n_total, 4),
        "n_items": len(items),
        "repeats": repeats,
        "mean_score_1_10": round(float(np.mean(item_means)), 4) if item_means else None,
        "mean_within_var": round(float(np.mean(within_vars)), 4) if within_vars else None,
        "mean_within_sd": round(float(np.mean(within_sds)), 4) if within_sds else None,
        "exact_match_rate": round(exact_matches / full_units, 4) if full_units else None,
        "cohens_kappa_quadratic": round(float(np.mean(qwk_values)), 4) if qwk_values else None,
        "krippendorffs_alpha_interval": round(alpha_interval, 4)
        if alpha_interval is not None
        else None,
        "tier_spearman_rho": round(tier_rho, 4) if tier_rho is not None else None,
        "mean_by_tier": {
            str(k): round(float(np.mean(v)), 4) for k, v in sorted(tier_scores.items())
        },
        "strong_minus_flawed_gap": strong_minus_flawed,
    }
    if traces[0].mode == "checklist":
        result["criterion_agreement"] = _criterion_reliability(traces, repeats)
    return result


def compute_rubric_metrics(traces: list[TraceRecord]) -> dict[str, Any]:
    grouped: dict[tuple[str, float], list[TraceRecord]] = defaultdict(list)
    for t in traces:
        grouped[(t.mode, round(float(t.temperature), 4))].append(t)

    conditions: dict[str, Any] = {}
    for (mode, temp), subset in sorted(grouped.items()):
        key = f"{mode}_T{temp:.1f}"
        conditions[key] = _summarize_condition(subset)

    return {
        "conditions": conditions,
        "modes": sorted({m for m, _ in grouped}),
        "temperatures": sorted({temp for _, temp in grouped}),
    }


def _mean_scores_by_item(
    traces: list[TraceRecord], mode: str, temp: float = 0.0
) -> dict[str, float]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for t in traces:
        if t.mode != mode or abs(float(t.temperature) - temp) > 1e-6:
            continue
        score = _extract_score_1_10(t)
        if score is not None:
            buckets[t.item_id].append(score)
    return {item_id: float(np.mean(vals)) for item_id, vals in buckets.items() if vals}


def compute_cross_judge_metrics(
    rubric_traces_by_model: dict[str, list[TraceRecord]],
    ordered_models: list[str],
) -> dict[str, Any]:
    """Compute cross-judge Spearman rho, Kendall tau, and rank-inversion rates at T=0.0."""
    result: dict[str, Any] = {
        "models": ordered_models,
        "temperature_reference": 0.0,
        "by_mode": {},
    }

    for mode in ("holistic", "checklist"):
        scores_by_model = {
            m: _mean_scores_by_item(rubric_traces_by_model.get(m, []), mode=mode, temp=0.0)
            for m in ordered_models
        }
        spearman_mat: dict[str, dict[str, float | None]] = {}
        kendall_mat: dict[str, dict[str, float | None]] = {}
        inversions_vs_ref: dict[str, float | None] = {}

        ref_model = ordered_models[-1] if ordered_models else None
        for m1 in ordered_models:
            spearman_mat[m1] = {}
            kendall_mat[m1] = {}
            for m2 in ordered_models:
                if m1 == m2:
                    spearman_mat[m1][m2] = 1.0 if scores_by_model[m1] else None
                    kendall_mat[m1][m2] = 1.0 if scores_by_model[m1] else None
                    continue
                common = sorted(set(scores_by_model[m1]) & set(scores_by_model[m2]))
                v1 = [scores_by_model[m1][k] for k in common]
                v2 = [scores_by_model[m2][k] for k in common]
                rho = safe_spearman(v1, v2)
                tau = safe_kendall(v1, v2)
                spearman_mat[m1][m2] = round(rho, 4) if rho is not None else None
                kendall_mat[m1][m2] = round(tau, 4) if tau is not None else None

            if ref_model and m1 != ref_model:
                common = sorted(set(scores_by_model[m1]) & set(scores_by_model[ref_model]))
                total_pairs = 0
                inverted = 0
                for a, b in combinations(common, 2):
                    d1 = scores_by_model[m1][a] - scores_by_model[m1][b]
                    d_ref = scores_by_model[ref_model][a] - scores_by_model[ref_model][b]
                    if abs(d1) < 1e-6 or abs(d_ref) < 1e-6:
                        continue
                    total_pairs += 1
                    if d1 * d_ref < 0:
                        inverted += 1
                inversions_vs_ref[m1] = (
                    round(inverted / total_pairs, 4) if total_pairs > 0 else None
                )

        result["by_mode"][mode] = {
            "reference_model": ref_model,
            "spearman_matrix": spearman_mat,
            "kendall_matrix": kendall_mat,
            "rank_inversion_rate_vs_ref": inversions_vs_ref,
        }

    # Also compute within-model condition correlation matrix for single-model analyses.
    single_model_corr: dict[str, dict[str, dict[str, float | None]]] = {}
    for m in ordered_models:
        traces = rubric_traces_by_model.get(m, [])
        cond_scores: dict[str, dict[str, float]] = {}
        for mode in ("holistic", "checklist"):
            for temp in sorted({round(float(t.temperature), 4) for t in traces if t.mode == mode}):
                cond_scores[f"{mode}_T{temp:.1f}"] = _mean_scores_by_item(traces, mode, temp)
        keys = list(cond_scores.keys())
        mat: dict[str, dict[str, float | None]] = {}
        for k1 in keys:
            mat[k1] = {}
            for k2 in keys:
                common = sorted(set(cond_scores[k1]) & set(cond_scores[k2]))
                rho = safe_spearman(
                    [cond_scores[k1][i] for i in common],
                    [cond_scores[k2][i] for i in common],
                )
                if k1 == k2 and common:
                    mat[k1][k2] = 1.0
                else:
                    mat[k1][k2] = round(rho, 4) if rho is not None else None
        single_model_corr[m] = mat
    result["within_model_condition_spearman"] = single_model_corr
    return result
