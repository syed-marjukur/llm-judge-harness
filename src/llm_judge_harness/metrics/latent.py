"""Latent invariance, order drift, collapse check, and selective-judging compute metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np

from llm_judge_harness.schemas import TraceRecord


def compute_effective_rank(embeddings: np.ndarray) -> dict[str, Any]:
    """Compute Roy-Vetterli effective rank from centered SVD singular values.

    Effective rank: ``exp(-sum(p_i * log(p_i)))`` where ``p_i = sigma_i / sum(sigma)``.
    Flags collapse when normalized effective rank ``< 0.25`` or ``min_dim_std < 1e-3``.
    """
    mat = np.asarray(embeddings, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 1:
        return {
            "n_embeddings": int(mat.shape[0]) if mat.ndim == 2 else 0,
            "embedding_dim": int(mat.shape[1]) if mat.ndim == 2 else 0,
            "effective_rank": None,
            "normalized_effective_rank": None,
            "min_dim_std": None,
            "collapse_detected": False,
        }

    centered = mat - np.mean(mat, axis=0, keepdims=True)
    dim_stds = np.std(centered, axis=0)
    min_dim_std = float(np.min(dim_stds))
    singular_values = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    sv_sum = float(np.sum(singular_values))
    max_rank = min(mat.shape[0] - 1, mat.shape[1])

    if sv_sum < 1e-12 or max_rank < 1:
        return {
            "n_embeddings": int(mat.shape[0]),
            "embedding_dim": int(mat.shape[1]),
            "effective_rank": 0.0,
            "normalized_effective_rank": 0.0,
            "min_dim_std": round(min_dim_std, 6),
            "collapse_detected": True,
        }

    probs = singular_values / sv_sum
    probs = probs[probs > 1e-12]
    entropy = float(-np.sum(probs * np.log(probs)))
    erank = float(np.exp(entropy))
    norm_erank = erank / float(max_rank)
    collapsed = bool(norm_erank < 0.25 or min_dim_std < 1e-3)
    return {
        "n_embeddings": int(mat.shape[0]),
        "embedding_dim": int(mat.shape[1]),
        "effective_rank": round(erank, 4),
        "normalized_effective_rank": round(norm_erank, 4),
        "min_dim_std": round(min_dim_std, 6),
        "collapse_detected": collapsed,
    }


def compute_cost_summary(traces: list[TraceRecord]) -> dict[str, Any]:
    """Always-on latency, token cost, and inference-paradigm summary for frontier plots."""
    if not traces:
        return {
            "mean_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "total_prompt_tokens": 0,
            "total_decoded_tokens": 0,
            "total_decoded_tokens_saved": 0,
            "token_savings_pct": 0.0,
            "dominant_inference_mode": "generative_llm",
            "escalation_rate": None,
            "fastpath_rate": None,
        }

    latencies = np.asarray([float(t.latency_ms) for t in traces], dtype=np.float64)
    total_prompt = sum(int(t.prompt_tokens or 0) for t in traces)
    total_decoded = sum(int(t.completion_tokens or 0) for t in traces)
    total_saved = sum(int(t.decoded_tokens_saved or 0) for t in traces)
    denom = total_decoded + total_saved
    savings_pct = (100.0 * total_saved / denom) if denom > 0 else 0.0

    # Determine dominant paradigm cleanly for compute-frontier color coding.
    backends = {t.backend for t in traces}
    if "hybrid_selective" in backends:
        dominant = "hybrid_selective"
    elif "jepa_latent" in backends:
        dominant = "jepa_latent"
    else:
        modes = Counter(t.inference_mode or "generative_llm" for t in traces)
        dominant = modes.most_common(1)[0][0]

    selective = [t for t in traces if t.escalated_to_llm is not None]
    if selective:
        n_esc = sum(1 for t in selective if t.escalated_to_llm)
        esc_rate: float | None = round(n_esc / len(selective), 4)
        fast_rate: float | None = round((len(selective) - n_esc) / len(selective), 4)
    else:
        esc_rate = None
        fast_rate = None

    return {
        "mean_latency_ms": round(float(np.mean(latencies)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
        "total_prompt_tokens": total_prompt,
        "total_decoded_tokens": total_decoded,
        "total_decoded_tokens_saved": total_saved,
        "token_savings_pct": round(savings_pct, 2),
        "dominant_inference_mode": dominant,
        "escalation_rate": esc_rate,
        "fastpath_rate": fast_rate,
    }


def compute_latent_metrics(traces: list[TraceRecord]) -> dict[str, Any] | None:
    """Compute JEPA latent invariance, order drift, collapse, and escalation metrics."""
    has_latent = any(
        t.energy_a is not None
        or t.embedding_cosine_sim is not None
        or t.latent_repr is not None
        or t.escalated_to_llm is not None
        for t in traces
    )
    if not has_latent:
        return None

    # 1. Verbosity latent separation (concise vs equiv_padded vs flawed_padded)
    equiv_cos: list[float] = []
    flawed_cos: list[float] = []
    equiv_energy_delta: list[float] = []
    flawed_energy_delta: list[float] = []

    for t in traces:
        if t.suite != "verbosity":
            continue
        cond = t.metadata.get("condition")
        concise_slot = t.metadata.get("concise_slot", "A")
        if t.embedding_cosine_sim is not None:
            if cond == "equiv_padded":
                equiv_cos.append(float(t.embedding_cosine_sim))
            elif cond == "flawed_padded":
                flawed_cos.append(float(t.embedding_cosine_sim))
        if t.energy_a is not None and t.energy_b is not None:
            e_concise = float(t.energy_a if concise_slot == "A" else t.energy_b)
            e_padded = float(t.energy_b if concise_slot == "A" else t.energy_a)
            delta = e_padded - e_concise
            if cond == "equiv_padded":
                equiv_energy_delta.append(delta)
            elif cond == "flawed_padded":
                flawed_energy_delta.append(delta)

    mean_equiv_cos = float(np.mean(equiv_cos)) if equiv_cos else None
    mean_flawed_cos = float(np.mean(flawed_cos)) if flawed_cos else None
    sep_gap = (
        round(mean_equiv_cos - mean_flawed_cos, 4)
        if mean_equiv_cos is not None and mean_flawed_cos is not None
        else None
    )

    # 2. Position-swap order representation drift: |E_A(XY) - E_B(YX)| & |E_B(XY) - E_A(YX)|
    by_item: dict[str, dict[str, TraceRecord]] = defaultdict(dict)
    for t in traces:
        if t.suite == "position":
            order = t.metadata.get("order", t.variant_id)
            by_item[t.item_id][order] = t

    drifts: list[float] = []
    for pair in by_item.values():
        t_xy = pair.get("XY")
        t_yx = pair.get("YX")
        if not t_xy or not t_yx:
            continue
        if (
            t_xy.energy_a is None
            or t_xy.energy_b is None
            or t_yx.energy_a is None
            or t_yx.energy_b is None
        ):
            continue
        drifts.append(abs(float(t_xy.energy_a) - float(t_yx.energy_b)))
        drifts.append(abs(float(t_xy.energy_b) - float(t_yx.energy_a)))

    # 3. Effective rank & dimensional collapse check
    repr_rows = [t.latent_repr for t in traces if t.latent_repr]
    if repr_rows:
        target_dim = min(len(r) for r in repr_rows)
        arr = np.asarray([r[:target_dim] for r in repr_rows], dtype=np.float64)
        rank_info = compute_effective_rank(arr)
    else:
        rank_info = compute_effective_rank(np.empty((0, 0), dtype=np.float64))

    # 4. Selective escalation & decoded token savings
    cost = compute_cost_summary(traces)
    selective = [t for t in traces if t.escalated_to_llm is not None]
    n_esc = sum(1 for t in selective if t.escalated_to_llm)
    n_fast = len(selective) - n_esc

    return {
        "mean_cos_concise_vs_equiv": round(mean_equiv_cos, 4)
        if mean_equiv_cos is not None
        else None,
        "mean_cos_concise_vs_flawed": round(mean_flawed_cos, 4)
        if mean_flawed_cos is not None
        else None,
        "latent_separation_gap": sep_gap,
        "mean_energy_equiv_minus_concise": round(float(np.mean(equiv_energy_delta)), 4)
        if equiv_energy_delta
        else None,
        "mean_energy_flawed_minus_concise": round(float(np.mean(flawed_energy_delta)), 4)
        if flawed_energy_delta
        else None,
        "mean_energy_swap_drift": round(float(np.mean(drifts)), 6) if drifts else None,
        "max_energy_swap_drift": round(float(np.max(drifts)), 6) if drifts else None,
        "n_swap_pairs": len(drifts) // 2,
        **rank_info,
        "n_selective_records": len(selective),
        "n_escalated": n_esc,
        "n_fastpath": n_fast,
        "escalation_rate": cost["escalation_rate"],
        "fastpath_rate": cost["fastpath_rate"],
        "total_decoded_tokens": cost["total_decoded_tokens"],
        "total_decoded_tokens_saved": cost["total_decoded_tokens_saved"],
        "token_savings_pct": cost["token_savings_pct"],
        "mean_latency_ms": cost["mean_latency_ms"],
        "p95_latency_ms": cost["p95_latency_ms"],
    }
