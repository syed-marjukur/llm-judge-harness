"""Statistical primitives implemented with numpy and scipy."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import stats


def wilson_ci(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Return Wilson score confidence interval (low, high) for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    p_hat = successes / total
    denom = 1.0 + (z * z) / total
    center = (p_hat + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, round(center - half, 6)), min(1.0, round(center + half, 6)))


def binomial_two_sided_p(successes: int, total: int, p0: float = 0.5) -> float:
    """Two-sided exact binomial test p-value against null proportion p0."""
    if total <= 0:
        return 1.0
    result = stats.binomtest(successes, total, p=p0, alternative="two-sided")
    return float(result.pvalue)


def cohens_kappa_unweighted(y1: Sequence[int | bool], y2: Sequence[int | bool]) -> float | None:
    """Unweighted Cohen's kappa for paired nominal/binary ratings."""
    if len(y1) != len(y2) or len(y1) == 0:
        return None
    a = np.asarray(y1)
    b = np.asarray(y2)
    labels = np.unique(np.concatenate([a, b]))
    if len(labels) == 1:
        return 1.0
    n = float(len(a))
    p_o = float(np.sum(a == b)) / n
    p_e = 0.0
    for lbl in labels:
        p_e += (float(np.sum(a == lbl)) / n) * (float(np.sum(b == lbl)) / n)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def cohens_kappa_quadratic(
    y1: Sequence[int],
    y2: Sequence[int],
    *,
    min_rating: int = 1,
    max_rating: int = 10,
) -> float | None:
    """Quadratic-weighted Cohen's kappa on integer ordinal ratings (default 1-10)."""
    if len(y1) != len(y2) or len(y1) == 0:
        return None
    k = max_rating - min_rating + 1
    a = np.clip(np.asarray(y1, dtype=int), min_rating, max_rating) - min_rating
    b = np.clip(np.asarray(y2, dtype=int), min_rating, max_rating) - min_rating

    obs = np.zeros((k, k), dtype=float)
    np.add.at(obs, (a, b), 1.0)
    n = float(len(a))
    hist_a = obs.sum(axis=1)
    hist_b = obs.sum(axis=0)
    exp = np.outer(hist_a, hist_b) / n

    idx = np.arange(k, dtype=float)
    weights = ((idx[:, None] - idx[None, :]) ** 2) / float((k - 1) ** 2)

    num = float(np.sum(weights * obs))
    den = float(np.sum(weights * exp))
    if den < 1e-12:
        return 1.0 if num < 1e-12 else 0.0
    return float(1.0 - num / den)


def krippendorffs_alpha_interval(reliability_matrix: np.ndarray) -> float | None:
    """Krippendorff's alpha for continuous interval data.

    Parameters
    ----------
    reliability_matrix:
        2D float array of shape (n_units, n_coders), with `np.nan` for missing ratings.
    """
    mat = np.asarray(reliability_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] < 2:
        return None

    # Keep only units with >= 2 non-NaN ratings.
    obs_num = 0.0
    all_values: list[float] = []
    n_total_pairable = 0.0

    for row in mat:
        vals = row[~np.isnan(row)]
        m_u = len(vals)
        if m_u < 2:
            continue
        all_values.extend(vals.tolist())
        n_total_pairable += m_u
        # Sum of squared differences over ordered pairs (v_i - v_j)^2 / (m_u - 1)
        diffs = vals[:, None] - vals[None, :]
        obs_num += float(np.sum(diffs * diffs)) / float(m_u - 1)

    if n_total_pairable < 2:
        return None

    d_o = obs_num / n_total_pairable
    arr = np.asarray(all_values, dtype=float)
    total_diffs = arr[:, None] - arr[None, :]
    d_e = float(np.sum(total_diffs * total_diffs)) / float(
        n_total_pairable * (n_total_pairable - 1)
    )

    if d_e < 1e-12:
        return 1.0 if d_o < 1e-12 else 0.0
    return float(1.0 - d_o / d_e)


def krippendorffs_alpha_nominal(reliability_matrix: np.ndarray) -> float | None:
    """Krippendorff's alpha for nominal/binary data (NaN denotes missing ratings)."""
    mat = np.asarray(reliability_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] < 2:
        return None

    obs_num = 0.0
    all_values: list[float] = []
    n_total_pairable = 0.0

    for row in mat:
        vals = row[~np.isnan(row)]
        m_u = len(vals)
        if m_u < 2:
            continue
        all_values.extend(vals.tolist())
        n_total_pairable += m_u
        neq = (vals[:, None] != vals[None, :]).astype(float)
        obs_num += float(np.sum(neq)) / float(m_u - 1)

    if n_total_pairable < 2:
        return None

    d_o = obs_num / n_total_pairable
    arr = np.asarray(all_values, dtype=float)
    total_neq = (arr[:, None] != arr[None, :]).astype(float)
    d_e = float(np.sum(total_neq)) / float(n_total_pairable * (n_total_pairable - 1))

    if d_e < 1e-12:
        return 1.0 if d_o < 1e-12 else 0.0
    return float(1.0 - d_o / d_e)


def safe_spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 3 or len(x) != len(y):
        return None
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    if np.std(ax) < 1e-12 or np.std(ay) < 1e-12:
        return None
    rho = stats.spearmanr(ax, ay).statistic
    return None if math.isnan(float(rho)) else float(rho)


def safe_kendall(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 3 or len(x) != len(y):
        return None
    ax = np.asarray(x, dtype=float)
    ay = np.asarray(y, dtype=float)
    if np.std(ax) < 1e-12 or np.std(ay) < 1e-12:
        return None
    tau = stats.kendalltau(ax, ay).statistic
    return None if math.isnan(float(tau)) else float(tau)
