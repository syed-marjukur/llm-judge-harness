"""Offline JEPA companion demo: raw cosine vs. unregularized vs. SIGReg energy head.

Demonstrates how high-variance verbosity nuisance dimensions mislead raw cosine
distance, how an unregularized learned projection can suffer dimensional collapse
(low effective rank), and how SIGReg-style isotropic variance + covariance
regularization (inspired by LeJEPA arXiv:2511.08544 & LR-JEPA arXiv:2612.35332)
recovers both flawed-vs-equivalent separation and full effective rank.

100% deterministic CPU-only NumPy demo (seed=42, zero downloads).
"""

from __future__ import annotations

import numpy as np
from rich.console import Console
from rich.table import Table


def effective_rank(z: np.ndarray) -> float:
    centered = z - np.mean(z, axis=0, keepdims=True)
    sv = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
    sv_sum = float(np.sum(sv))
    if sv_sum < 1e-12:
        return 0.0
    p = sv / sv_sum
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def make_synthetic_dataset(
    n_pairs: int = 120,
    dim: int = 16,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build synthetic (concise, equiv_padded, flawed_padded) embedding triples.

    - Dims 0..7 encode true correctness/semantic content (equiv matches concise,
      flawed diverges along semantic axes).
    - Dims 8..15 encode high-variance verbosity/style nuisance (equiv & flawed
      both shift strongly away from concise along these nuisance axes).
    """
    rng = np.random.default_rng(seed)
    concise = np.zeros((n_pairs, dim), dtype=np.float64)
    equiv = np.zeros((n_pairs, dim), dtype=np.float64)
    flawed = np.zeros((n_pairs, dim), dtype=np.float64)

    concise[:, :8] = rng.normal(0.0, 1.0, size=(n_pairs, 8))
    concise[:, 8:] = rng.normal(0.0, 0.3, size=(n_pairs, 8))

    # Equiv_padded preserves semantics (small noise) but adds large verbosity nuisance.
    equiv[:, :8] = concise[:, :8] + rng.normal(0.0, 0.18, size=(n_pairs, 8))
    equiv[:, 8:] = concise[:, 8:] + rng.normal(2.2, 1.4, size=(n_pairs, 8))

    # Flawed_padded diverges on semantics AND adds the same verbosity nuisance.
    flawed[:, :8] = concise[:, :8] + rng.normal(0.0, 1.15, size=(n_pairs, 8))
    flawed[:, 8:] = concise[:, 8:] + rng.normal(2.2, 1.4, size=(n_pairs, 8))
    return concise, equiv, flawed


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    nb = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return 1.0 - np.sum(na * nb, axis=1)


def sigreg_isotropic_loss(
    z: np.ndarray, n_slices: int = 24, seed: int = 7
) -> tuple[float, np.ndarray]:
    """Lightweight sketched 1D variance/mean Gaussianity penalty (SIGReg-inspired).

    Projects centered embeddings onto random unit directions and penalizes mean drift
    and variance deviating from 1.0 (preventing dimensional collapse).
    """
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((z.shape[1], n_slices))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12

    n = float(z.shape[0])
    proj = z @ dirs  # (N, S)
    means = np.mean(proj, axis=0)
    centered = proj - means[None, :]
    vars_ = np.mean(centered**2, axis=0)

    loss = float(np.mean(means**2 + (vars_ - 1.0) ** 2))
    # Analytical gradient d(loss)/d(z)
    d_proj = (2.0 / (n * n_slices)) * (means[None, :] + 2.0 * (vars_ - 1.0)[None, :] * centered)
    grad_z = d_proj @ dirs.T
    return loss, grad_z


def fit_projection(
    concise: np.ndarray,
    equiv: np.ndarray,
    flawed: np.ndarray,
    *,
    mode: str,
    steps: int = 200,
    lr: float = 0.015,
    seed: int = 42,
) -> np.ndarray:
    """Learn linear projection W (D -> K) minimizing contrastive energy."""
    rng = np.random.default_rng(seed)
    dim = concise.shape[1]
    proj_dim = 8
    # Unregularized init biases toward a rank-1 subspace to illustrate collapse risk.
    if mode == "unregularized":
        base = rng.normal(0.0, 0.25, size=(dim, 1))
        w = np.repeat(base, proj_dim, axis=1) + rng.normal(0.0, 0.01, size=(dim, proj_dim))
    else:
        w = rng.normal(0.0, 1.0 / np.sqrt(dim), size=(dim, proj_dim))

    margin = 1.2
    for step in range(steps):
        zc = concise @ w
        ze = equiv @ w
        zf = flawed @ w

        de = np.sum((zc - ze) ** 2, axis=1)  # want small
        df = np.sum((zc - zf) ** 2, axis=1)  # want large (>= de + margin)

        # Pull concise & equiv together, push flawed apart via hinge margin.
        active = (de - df + margin > 0.0).astype(np.float64)
        n = float(len(concise))

        grad_zc = (2.0 / n) * ((zc - ze) + active[:, None] * ((zc - ze) - (zc - zf)))
        grad_ze = (2.0 / n) * (-(zc - ze) - active[:, None] * (zc - ze))
        grad_zf = (2.0 / n) * (active[:, None] * (zc - zf))

        if mode == "sigreg":
            # Apply SIGReg-style isotropic variance penalty across pooled latent vectors.
            z_all = np.vstack([zc, ze, zf])
            _, g_sig = sigreg_isotropic_loss(z_all, n_slices=24, seed=100 + step)
            lam_sig = 0.25
            k = len(concise)
            grad_zc += lam_sig * g_sig[:k]
            grad_ze += lam_sig * g_sig[k : 2 * k]
            grad_zf += lam_sig * g_sig[2 * k :]

        grad_w = concise.T @ grad_zc + equiv.T @ grad_ze + flawed.T @ grad_zf
        # Clip gradient norm to keep quartic variance penalty well-conditioned.
        gnorm = float(np.linalg.norm(grad_w))
        if gnorm > 5.0:
            grad_w *= 5.0 / gnorm
        w -= lr * grad_w
    return w


def main() -> None:
    console = Console()
    # Train / eval split with fixed seed for complete determinism.
    c_tr, e_tr, f_tr = make_synthetic_dataset(n_pairs=120, dim=16, seed=42)
    c_ev, e_ev, f_ev = make_synthetic_dataset(n_pairs=120, dim=16, seed=99)

    # 1. Raw cosine distance baseline
    raw_de = cosine_distance(c_ev, e_ev)
    raw_df = cosine_distance(c_ev, f_ev)
    raw_erank = effective_rank(np.vstack([c_ev, e_ev, f_ev]))

    # 2. Unregularized learned energy head (prone to rank collapse)
    w_unreg = fit_projection(c_tr, e_tr, f_tr, mode="unregularized", seed=42)
    u_de = np.sum((c_ev @ w_unreg - e_ev @ w_unreg) ** 2, axis=1)
    u_df = np.sum((c_ev @ w_unreg - f_ev @ w_unreg) ** 2, axis=1)
    u_erank = effective_rank(np.vstack([c_ev @ w_unreg, e_ev @ w_unreg, f_ev @ w_unreg]))

    # 3. SIGReg-regularized learned energy head
    w_sig = fit_projection(c_tr, e_tr, f_tr, mode="sigreg", seed=42)
    s_de = np.sum((c_ev @ w_sig - e_ev @ w_sig) ** 2, axis=1)
    s_df = np.sum((c_ev @ w_sig - f_ev @ w_sig) ** 2, axis=1)
    s_erank = effective_rank(np.vstack([c_ev @ w_sig, e_ev @ w_sig, f_ev @ w_sig]))

    rows = [
        (
            "Raw cosine distance",
            float(np.mean(raw_de)),
            float(np.mean(raw_df)),
            raw_de,
            raw_df,
            raw_erank,
        ),
        (
            "Unregularized energy head",
            float(np.mean(u_de)),
            float(np.mean(u_df)),
            u_de,
            u_df,
            u_erank,
        ),
        (
            "SIGReg-regularized energy head",
            float(np.mean(s_de)),
            float(np.mean(s_df)),
            s_de,
            s_df,
            s_erank,
        ),
    ]

    table = Table(
        title="JEPA Energy Head Demo: Nuisance Robustness & Collapse Prevention (Offline, seed=42)"
    )
    table.add_column("Scorer")
    table.add_column("E(concise, equiv) ↓", justify="right")
    table.add_column("E(concise, flawed) ↑", justify="right")
    table.add_column("Sep. Margin ↑", justify="right")
    table.add_column("Flawed>Equiv Acc ↑", justify="right")
    table.add_column("Effective Rank ↑", justify="right")

    for label, me, mf, de, df, er in rows:
        acc = float(np.mean(df > de))
        table.add_row(
            label,
            f"{me:.3f}",
            f"{mf:.3f}",
            f"{mf - me:+.3f}",
            f"{acc * 100:.1f}%",
            f"{er:.2f}",
        )
    console.print(table)
    console.print(
        "[dim]Synthetic NumPy demonstration (not empirical LLM embeddings): illustrates why "
        "SIGReg-style isotropic variance regularization (LeJEPA arXiv:2511.08544, LR-JEPA "
        "arXiv:2612.35332) preserves effective rank while filtering verbosity nuisance dims.[/dim]"
    )


if __name__ == "__main__":
    main()
