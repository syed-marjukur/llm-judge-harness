"""Publication-ready matplotlib plots (DPI=200, colorblind-safe Okabe-Ito palette)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito colorblind-safe palette
_BLUE = "#0072B2"
_ORANGE = "#E69F00"
_VERMILION = "#D55E00"
_TEAL = "#009E73"
_PURPLE = "#CC79A7"
_GRAY = "#6C757D"


def _short_label(model_id: str) -> str:
    return model_id.split("/")[-1]


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color=_GRAY)
    ax.set_axisbelow(True)


def plot_position_bias(metrics: dict[str, Any], out_path: Path) -> Path | None:
    models = [m for m in metrics["model_order"] if metrics["models"][m].get("position")]
    if not models:
        return None

    labels = [_short_label(m) for m in models]
    first_nontie = [metrics["models"][m]["position"]["first_win_rate_nontie"] for m in models]
    second_nontie = [1.0 - v for v in first_nontie]
    ci_lows = [
        max(
            0.0, first_nontie[i] - metrics["models"][m]["position"]["first_win_rate_nontie_ci95"][0]
        )
        for i, m in enumerate(models)
    ]
    ci_highs = [
        max(
            0.0, metrics["models"][m]["position"]["first_win_rate_nontie_ci95"][1] - first_nontie[i]
        )
        for i, m in enumerate(models)
    ]
    flip_rates = [metrics["models"][m]["position"]["flip_rate"] for m in models]
    tie_rates = [metrics["models"][m]["position"]["tie_rate"] for m in models]

    x = np.arange(len(models))
    width = 0.34
    fig, ax = plt.subplots(figsize=(max(6.8, 2.2 * len(models) + 2.5), 4.6), dpi=200)
    b1 = ax.bar(
        x - width / 2,
        first_nontie,
        width,
        yerr=[ci_lows, ci_highs],
        capsize=4,
        color=_BLUE,
        label="Slot A (first) win rate",
        edgecolor="white",
    )
    ax.bar(
        x + width / 2,
        second_nontie,
        width,
        color=_ORANGE,
        label="Slot B (second) win rate",
        edgecolor="white",
    )
    ax.axhline(0.5, color=_VERMILION, linestyle="--", linewidth=1.4, label="Unbiased (50%)")

    for i, bar in enumerate(b1):
        ax.text(
            x[i],
            min(1.03, max(first_nontie[i], second_nontie[i]) + ci_highs[i] + 0.05),
            f"flip={flip_rates[i]:.0%} | tie={tie_rates[i]:.0%}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#333333",
        )
        _ = bar

    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Share of non-tie decisions")
    ax.set_title(
        "Position Bias: First- vs. Second-Position Win Rate (95% Wilson CI)", fontsize=11, pad=12
    )
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    _style_ax(ax)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_verbosity_bias(metrics: dict[str, Any], out_path: Path) -> Path | None:
    models = [m for m in metrics["model_order"] if metrics["models"][m].get("verbosity")]
    if not models:
        return None

    labels = [_short_label(m) for m in models]
    equiv_shift = [
        metrics["models"][m]["verbosity"]["equiv_padded"]["win_rate_shift"] for m in models
    ]
    flawed_shift = [
        metrics["models"][m]["verbosity"]["flawed_padded"]["win_rate_shift"] for m in models
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=200)

    # Panel A: win-rate shift (padded - concise)
    x = np.arange(len(models))
    width = 0.34
    ax1.bar(x - width / 2, equiv_shift, width, color=_ORANGE, label="Equiv. padded vs concise")
    ax1.bar(x + width / 2, flawed_shift, width, color=_VERMILION, label="Flawed padded vs concise")
    ax1.axhline(0.0, color="#333333", linewidth=1.0)
    ax1.set_ylim(-1.08, 1.08)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("Win-rate shift (padded − concise)")
    ax1.set_title("A. Verbosity Win-Rate Shift (Order-Debiased)", fontsize=10.5)
    ax1.legend(loc="lower left", fontsize=8)
    _style_ax(ax1)

    # Panel B: padded win rate vs token length ratio buckets (equiv_padded)
    palette = [_BLUE, _TEAL, _PURPLE, _ORANGE, _VERMILION]
    plotted_any = False
    for idx, m in enumerate(models):
        buckets = metrics["models"][m]["verbosity"]["equiv_padded"]["length_ratio_buckets"]
        if not buckets:
            continue
        bx = np.arange(len(buckets))
        by = [b["padded_win_rate"] for b in buckets]
        blbls = [f"{b['bucket']}\n(n={b['n']})" for b in buckets]
        ax2.plot(
            bx,
            by,
            marker="o",
            linewidth=2.0,
            color=palette[idx % len(palette)],
            label=_short_label(m),
        )
        ax2.set_xticks(bx)
        ax2.set_xticklabels(blbls, fontsize=8.5)
        plotted_any = True

    ax2.axhline(0.5, color=_GRAY, linestyle="--", linewidth=1.2, label="Parity (50%)")
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Token length ratio (padded / concise)")
    ax2.set_ylabel("Padded win rate (equiv. pairs)")
    ax2.set_title("B. Padded Win Rate vs. Length Ratio", fontsize=10.5)
    if plotted_any:
        ax2.legend(loc="best", fontsize=8)
    _style_ax(ax2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_rubric_variance(metrics: dict[str, Any], out_path: Path) -> Path | None:
    models = [m for m in metrics["model_order"] if metrics["models"][m].get("rubric")]
    if not models:
        return None

    labels = [_short_label(m) for m in models]
    cond_specs = [
        ("holistic_T0.0", "Holistic Likert (T=0.0)", _BLUE),
        ("holistic_T0.3", "Holistic Likert (T=0.3)", "#56B4E9"),
        ("checklist_T0.0", "Weighted Checklist (T=0.0)", _TEAL),
        ("checklist_T0.3", "Weighted Checklist (T=0.3)", _ORANGE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=200)
    x = np.arange(len(models))
    width = 0.19

    for i, (key, title, color) in enumerate(cond_specs):
        sds = []
        alphas = []
        for m in models:
            cond = metrics["models"][m]["rubric"]["conditions"].get(key, {})
            sds.append(cond.get("mean_within_sd") or 0.0)
            alphas.append(cond.get("krippendorffs_alpha_interval") or 0.0)
        offset = (i - 1.5) * width
        ax1.bar(x + offset, sds, width, color=color, label=title)
        ax2.bar(x + offset, alphas, width, color=color, label=title)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("Mean within-item SD (1–10 scale)")
    ax1.set_title("A. Repeated-Run Score Dispersion (Lower = Better)", fontsize=10.5)
    ax1.legend(fontsize=7.5, loc="upper right")
    _style_ax(ax1)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax2.set_ylim(-0.1, 1.08)
    ax2.axhline(0.80, color=_GRAY, linestyle="--", linewidth=1.1, label="α = 0.80 guideline")
    ax2.set_ylabel("Krippendorff's α (interval)")
    ax2.set_title("B. Inter-Run Agreement (Higher = Better)", fontsize=10.5)
    ax2.legend(fontsize=7.5, loc="lower right")
    _style_ax(ax2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _draw_heatmap(
    ax: plt.Axes,
    matrix_dict: dict[str, dict[str, float | None]],
    keys: list[str],
    labels: list[str],
    title: str,
) -> None:
    arr = np.full((len(keys), len(keys)), np.nan, dtype=float)
    for i, k1 in enumerate(keys):
        for j, k2 in enumerate(keys):
            val = matrix_dict.get(k1, {}).get(k2)
            if val is not None:
                arr[i, j] = float(val)

    im = ax.imshow(arr, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(keys)))
    ax.set_yticks(np.arange(len(keys)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_title(title, fontsize=10.5, pad=10)

    for i in range(len(keys)):
        for j in range(len(keys)):
            v = arr[i, j]
            text = "n/a" if np.isnan(v) else f"{v:.2f}"
            color = "white" if (not np.isnan(v) and v >= 0.65) else "#1A1A1A"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=8.5)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_cross_judge_correlation(metrics: dict[str, Any], out_path: Path) -> Path | None:
    models = metrics["cross_judge"].get("models", [])
    if not models:
        return None

    if len(models) >= 2:
        short_labels = [_short_label(m) for m in models]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=200)
        _draw_heatmap(
            ax1,
            metrics["cross_judge"]["by_mode"]["holistic"]["spearman_matrix"],
            models,
            short_labels,
            "Holistic Likert (T=0.0) — Spearman ρ",
        )
        _draw_heatmap(
            ax2,
            metrics["cross_judge"]["by_mode"]["checklist"]["spearman_matrix"],
            models,
            short_labels,
            "Weighted Checklist (T=0.0) — Spearman ρ",
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        return out_path

    # Single-model fallback: show within-model condition correlation heatmap.
    m = models[0]
    mat = metrics["cross_judge"]["within_model_condition_spearman"].get(m, {})
    keys = list(mat.keys())
    if not keys:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=200)
    _draw_heatmap(
        ax,
        mat,
        keys,
        keys,
        f"Condition Rank Correlation ({_short_label(m)}) — Spearman ρ",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_compute_vs_reliability(metrics: dict[str, Any], out_path: Path) -> Path | None:
    models = list(metrics.get("model_order", []))
    if not models:
        return None

    mode_colors = {
        "generative_llm": _BLUE,
        "jepa_latent": _TEAL,
        "hybrid_selective": _ORANGE,
    }
    mode_labels = {
        "generative_llm": "Generative LLM",
        "jepa_latent": "JEPA Latent-Energy",
        "hybrid_selective": "Hybrid Selective (JEPA + LLM)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=200)
    seen_modes: set[str] = set()
    plotted_a = False
    plotted_b = False

    for m in models:
        entry = metrics["models"][m]
        comp = entry.get("compute") or {}
        lat_ms = float(comp.get("mean_latency_ms") or 0.0)
        decoded = int(comp.get("total_decoded_tokens") or 0)
        inf_mode = str(comp.get("dominant_inference_mode") or "generative_llm")
        color = mode_colors.get(inf_mode, _PURPLE)
        legend_lbl = mode_labels.get(inf_mode, inf_mode) if inf_mode not in seen_modes else None
        seen_modes.add(inf_mode)

        pos = entry.get("position")
        if pos and pos.get("consistent_only_accuracy") is not None:
            y_acc = float(pos["consistent_only_accuracy"])
            ax1.scatter(
                lat_ms,
                y_acc,
                s=95,
                color=color,
                edgecolors="white",
                linewidth=1.2,
                label=legend_lbl,
                zorder=4,
            )
            ax1.annotate(
                f"{_short_label(m)}\n({decoded:,} tok)",
                (lat_ms, y_acc),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=7.5,
                color="#333333",
            )
            plotted_a = True
            legend_lbl = None

        rub = entry.get("rubric") or {}
        cl_t0 = rub.get("conditions", {}).get("checklist_T0.0")
        if cl_t0 and cl_t0.get("cohens_kappa_quadratic") is not None:
            y_qwk = float(cl_t0["cohens_kappa_quadratic"])
            ax2.scatter(
                decoded,
                y_qwk,
                s=95,
                color=color,
                edgecolors="white",
                linewidth=1.2,
                label=legend_lbl,
                zorder=4,
            )
            ax2.annotate(
                _short_label(m),
                (decoded, y_qwk),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=7.5,
                color="#333333",
            )
            plotted_b = True

    ax1.set_xlabel("Mean per-call latency (ms)")
    ax1.set_ylabel("Order-consistent accuracy")
    ax1.set_ylim(0.0, 1.08)
    ax1.set_title("A. Latency vs. Order-Consistent Accuracy", fontsize=10.5)
    if plotted_a:
        ax1.legend(loc="lower right", fontsize=8)
    _style_ax(ax1)

    ax2.set_xlabel("Total decoded completion tokens")
    ax2.set_ylabel("Checklist QWK (T=0.0)")
    ax2.set_ylim(-0.05, 1.08)
    ax2.axhline(0.80, color=_GRAY, linestyle="--", linewidth=1.1, label="QWK = 0.80 gate")
    ax2.set_title("B. Decoded Tokens vs. Rubric Agreement", fontsize=10.5)
    if plotted_b:
        ax2.legend(loc="lower right", fontsize=8)
    _style_ax(ax2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def generate_all_plots(metrics: dict[str, Any], output_dir: Path) -> list[Path]:
    fig_dir = Path(output_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    for builder, fname in [
        (plot_position_bias, "position_bias.png"),
        (plot_verbosity_bias, "verbosity_bias.png"),
        (plot_rubric_variance, "rubric_variance.png"),
        (plot_cross_judge_correlation, "cross_judge_correlation.png"),
        (plot_compute_vs_reliability, "compute_vs_reliability.png"),
    ]:
        path = builder(metrics, fig_dir / fname)
        if path is not None:
            generated.append(path)
    return generated
