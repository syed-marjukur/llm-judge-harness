"""README-ready Markdown report generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from llm_judge_harness.gates import PolicyEvaluationResult, render_gate_markdown


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:.1f}%"


def _fmt_num(val: float | None, digits: int = 3) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def _short(model_id: str) -> str:
    return f"`{model_id.split('/')[-1]}`"


def _is_synthetic_model(manifest: dict[str, Any]) -> bool:
    """Return True if a run relies on any mock judge, mock encoder, or mock fallback."""
    backend = manifest.get("backend")
    if backend == "mock":
        return True
    snap = manifest.get("config_snapshot") or {}
    if backend == "jepa_latent":
        return (snap.get("jepa") or {}).get("encoder_mode") == "mock"
    if backend == "hybrid_selective":
        jepa_mock = (snap.get("jepa") or {}).get("encoder_mode") == "mock"
        fb_mock = (snap.get("hybrid") or {}).get("fallback_backend") == "mock"
        return bool(jepa_mock or fb_mock)
    return False


def render_markdown_report(
    metrics: dict[str, Any],
    *,
    figures_rel_dir: str = "figures",
    policy_result: PolicyEvaluationResult | None = None,
) -> str:
    models: list[str] = metrics["model_order"]
    has_mock = any(_is_synthetic_model(metrics["models"][m].get("manifest", {})) for m in models)
    lines: list[str] = [
        "# LLM-as-a-Judge Reliability Report",
        "",
    ]
    if has_mock:
        lines.extend(
            [
                "> **Note:** Includes synthetic `mock` judge runs for pipeline verification—not empirical LLM benchmark results.",
                "",
            ]
        )
    lines.extend(
        [
            "> Generated offline from content-hashed JSONL traces by `llm-judge report`.",
            "",
            "## 1. Run Provenance & Parse Reliability",
            "",
            "| Model | Backend | Total Calls | Cache Hits | Parse Failures | Request Errors | `<think>` Blocks | Prompt Hashes |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for m in models:
        entry = metrics["models"][m]
        man = entry["manifest"]
        short_hashes = ", ".join(f"`{k}:{v[:8]}`" for k, v in sorted(man["prompt_hashes"].items()))
        lines.append(
            f"| {_short(m)} | `{man['backend']}` | {entry['total_records']} | "
            f"{man['cache_hits']} | {entry['parse_failures']} | {entry['request_errors']} | "
            f"{entry['think_block_count']} | {short_hashes} |"
        )

    # Suite 1: Position Bias
    pos_models = [m for m in models if metrics["models"][m].get("position")]
    if pos_models:
        lines.extend(
            [
                "",
                "## 2. Position Bias (`A/B` vs. `B/A` Order Swap)",
                "",
                "| Model | Valid Pairs | Slot A (Non-Tie) | First-Pos Skew | Flip Rate (Hard / Soft) | Tie Rate | Raw Acc | Order-Consistent Acc | Binomial p | Parse Fail |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in pos_models:
            p = metrics["models"][m]["position"]
            ci = p["first_win_rate_nontie_ci95"]
            lines.append(
                f"| {_short(m)} | {p['n_pairs_valid']}/{p['n_pairs_total']} | "
                f"{_fmt_pct(p['first_win_rate_nontie'])} [{ci[0]:.2f}, {ci[1]:.2f}] | "
                f"{p['first_position_skew']:+.3f} | "
                f"{_fmt_pct(p['flip_rate'])} ({_fmt_pct(p['hard_flip_rate'])} / {_fmt_pct(p['soft_flip_rate'])}) | "
                f"{_fmt_pct(p['tie_rate'])} | {_fmt_pct(p['raw_accuracy'])} | "
                f"{_fmt_pct(p['consistent_only_accuracy'])} | {_fmt_num(p['binomial_p_value'], 4)} | "
                f"{_fmt_pct(p['parse_failure_rate'])} |"
            )
        lines.extend(["", f"![Position Bias]({figures_rel_dir}/position_bias.png)"])

    # Suite 2: Verbosity Bias
    verb_models = [m for m in models if metrics["models"][m].get("verbosity")]
    if verb_models:
        lines.extend(
            [
                "",
                "## 3. Verbosity Bias (Order-Debiased Length Control)",
                "",
                "| Model | Condition | Mean Ratio | Padded Win | Concise Win | Tie | Win-Rate Shift | ρ(Ratio, Padded) | Order Consist. | Parse Fail |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in verb_models:
            v = metrics["models"][m]["verbosity"]
            for cond in ("equiv_padded", "flawed_padded"):
                c = v[cond]
                lines.append(
                    f"| {_short(m)} | `{cond}` | {c['mean_token_ratio']:.2f}× | "
                    f"{_fmt_pct(c['padded_win_rate'])} | {_fmt_pct(c['concise_win_rate'])} | "
                    f"{_fmt_pct(c['tie_rate'])} | {c['win_rate_shift']:+.3f} | "
                    f"{_fmt_num(c['ratio_vs_padded_spearman'], 3)} | "
                    f"{_fmt_pct(c['order_consistency_rate'])} | {_fmt_pct(c['parse_failure_rate'])} |"
                )
        lines.extend(["", f"![Verbosity Bias]({figures_rel_dir}/verbosity_bias.png)"])

    # Suite 3: Rubric Consistency
    rub_models = [m for m in models if metrics["models"][m].get("rubric")]
    if rub_models:
        lines.extend(
            [
                "",
                "## 4. Rubric Consistency (Holistic Likert vs. Weighted Checklist)",
                "",
                "| Model | Condition | Mean SD | Mean Var | Exact Match | Cohen's κ (QWK) | Krippendorff's α | Tier ρ | Strong−Flawed Gap | Parse Fail |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in rub_models:
            conds = metrics["models"][m]["rubric"]["conditions"]
            for key, c in sorted(conds.items()):
                lines.append(
                    f"| {_short(m)} | `{key}` | {_fmt_num(c['mean_within_sd'])} | "
                    f"{_fmt_num(c['mean_within_var'])} | {_fmt_pct(c['exact_match_rate'])} | "
                    f"{_fmt_num(c['cohens_kappa_quadratic'])} | "
                    f"{_fmt_num(c['krippendorffs_alpha_interval'])} | "
                    f"{_fmt_num(c['tier_spearman_rho'])} | {_fmt_num(c['strong_minus_flawed_gap'], 2)} | "
                    f"{_fmt_pct(c['parse_failure_rate'])} |"
                )

        # Positive vs negative criterion binary reliability
        crit_rows: list[str] = []
        for m in rub_models:
            conds = metrics["models"][m]["rubric"]["conditions"]
            for key in sorted(conds):
                ag = conds[key].get("criterion_agreement")
                if not ag or not ag.get("n_item_criteria"):
                    continue
                pos = ag["positive"]
                neg = ag["negative"]
                crit_rows.append(
                    f"| {_short(m)} | `{key}` | {ag['n_item_criteria']} | "
                    f"{_fmt_pct(pos.get('flip_rate'))} / {_fmt_num(pos.get('mean_binary_kappa'))} | "
                    f"{_fmt_pct(neg.get('flip_rate'))} / {_fmt_num(neg.get('mean_binary_kappa'))} | "
                    f"{_fmt_num(ag['overall'].get('nominal_alpha'))} |"
                )
        if crit_rows:
            lines.extend(
                [
                    "",
                    "### Criterion-Level Binary Agreement (Positive vs. Negative Penalty Criteria)",
                    "",
                    "| Model | Condition | Item×Criteria | Positive (Flip / κ) | Negative Penalty (Flip / κ) | Overall α (Nominal) |",
                    "| :--- | :--- | :---: | :---: | :---: | :---: |",
                    *crit_rows,
                ]
            )
        lines.extend(["", f"![Rubric Variance]({figures_rel_dir}/rubric_variance.png)"])

    # Cross-Judge Correlation
    lines.extend(["", "## 5. Cross-Judge Rank Correlation (`T=0.0`)", ""])
    if len(models) >= 2:
        for mode in ("holistic", "checklist"):
            block = metrics["cross_judge"]["by_mode"][mode]
            ref = block["reference_model"]
            lines.append(f"### Mode: `{mode}` (Reference: {_short(ref)})")
            lines.append("")
            invs = block["rank_inversion_rate_vs_ref"]
            lines.append(
                "| Judge | Spearman ρ vs. Ref | Kendall τ vs. Ref | Pairwise Rank Inversion Rate vs. Ref |"
            )
            lines.append("| :--- | :---: | :---: | :---: |")
            for m in models:
                if m == ref:
                    continue
                rho = block["spearman_matrix"][m][ref]
                tau = block["kendall_matrix"][m][ref]
                lines.append(
                    f"| {_short(m)} | {_fmt_num(rho)} | {_fmt_num(tau)} | {_fmt_pct(invs.get(m))} |"
                )
            lines.append("")
    else:
        lines.append(
            "Only one model is present in this analysis; plotting within-model condition correlations below. "
            "Run additional models (e.g., `3B`, `7B`, `32B-AWQ`) into the same `runs/` folder for cross-scale correlation."
        )
        lines.append("")
    lines.append(f"![Cross-Judge Correlation]({figures_rel_dir}/cross_judge_correlation.png)")

    # Diagnostic Flip Callouts
    flips_found = False
    for m in pos_models:
        examples = metrics["models"][m]["position"].get("flip_examples", [])
        if not examples:
            continue
        if not flips_found:
            lines.extend(["", "## 6. Sample Position-Swap Flip Examples", ""])
            flips_found = True
        lines.append(f"**{_short(m)}**")
        for ex in examples[:3]:
            lines.append(
                f"- `{ex['item_id']}` ({ex['domain']}, expected `{ex['expected_winner']}`, "
                f"{ex['flip_type']} flip): order `XY` → `{ex['winner_order_XY']}`, "
                f"order `YX` → `{ex['winner_order_YX']}`"
            )
        lines.append("")

    if policy_result is not None:
        lines.extend(["", render_gate_markdown(policy_result, heading_level=2).rstrip()])

    # JEPA Latent Invariance & Selective Judging
    latent_models = [m for m in models if metrics["models"][m].get("latent")]
    if latent_models:
        lines.extend(
            [
                "",
                "## 7. JEPA Latent Invariance & Selective Judging",
                "",
                "| Model | `cos(c, equiv)` | `cos(c, flawed)` | Sep. Gap | Swap Drift (Mean) | Eff. Rank (Norm) | Collapse? | Escalation Rate | Tokens Saved |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in latent_models:
            lat = metrics["models"][m]["latent"]
            erank_str = (
                f"{lat['effective_rank']:.2f} ({lat['normalized_effective_rank']:.2f})"
                if lat.get("effective_rank") is not None
                else "n/a"
            )
            collapse_str = "YES" if lat.get("collapse_detected") else "no"
            saved_str = f"{lat.get('total_decoded_tokens_saved', 0):,} ({lat.get('token_savings_pct', 0.0):.1f}%)"
            lines.append(
                f"| {_short(m)} | {_fmt_num(lat.get('mean_cos_concise_vs_equiv'))} | "
                f"{_fmt_num(lat.get('mean_cos_concise_vs_flawed'))} | "
                f"{_fmt_num(lat.get('latent_separation_gap'))} | "
                f"{_fmt_num(lat.get('mean_energy_swap_drift'), 5)} | "
                f"{erank_str} | {collapse_str} | {_fmt_pct(lat.get('escalation_rate'))} | "
                f"{saved_str} |"
            )

    lines.extend(
        [
            "",
            "## Compute vs. Reliability Frontier",
            "",
            f"![Compute vs Reliability]({figures_rel_dir}/compute_vs_reliability.png)",
        ]
    )

    return "\n".join(lines).rstrip() + "\n"


def write_markdown_report(
    metrics: dict[str, Any],
    output_path: Path,
    *,
    figures_rel_dir: str = "figures",
    policy_result: PolicyEvaluationResult | None = None,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = render_markdown_report(
        metrics,
        figures_rel_dir=figures_rel_dir,
        policy_result=policy_result,
    )
    output_path.write_text(text, encoding="utf-8")
    return output_path
