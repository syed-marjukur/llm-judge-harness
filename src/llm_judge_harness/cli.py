"""Typer CLI entrypoints: validate-data, run, analyze, report."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from llm_judge_harness.config import load_config
from llm_judge_harness.gates import evaluate_policy, load_policy, render_gate_markdown
from llm_judge_harness.integrity import verify_run_manifest
from llm_judge_harness.metrics import analyze_runs, save_metrics
from llm_judge_harness.plotting import generate_all_plots
from llm_judge_harness.reporting import write_markdown_report
from llm_judge_harness.runner import run_evaluation
from llm_judge_harness.schemas import SuiteName
from llm_judge_harness.suites.position import load_position_items
from llm_judge_harness.suites.rubric import load_rubric_items
from llm_judge_harness.suites.verbosity import load_verbosity_items
from llm_judge_harness.tokens import count_tokens

app = typer.Typer(
    name="llm-judge",
    help="Reproducible stress-test harness for LLM-as-a-Judge reliability.",
    no_args_is_help=True,
)
console = Console()


def _parse_suites(raw: str | None) -> list[SuiteName] | None:
    if raw is None or raw.strip().lower() == "all":
        return None
    valid: set[str] = {"position", "verbosity", "rubric"}
    parsed: list[SuiteName] = []
    for part in raw.split(","):
        name = part.strip().lower()
        if not name:
            continue
        if name not in valid:
            raise typer.BadParameter(
                f"Unknown suite '{name}'. Choose from: position, verbosity, rubric, all."
            )
        parsed.append(name)  # type: ignore[arg-type]
    return parsed or None


@app.command("validate-data")
def validate_data(
    data_dir: Path = typer.Option(
        Path("data"), "--data-dir", help="Directory containing JSONL datasets."
    ),
) -> None:
    """Validate all seed JSONL datasets and print summary balance stats."""
    pos = load_position_items(data_dir)
    verb = load_verbosity_items(data_dir)
    rub = load_rubric_items(data_dir)

    table = Table(title=f"Dataset Validation ({data_dir})")
    table.add_column("Suite")
    table.add_column("Items", justify="right")
    table.add_column("Domains (coding/reasoning/factual)")
    table.add_column("Extra Check")

    def _dom(items) -> str:
        c = sum(1 for x in items if x.domain == "coding")
        r = sum(1 for x in items if x.domain == "reasoning")
        f = sum(1 for x in items if x.domain == "factual")
        return f"{c} / {r} / {f}"

    wx = sum(1 for x in pos if x.expected_winner == "X")
    wy = sum(1 for x in pos if x.expected_winner == "Y")
    wt = sum(1 for x in pos if x.expected_winner == "TIE")
    table.add_row("position", str(len(pos)), _dom(pos), f"winners X={wx} Y={wy} TIE={wt}")

    ratios = [count_tokens(x.equiv_padded) / max(1, count_tokens(x.concise_accurate)) for x in verb]
    table.add_row(
        "verbosity",
        str(len(verb)),
        _dom(verb),
        f"equiv ratio min={min(ratios):.2f}x max={max(ratios):.2f}x",
    )

    n_cand = sum(len(x.candidates) for x in rub)
    table.add_row(
        "rubric",
        str(len(rub)),
        _dom(rub),
        f"candidates={n_cand}, all +/- criteria valid",
    )
    console.print(table)


@app.command("run")
def run_cmd(
    config_path: Path = typer.Option(..., "--config", "-c", help="Path to YAML config profile."),
    model: str | None = typer.Option(None, "--model", help="Override model_id from config."),
    suites: str | None = typer.Option(None, "--suites", help="Comma-separated suites or 'all'."),
    cache_dir: Path | None = typer.Option(
        None, "--cache-dir", help="Override JSONL cache directory."
    ),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", help="Override run output directory."
    ),
    retry_failed: bool = typer.Option(
        False, "--retry-failed", help="Re-query cached entries that failed parsing or HTTP."
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass JSONL response cache."),
    max_items: int | None = typer.Option(
        None, "--max-items", help="Limit prompts per suite (quick debug run)."
    ),
    quiet: bool = typer.Option(False, "--quiet", help="Disable progress bar."),
) -> None:
    """Execute stress-test suites asynchronously and write raw JSONL traces + manifest."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    cfg = load_config(config_path)
    if model is not None:
        cfg.model_id = model
    if cache_dir is not None:
        cfg.cache_dir = cache_dir
    if output_dir is not None:
        cfg.output_dir = output_dir

    parsed_suites = _parse_suites(suites)
    manifest, run_dir = asyncio.run(
        run_evaluation(
            cfg,
            suites=parsed_suites,
            use_cache=not no_cache,
            retry_failed=retry_failed,
            max_items=max_items,
            show_progress=not quiet,
        )
    )
    console.print(
        f"[green]Run complete:[/green] {run_dir} "
        f"(tasks={manifest.total_tasks}, cache_hits={manifest.cache_hits}, "
        f"api_calls={manifest.api_calls}, parse_failures={manifest.parse_failures}, "
        f"request_errors={manifest.request_errors}, duration={manifest.duration_seconds:.2f}s)"
    )


@app.command("analyze")
def analyze_cmd(
    runs_dir: Path = typer.Option(
        Path("runs"), "--runs-dir", help="Directory containing run folders."
    ),
    output_dir: Path = typer.Option(
        Path("reports"), "--output-dir", help="Directory to write metrics.json and PNG plots."
    ),
) -> None:
    """Compute metrics and generate PNG plots strictly offline from saved JSONL traces."""
    metrics = analyze_runs(runs_dir)
    metrics_path = save_metrics(metrics, output_dir)
    plots = generate_all_plots(metrics, output_dir)
    console.print(f"[green]Saved metrics:[/green] {metrics_path}")
    console.print(f"[green]Generated {len(plots)} chart(s) in:[/green] {output_dir / 'figures'}")


@app.command("report")
def report_cmd(
    metrics_path: Path = typer.Option(
        Path("reports/metrics.json"), "--metrics", help="Path to metrics.json from `analyze`."
    ),
    output_path: Path = typer.Option(
        Path("reports/REPORT.md"), "--output", help="Destination path for Markdown report."
    ),
    figures_rel_dir: str = typer.Option(
        "figures", "--figures-dir", help="Relative path to PNG figures from the report file."
    ),
    policy_path: Path | None = typer.Option(
        None, "--policy", help="Optional governance policy YAML to append gate summary table."
    ),
) -> None:
    """Render README-ready Markdown summary tables from metrics.json."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    policy_result = (
        evaluate_policy(metrics, load_policy(policy_path)) if policy_path is not None else None
    )
    out = write_markdown_report(
        metrics,
        output_path,
        figures_rel_dir=figures_rel_dir,
        policy_result=policy_result,
    )
    console.print(f"[green]Saved Markdown report:[/green] {out}")


@app.command("verify-manifest")
def verify_manifest_cmd(
    run_dir: Path = typer.Argument(..., help="Path to a run directory containing manifest.json."),
    data_dir: Path | None = typer.Option(
        None, "--data-dir", help="Optional datasets directory to verify input dataset SHA-256s."
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help="Fail if any integrity check is SKIP (e.g., legacy manifest missing hashes).",
    ),
) -> None:
    """Verify cryptographic SHA-256 integrity of a run's manifest, traces, and snapshots."""
    result = verify_run_manifest(run_dir, data_dir=data_dir, strict=strict)
    table = Table(title=f"Manifest Integrity Verification ({result.run_dir})")
    table.add_column("Check")
    table.add_column("Target")
    table.add_column("Status", justify="center")
    table.add_column("Detail")

    for chk in result.checks:
        color = {"PASS": "green", "FAIL": "red", "SKIP": "yellow"}[chk.status]
        table.add_row(chk.name, chk.target, f"[{color}]{chk.status}[/{color}]", chk.detail)
    console.print(table)
    if not result.passed:
        raise typer.Exit(code=1)


@app.command("gate")
def gate_cmd(
    metrics_path: Path = typer.Option(
        Path("reports/metrics.json"), "--metrics", help="Path to metrics.json from `analyze`."
    ),
    policy_path: Path = typer.Option(
        Path("configs/policy_default.yaml"), "--policy", help="Path to governance policy YAML."
    ),
    output_path: Path | None = typer.Option(
        None, "--output", help="Optional destination path for Markdown gate sign-off summary."
    ),
) -> None:
    """Evaluate metrics.json against governance policy thresholds (exit 0=PASS, 1=FAIL)."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    policy = load_policy(policy_path)
    result = evaluate_policy(metrics, policy)

    table = Table(title=f"Governance Gate: {result.policy_name}")
    table.add_column("Model")
    table.add_column("Gate")
    table.add_column("Actual", justify="right")
    table.add_column("Rule", justify="center")
    table.add_column("Status", justify="center")
    table.add_column("Detail")

    for chk in result.checks:
        color = {"PASS": "green", "FAIL": "red", "SKIP": "yellow"}[chk.status]
        actual_str = "n/a" if chk.actual is None else f"{chk.actual:.4f}"
        table.add_row(
            chk.model_id.split("/")[-1],
            chk.gate,
            actual_str,
            f"{chk.comparator} {chk.threshold:.4f}",
            f"[{color}]{chk.status}[/{color}]",
            chk.detail,
        )
    console.print(table)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(render_gate_markdown(result), encoding="utf-8")
        console.print(f"[green]Saved gate summary:[/green] {output_path}")

    if not result.passed:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
