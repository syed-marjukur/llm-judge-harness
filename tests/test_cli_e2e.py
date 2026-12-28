"""End-to-end CLI tests (2 mock judge scales + cross-judge plots) and Colab notebook check."""

from __future__ import annotations

import json
import time
from pathlib import Path

import nbformat
from typer.testing import CliRunner

from llm_judge_harness.cli import app

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_cli_end_to_end_two_models_and_cross_judge_report(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    cache_dir = tmp_path / "cache"
    runs_dir = tmp_path / "runs"
    reports_dir = tmp_path / "reports"

    # Write two mock configs simulating a 3B noisy judge and a 32B stronger judge.
    cfg_small = tmp_path / "small.yaml"
    cfg_small.write_text(
        f"""
backend: mock
model_id: mock/Qwen2.5-3B-Instruct
data_dir: {REPO_ROOT / "data"}
prompts_dir: {REPO_ROOT / "prompts"}
cache_dir: {cache_dir}
output_dir: {runs_dir}
seed: 101
mock_behavior:
  first_position_skew: 0.72
  verbosity_bias: 0.60
  accuracy: 0.78
  noise_sigma_t0: 0.30
  noise_sigma_t03: 0.85
  parse_failure_rate: 0.05
  think_block_rate: 0.10
""",
        encoding="utf-8",
    )
    cfg_large = tmp_path / "large.yaml"
    cfg_large.write_text(
        f"""
backend: mock
model_id: mock/Qwen2.5-32B-Instruct-AWQ
data_dir: {REPO_ROOT / "data"}
prompts_dir: {REPO_ROOT / "prompts"}
cache_dir: {cache_dir}
output_dir: {runs_dir}
seed: 202
mock_behavior:
  first_position_skew: 0.54
  verbosity_bias: 0.10
  accuracy: 0.94
  noise_sigma_t0: 0.08
  noise_sigma_t03: 0.30
  parse_failure_rate: 0.01
  think_block_rate: 0.0
""",
        encoding="utf-8",
    )

    res_val = runner.invoke(app, ["validate-data", "--data-dir", str(REPO_ROOT / "data")])
    assert res_val.exit_code == 0, res_val.output

    for cfg in (cfg_small, cfg_large):
        res_run = runner.invoke(app, ["run", "--config", str(cfg), "--quiet"])
        assert res_run.exit_code == 0, res_run.output

    res_an = runner.invoke(
        app,
        ["analyze", "--runs-dir", str(runs_dir), "--output-dir", str(reports_dir)],
    )
    assert res_an.exit_code == 0, res_an.output

    metrics_file = reports_dir / "metrics.json"
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert len(metrics["model_order"]) == 2
    assert metrics["models"]["mock/Qwen2.5-3B-Instruct"]["parse_failures"] > 0
    assert metrics["models"]["mock/Qwen2.5-3B-Instruct"]["think_block_count"] > 0
    assert (
        metrics["cross_judge"]["by_mode"]["holistic"]["spearman_matrix"][
            "mock/Qwen2.5-3B-Instruct"
        ]["mock/Qwen2.5-32B-Instruct-AWQ"]
        is not None
    )

    report_file = reports_dir / "REPORT.md"
    res_rep = runner.invoke(
        app,
        ["report", "--metrics", str(metrics_file), "--output", str(report_file)],
    )
    assert res_rep.exit_code == 0, res_rep.output

    report_text = report_file.read_text(encoding="utf-8")
    assert "Position Bias" in report_text
    assert "Verbosity Bias" in report_text
    assert "Rubric Consistency" in report_text
    assert "Cross-Judge Rank Correlation" in report_text
    assert "Criterion-Level Binary Agreement" in report_text

    for png_name in (
        "position_bias.png",
        "verbosity_bias.png",
        "rubric_variance.png",
        "cross_judge_correlation.png",
    ):
        png = reports_dir / "figures" / png_name
        assert png.exists() and png.stat().st_size > 10_000

    # Ensure offline end-to-end stays snappy
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0


def test_colab_notebook_is_valid_nbformat() -> None:
    nb_path = REPO_ROOT / "notebooks" / "run_colab.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    full_src = "\n".join("".join(c.source) for c in nb.cells)
    assert "HF_TOKEN" in full_src
    assert "google.colab.userdata" in full_src or "from google.colab import userdata" in full_src
    assert "Qwen3-30B-A3B-Instruct-2507" in full_src
    assert "drive.mount" in full_src
