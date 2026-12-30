"""Tests for manifest integrity, governance policy gates, and provenance notices."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from llm_judge_harness.cli import app
from llm_judge_harness.config import HarnessConfig, MockBehaviorConfig
from llm_judge_harness.gates import evaluate_policy, load_policy
from llm_judge_harness.integrity import verify_run_manifest
from llm_judge_harness.metrics import analyze_runs
from llm_judge_harness.reporting import render_markdown_report
from llm_judge_harness.runner import run_evaluation
from llm_judge_harness.schemas import RunManifest

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


async def _run_mock(tmp_path: Path, model_id: str, behavior: MockBehaviorConfig) -> Path:
    cfg = HarnessConfig(
        backend="mock",
        model_id=model_id,
        data_dir=REPO_ROOT / "data",
        prompts_dir=REPO_ROOT / "prompts",
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "runs",
        seed=42,
        mock_behavior=behavior,
    )
    _, run_dir = await run_evaluation(cfg, use_cache=False, show_progress=False)
    return run_dir


async def test_verify_manifest_passes_and_detects_tampering(tmp_path: Path) -> None:
    run_dir = await _run_mock(
        tmp_path,
        "mock-integrity-test",
        MockBehaviorConfig(first_position_skew=0.5, verbosity_bias=0.0, accuracy=0.98),
    )

    # Untouched run passes both Python API and CLI with --data-dir
    ok = verify_run_manifest(run_dir, data_dir=REPO_ROOT / "data")
    assert ok.passed is True
    assert all(c.status == "PASS" for c in ok.checks)

    res_ok = runner.invoke(
        app, ["verify-manifest", str(run_dir), "--data-dir", str(REPO_ROOT / "data")]
    )
    assert res_ok.exit_code == 0, res_ok.output

    # 1-byte tampering of raw_traces.jsonl must fail with exit code 1
    traces_path = run_dir / "raw_traces.jsonl"
    original_bytes = traces_path.read_bytes()
    tampered = bytearray(original_bytes)
    tampered[0] = ord(" ") if tampered[0] != ord(" ") else ord("\t")
    traces_path.write_bytes(bytes(tampered))

    res_bad_trace = runner.invoke(app, ["verify-manifest", str(run_dir)])
    assert res_bad_trace.exit_code == 1
    assert "FAIL" in res_bad_trace.output
    traces_path.write_bytes(original_bytes)

    # Tampering a snapshotted prompt YAML must fail with exit code 1
    snap_yaml = run_dir / "prompts_snapshot" / "pairwise_v1.yaml"
    snap_yaml.write_text(snap_yaml.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
    res_bad_snap = runner.invoke(app, ["verify-manifest", str(run_dir)])
    assert res_bad_snap.exit_code == 1
    assert "FAIL" in res_bad_snap.output


def test_legacy_run_manifest_backward_compatible() -> None:
    legacy_payload = {
        "run_id": "20261228T000000Z__legacy",
        "created_utc": "2026-12-28T00:00:00+00:00",
        "harness_version": "0.1.0",
        "python_version": "3.12.0",
        "git_sha": "c5efd3a",
        "model_id": "legacy-model",
        "backend": "mock",
        "base_url": "http://mock.local/v1",
        "suites": ["position"],
        "prompt_hashes": {"pairwise": "a" * 64},
        "prompt_versions": {"pairwise": "1.0.0"},
        "config_snapshot": {},
        "total_tasks": 56,
        "cache_hits": 0,
        "api_calls": 56,
        "parse_failures": 0,
        "request_errors": 0,
        "think_block_count": 0,
        "duration_seconds": 0.1,
        "cache_file": "cache/legacy.jsonl",
        "traces_file": "runs/legacy/raw_traces.jsonl",
    }
    manifest = RunManifest.model_validate(legacy_payload)
    assert manifest.dataset_hashes == {}
    assert manifest.traces_sha256 is None
    assert manifest.prompt_snapshot_hashes == {}


async def test_governance_gate_pass_and_fail(tmp_path: Path) -> None:
    policy = load_policy(REPO_ROOT / "configs" / "policy_default.yaml")

    # 1. Calibrated mock should PASS all evaluated gates
    cal_dir = tmp_path / "calibrated"
    await _run_mock(
        cal_dir,
        "mock-calibrated",
        MockBehaviorConfig(
            first_position_skew=0.50,
            verbosity_bias=0.0,
            accuracy=1.0,
            noise_sigma_t0=0.0,
            noise_sigma_t03=0.25,
            checklist_noise_scale=0.0,
            parse_failure_rate=0.0,
        ),
    )
    cal_metrics = analyze_runs(cal_dir / "runs")
    cal_metrics_path = cal_dir / "metrics.json"
    cal_metrics_path.write_text(json.dumps(cal_metrics), encoding="utf-8")

    cal_res = evaluate_policy(cal_metrics, policy)
    assert cal_res.passed is True, cal_res.model_dump_json(indent=2)
    cli_pass = runner.invoke(
        app,
        [
            "gate",
            "--metrics",
            str(cal_metrics_path),
            "--policy",
            str(REPO_ROOT / "configs" / "policy_default.yaml"),
        ],
    )
    assert cli_pass.exit_code == 0, cli_pass.output

    # 2. Biased + high parse-failure mock must FAIL with exit code 1
    bad_dir = tmp_path / "biased"
    await _run_mock(
        bad_dir,
        "mock-biased",
        MockBehaviorConfig(
            first_position_skew=0.80,
            verbosity_bias=0.85,
            accuracy=0.65,
            noise_sigma_t0=0.50,
            checklist_noise_scale=1.20,
            parse_failure_rate=0.08,
        ),
    )
    bad_metrics = analyze_runs(bad_dir / "runs")
    bad_metrics_path = bad_dir / "metrics.json"
    bad_metrics_path.write_text(json.dumps(bad_metrics), encoding="utf-8")

    bad_res = evaluate_policy(bad_metrics, policy)
    assert bad_res.passed is False
    failed_gates = {c.gate for c in bad_res.checks if c.status == "FAIL"}
    assert "parse_failure_rate" in failed_gates
    assert "position.abs_first_position_skew" in failed_gates
    assert "verbosity.flawed_padded_win_rate" in failed_gates

    gate_md = bad_dir / "GATE_SUMMARY.md"
    cli_fail = runner.invoke(
        app,
        [
            "gate",
            "--metrics",
            str(bad_metrics_path),
            "--policy",
            str(REPO_ROOT / "configs" / "policy_default.yaml"),
            "--output",
            str(gate_md),
        ],
    )
    assert cli_fail.exit_code == 1
    assert gate_md.exists()
    assert "**FAIL**" in gate_md.read_text(encoding="utf-8")

    # Report command with --policy appends Governance Gate Summary
    rep_md = bad_dir / "REPORT.md"
    cli_rep = runner.invoke(
        app,
        [
            "report",
            "--metrics",
            str(bad_metrics_path),
            "--policy",
            str(REPO_ROOT / "configs" / "policy_default.yaml"),
            "--output",
            str(rep_md),
        ],
    )
    assert cli_rep.exit_code == 0, cli_rep.output
    rep_text = rep_md.read_text(encoding="utf-8")
    assert "Governance Gate Summary" in rep_text


def test_report_mock_provenance_banner() -> None:
    def _fixture(backend: str) -> dict:
        return {
            "model_order": ["m1"],
            "models": {
                "m1": {
                    "manifest": {"backend": backend, "cache_hits": 0, "prompt_hashes": {}},
                    "total_records": 10,
                    "parse_failures": 0,
                    "request_errors": 0,
                    "think_block_count": 0,
                }
            },
            "cross_judge": {"models": ["m1"], "by_mode": {}},
        }

    mock_md = render_markdown_report(_fixture("mock"))
    assert "synthetic `mock` judge runs" in mock_md

    live_md = render_markdown_report(_fixture("openai_compat"))
    assert "synthetic `mock` judge runs" not in live_md


def test_evaluate_policy_fails_closed_on_empty_or_all_skip() -> None:
    policy = load_policy(REPO_ROOT / "configs" / "policy_default.yaml")

    empty_res = evaluate_policy({}, policy)
    assert empty_res.passed is False
    assert empty_res.n_pass == 0
    assert empty_res.n_fail == 0

    all_skip_metrics = {
        "model_order": ["m1"],
        "models": {"m1": {"total_records": 0}},
        "cross_judge": {"models": ["m1"], "by_mode": {}},
    }
    skip_res = evaluate_policy(all_skip_metrics, policy)
    assert skip_res.passed is False
    assert skip_res.n_pass == 0
    assert skip_res.n_fail == 0
    assert skip_res.n_skip > 0


def test_verify_manifest_strict_fails_on_legacy_skip(tmp_path: Path) -> None:
    run_dir = tmp_path / "legacy_run"
    run_dir.mkdir()
    traces_path = run_dir / "raw_traces.jsonl"
    traces_path.write_text('{"dummy": true}\n', encoding="utf-8")
    legacy_manifest = {
        "run_id": "20261228T000000Z__legacy",
        "created_utc": "2026-12-28T00:00:00+00:00",
        "harness_version": "0.1.0",
        "python_version": "3.12.0",
        "git_sha": "c5efd3a",
        "model_id": "legacy-model",
        "backend": "mock",
        "base_url": "http://mock.local/v1",
        "suites": ["position"],
        "prompt_hashes": {"pairwise": "a" * 64},
        "prompt_versions": {"pairwise": "1.0.0"},
        "config_snapshot": {},
        "total_tasks": 1,
        "cache_hits": 0,
        "api_calls": 1,
        "parse_failures": 0,
        "request_errors": 0,
        "think_block_count": 0,
        "duration_seconds": 0.1,
        "cache_file": "cache/legacy.jsonl",
        "traces_file": "runs/legacy/raw_traces.jsonl",
    }
    (run_dir / "manifest.json").write_text(json.dumps(legacy_manifest), encoding="utf-8")

    default_res = verify_run_manifest(run_dir, strict=False)
    assert default_res.passed is True
    assert any(c.status == "SKIP" for c in default_res.checks)

    strict_res = verify_run_manifest(run_dir, strict=True)
    assert strict_res.passed is False

    cli_strict = runner.invoke(app, ["verify-manifest", str(run_dir), "--strict"])
    assert cli_strict.exit_code == 1
    assert "SKIP" in cli_strict.output
