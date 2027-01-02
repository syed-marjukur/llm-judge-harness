"""Tests for JEPA latent-energy judge, hybrid selective escalation, and latent metrics."""

from __future__ import annotations

from pathlib import Path

import nbformat
import numpy as np
import pytest
from typer.testing import CliRunner

from llm_judge_harness.cli import app
from llm_judge_harness.config import (
    HarnessConfig,
    HybridSelectiveConfig,
    JepaConfig,
    MockBehaviorConfig,
    load_config,
)
from llm_judge_harness.integrity import verify_run_manifest
from llm_judge_harness.metrics import analyze_runs
from llm_judge_harness.metrics.latent import compute_effective_rank
from llm_judge_harness.plotting import generate_all_plots
from llm_judge_harness.reporting import render_markdown_report
from llm_judge_harness.runner import run_evaluation

REPO_ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


async def test_jepa_latent_symmetric_840_call_run_and_integrity(tmp_path: Path) -> None:
    cfg = load_config(REPO_ROOT / "configs" / "jepa_latent.yaml")
    cfg.data_dir = REPO_ROOT / "data"
    cfg.prompts_dir = REPO_ROOT / "prompts"
    cfg.cache_dir = tmp_path / "cache"
    cfg.output_dir = tmp_path / "runs"

    manifest, run_dir = await run_evaluation(cfg, use_cache=True, show_progress=False)
    assert manifest.total_tasks == 840
    assert manifest.parse_failures == 0
    assert manifest.request_errors == 0

    ver = verify_run_manifest(run_dir, data_dir=REPO_ROOT / "data", strict=True)
    assert ver.passed is True

    metrics = analyze_runs(tmp_path / "runs")
    entry = metrics["models"][cfg.model_id]
    assert entry["position"]["flip_rate"] == 0.0
    assert entry["latent"] is not None
    assert entry["latent"]["mean_energy_swap_drift"] == 0.0
    assert entry["latent"]["latent_separation_gap"] > 0.0
    assert (
        entry["latent"]["mean_energy_flawed_minus_concise"]
        > entry["latent"]["mean_energy_equiv_minus_concise"]
    )
    assert entry["latent"]["collapse_detected"] is False
    assert entry["compute"]["total_decoded_tokens"] == 0
    assert entry["compute"]["total_decoded_tokens_saved"] > 0

    plots = generate_all_plots(metrics, tmp_path / "reports")
    assert any(p.name == "compute_vs_reliability.png" for p in plots)
    assert (tmp_path / "reports" / "figures" / "compute_vs_reliability.png").exists()

    md = render_markdown_report(metrics)
    assert "synthetic `mock` judge runs" in md
    assert "JEPA Latent Invariance & Selective Judging" in md
    assert "compute_vs_reliability.png" in md


async def test_jepa_latent_asymmetric_shows_nonzero_order_drift(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        backend="jepa_latent",
        model_id="jepa-latent-asym",
        data_dir=REPO_ROOT / "data",
        prompts_dir=REPO_ROOT / "prompts",
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "runs",
        suites=["position"],
        jepa=JepaConfig(encoder_mode="mock", position_invariance_mode="asymmetric"),
    )
    await run_evaluation(cfg, use_cache=False, show_progress=False)
    metrics = analyze_runs(tmp_path / "runs")
    lat = metrics["models"]["jepa-latent-asym"]["latent"]
    assert lat["mean_energy_swap_drift"] > 0.0


async def test_hybrid_selective_escalation_and_token_savings(tmp_path: Path) -> None:
    # Low tau -> fast-path most items; high tau -> escalate almost everything.
    cfg_low = HarnessConfig(
        backend="hybrid_selective",
        model_id="hybrid-low-tau",
        data_dir=REPO_ROOT / "data",
        prompts_dir=REPO_ROOT / "prompts",
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "runs_low",
        suites=["position", "verbosity"],
        mock_behavior=MockBehaviorConfig(parse_failure_rate=0.0),
        jepa=JepaConfig(encoder_mode="mock", estimated_llm_completion_tokens=96),
        hybrid=HybridSelectiveConfig(confidence_threshold_tau=0.20, fallback_backend="mock"),
    )
    cfg_high = cfg_low.model_copy(
        update={
            "model_id": "hybrid-high-tau",
            "output_dir": tmp_path / "runs_high",
            "hybrid": HybridSelectiveConfig(confidence_threshold_tau=0.95, fallback_backend="mock"),
        }
    )
    await run_evaluation(cfg_low, use_cache=False, show_progress=False)
    await run_evaluation(cfg_high, use_cache=False, show_progress=False)

    m_low = analyze_runs(tmp_path / "runs_low")["models"]["hybrid-low-tau"]["latent"]
    m_high = analyze_runs(tmp_path / "runs_high")["models"]["hybrid-high-tau"]["latent"]

    assert m_low["escalation_rate"] < m_high["escalation_rate"]
    assert m_low["total_decoded_tokens_saved"] > m_high["total_decoded_tokens_saved"]
    assert m_low["token_savings_pct"] > 0.0
    assert m_low["n_escalated"] + m_low["n_fastpath"] == m_low["n_selective_records"]


def test_effective_rank_detects_collapse() -> None:
    rng = np.random.default_rng(7)
    full_rank = rng.standard_normal((64, 16))
    info_ok = compute_effective_rank(full_rank)
    assert info_ok["collapse_detected"] is False
    assert info_ok["normalized_effective_rank"] > 0.7

    # Rank-1 collapsed matrix
    base = rng.standard_normal((64, 1))
    collapsed = np.repeat(base, 16, axis=1)
    info_bad = compute_effective_rank(collapsed)
    assert info_bad["collapse_detected"] is True
    assert info_bad["normalized_effective_rank"] < 0.25


def test_strict_mock_provenance_banner_for_jepa_and_hybrid() -> None:
    def _fixture(backend: str, encoder_mode: str, fallback_backend: str) -> dict:
        return {
            "model_order": ["m1"],
            "models": {
                "m1": {
                    "manifest": {
                        "backend": backend,
                        "cache_hits": 0,
                        "prompt_hashes": {},
                        "config_snapshot": {
                            "jepa": {"encoder_mode": encoder_mode},
                            "hybrid": {"fallback_backend": fallback_backend},
                        },
                    },
                    "total_records": 10,
                    "parse_failures": 0,
                    "request_errors": 0,
                    "think_block_count": 0,
                }
            },
            "cross_judge": {"models": ["m1"], "by_mode": {}},
        }

    assert "synthetic `mock` judge runs" in render_markdown_report(
        _fixture("jepa_latent", "mock", "mock")
    )
    assert "synthetic `mock` judge runs" in render_markdown_report(
        _fixture("hybrid_selective", "hf_sentence", "mock")
    )
    assert "synthetic `mock` judge runs" in render_markdown_report(
        _fixture("hybrid_selective", "mock", "openai_compat")
    )
    assert "synthetic `mock` judge runs" not in render_markdown_report(
        _fixture("hybrid_selective", "hf_sentence", "openai_compat")
    )
    assert "synthetic `mock` judge runs" not in render_markdown_report(
        _fixture("jepa_latent", "hf_sentence", "openai_compat")
    )


def test_existing_mock_cache_key_compatibility() -> None:
    """Ensure cache keys for standard mock/openai_compat backends remain unchanged."""
    from llm_judge_harness.cache import build_cache_key
    from llm_judge_harness.prompts import canonical_json, sha256_text

    key = build_cache_key(
        model_id="mock-judge",
        backend="mock",
        prompt_template_id="pairwise_judge",
        prompt_version="1.0.0",
        prompt_template_hash="a" * 64,
        rendered_messages_hash="b" * 64,
        temperature=0.0,
        top_p=1.0,
        max_tokens=1024,
        seed=42,
        run_index=0,
        suite="position",
        item_id="pos_01",
        variant_id="order_XY",
        extra_body={},
    )
    expected = sha256_text(
        canonical_json(
            {
                "model_id": "mock-judge",
                "backend": "mock",
                "prompt_template_id": "pairwise_judge",
                "prompt_version": "1.0.0",
                "prompt_template_hash": "a" * 64,
                "rendered_messages_hash": "b" * 64,
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 1024,
                "seed": 42,
                "run_index": 0,
                "suite": "position",
                "item_id": "pos_01",
                "variant_id": "order_XY",
                "extra_body": {},
            }
        )
    )
    assert key == expected


def test_train_llm_jepa_notebook_is_valid_nbformat() -> None:
    nb_path = REPO_ROOT / "notebooks" / "train_llm_jepa_judge.ipynb"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    full_src = "\n".join("".join(c.source) for c in nb.cells)
    assert ".[dev,jepa]" in full_src or ".[jepa]" in full_src
    assert "LLMJepaLossConfig" in full_src
    assert "verify-manifest" in full_src


def test_cli_runs_jepa_config_cleanly(tmp_path: Path) -> None:
    res = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(REPO_ROOT / "configs" / "jepa_latent.yaml"),
            "--max-items",
            "3",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output-dir",
            str(tmp_path / "runs"),
            "--quiet",
        ],
    )
    assert res.exit_code == 0, res.output
    # Also ensure non-mock encoder fails with a helpful ImportError message when [jepa] is absent.
    from llm_judge_harness.clients.jepa_latent import JepaLatentJudgeClient

    client = JepaLatentJudgeClient(jepa_config=JepaConfig(encoder_mode="hf_sentence"))
    with pytest.raises(ImportError, match="\\[jepa\\]"):
        client._ensure_hf_sentence()
