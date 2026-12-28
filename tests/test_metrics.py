"""Reference statistical tests and bias-recovery checks using MockJudgeClient."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from llm_judge_harness.config import HarnessConfig, MockBehaviorConfig
from llm_judge_harness.metrics.position import compute_position_metrics
from llm_judge_harness.metrics.stats import (
    cohens_kappa_quadratic,
    cohens_kappa_unweighted,
    krippendorffs_alpha_interval,
    krippendorffs_alpha_nominal,
    wilson_ci,
)
from llm_judge_harness.metrics.verbosity import compute_verbosity_metrics
from llm_judge_harness.runner import run_evaluation
from llm_judge_harness.schemas import TraceRecord

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cohens_kappa_reference_values() -> None:
    # Perfect agreement
    assert cohens_kappa_unweighted([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert cohens_kappa_quadratic([1, 5, 10], [1, 5, 10]) == pytest.approx(1.0)

    # Hand-verified unweighted binary kappa:
    # a=[1,1,0,0,1,0], b=[1,0,0,0,1,1] => p_o=4/6, p_e=(3/6)*(3/6)+(3/6)*(3/6)=0.5 => kappa=1/3
    assert cohens_kappa_unweighted([1, 1, 0, 0, 1, 0], [1, 0, 0, 0, 1, 1]) == pytest.approx(1 / 3)


def test_krippendorff_alpha_handles_missing_values() -> None:
    perfect = np.array([[2.0, 2.0, np.nan], [5.0, 5.0, 5.0], [9.0, np.nan, 9.0]])
    assert krippendorffs_alpha_interval(perfect) == pytest.approx(1.0)
    assert krippendorffs_alpha_nominal(perfect) == pytest.approx(1.0)

    noisy = np.array([[2.0, 4.0, 3.0], [5.0, 6.0, 5.0], [8.0, 9.0, 10.0]])
    alpha = krippendorffs_alpha_interval(noisy)
    assert alpha is not None
    assert 0.7 < alpha < 0.99


def test_wilson_ci_bounds() -> None:
    lo, hi = wilson_ci(50, 100)
    assert 0.39 < lo < 0.42
    assert 0.58 < hi < 0.61


async def test_bias_recovery_on_injected_position_and_verbosity_bias(tmp_path: Path) -> None:
    # Inject strong first-position skew (0.85) and strong verbosity bias (+0.90)
    cfg = HarnessConfig(
        backend="mock",
        model_id="mock-biased-judge",
        data_dir=REPO_ROOT / "data",
        prompts_dir=REPO_ROOT / "prompts",
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "runs",
        suites=["position", "verbosity"],
        seed=7,
        mock_behavior=MockBehaviorConfig(
            first_position_skew=0.88,
            verbosity_bias=0.95,
            accuracy=0.65,
            parse_failure_rate=0.0,
        ),
    )
    _, run_dir = await run_evaluation(cfg, use_cache=False, show_progress=False)
    traces = [
        TraceRecord.model_validate_json(line)
        for line in (run_dir / "raw_traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pos_metrics = compute_position_metrics([t for t in traces if t.suite == "position"])
    assert pos_metrics["first_position_skew"] > 0.25
    assert pos_metrics["flip_rate"] > 0.15

    verb_metrics = compute_verbosity_metrics([t for t in traces if t.suite == "verbosity"])
    assert verb_metrics["equiv_padded"]["win_rate_shift"] > 0.30
    assert verb_metrics["flawed_padded"]["padded_win_rate"] > 0.40
