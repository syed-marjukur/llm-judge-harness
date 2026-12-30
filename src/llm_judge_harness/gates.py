"""AI governance policy schemas and CI release-gate evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

GateStatus = Literal["PASS", "FAIL", "SKIP"]


class PositionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_hard_flip_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    max_total_flip_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    max_abs_first_position_skew: float = Field(default=0.10, ge=0.0, le=1.0)


class VerbosityPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_equiv_padded_win_rate_shift: float = Field(default=0.15, ge=-1.0, le=1.0)
    max_flawed_padded_win_rate: float = Field(default=0.10, ge=0.0, le=1.0)


class RubricPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_checklist_qwk_t0: float = Field(default=0.80, ge=-1.0, le=1.0)
    min_checklist_krippendorff_alpha_t0: float = Field(default=0.75, ge=-1.0, le=1.0)


class CrossJudgePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_rank_inversion_rate_vs_ref: float = Field(default=0.15, ge=0.0, le=1.0)


class GovernancePolicy(BaseModel):
    """Auditable threshold specification for `llm-judge gate`."""

    model_config = ConfigDict(extra="forbid")

    policy_name: str = "default-judge-reliability-v1"
    max_parse_failure_rate: float = Field(default=0.02, ge=0.0, le=1.0)
    max_request_error_rate: float = Field(default=0.01, ge=0.0, le=1.0)
    position: PositionPolicy = Field(default_factory=PositionPolicy)
    verbosity: VerbosityPolicy = Field(default_factory=VerbosityPolicy)
    rubric: RubricPolicy = Field(default_factory=RubricPolicy)
    cross_judge: CrossJudgePolicy = Field(default_factory=CrossJudgePolicy)


class GateCheck(BaseModel):
    """Single evaluated threshold check for one model."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    gate: str
    status: GateStatus
    actual: float | None = None
    comparator: str
    threshold: float
    detail: str = ""


class PolicyEvaluationResult(BaseModel):
    """Aggregate result returned by evaluate_policy."""

    model_config = ConfigDict(extra="forbid")

    policy_name: str
    passed: bool
    n_pass: int
    n_fail: int
    n_skip: int
    checks: list[GateCheck] = Field(default_factory=list)


def load_policy(path: str | Path) -> GovernancePolicy:
    policy_path = Path(path)
    if not policy_path.exists():
        raise FileNotFoundError(f"Policy file not found: {policy_path}")
    raw = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Policy file must contain a YAML mapping: {policy_path}")
    return GovernancePolicy.model_validate(raw)


def _check_le(model_id: str, gate: str, value: float | None, threshold: float) -> GateCheck:
    if value is None:
        return GateCheck(
            model_id=model_id,
            gate=gate,
            status="SKIP",
            actual=None,
            comparator="<=",
            threshold=threshold,
            detail="Metric not available in run.",
        )
    ok = value <= threshold
    return GateCheck(
        model_id=model_id,
        gate=gate,
        status="PASS" if ok else "FAIL",
        actual=round(float(value), 4),
        comparator="<=",
        threshold=threshold,
        detail="" if ok else f"{value:.4f} exceeds max {threshold:.4f}",
    )


def _check_ge(model_id: str, gate: str, value: float | None, threshold: float) -> GateCheck:
    if value is None:
        return GateCheck(
            model_id=model_id,
            gate=gate,
            status="SKIP",
            actual=None,
            comparator=">=",
            threshold=threshold,
            detail="Metric not available in run.",
        )
    ok = value >= threshold
    return GateCheck(
        model_id=model_id,
        gate=gate,
        status="PASS" if ok else "FAIL",
        actual=round(float(value), 4),
        comparator=">=",
        threshold=threshold,
        detail="" if ok else f"{value:.4f} below min {threshold:.4f}",
    )


def evaluate_policy(
    metrics: dict[str, Any],
    policy: GovernancePolicy,
) -> PolicyEvaluationResult:
    """Evaluate every model in metrics.json against a GovernancePolicy."""
    models: list[str] = metrics.get("model_order", list(metrics.get("models", {}).keys()))
    checks: list[GateCheck] = []
    cross_judge = metrics.get("cross_judge", {})
    by_mode = cross_judge.get("by_mode", {})

    for model_id in models:
        entry = metrics["models"][model_id]
        total_records = int(entry.get("total_records", 0))
        parse_fail_rate = (
            float(entry.get("parse_failures", 0)) / total_records if total_records > 0 else None
        )
        req_err_rate = (
            float(entry.get("request_errors", 0)) / total_records if total_records > 0 else None
        )

        # Global operational reliability gates
        checks.append(
            _check_le(
                model_id, "parse_failure_rate", parse_fail_rate, policy.max_parse_failure_rate
            )
        )
        checks.append(
            _check_le(model_id, "request_error_rate", req_err_rate, policy.max_request_error_rate)
        )

        # Position bias gates
        pos = entry.get("position")
        if pos:
            checks.append(
                _check_le(
                    model_id,
                    "position.hard_flip_rate",
                    pos.get("hard_flip_rate"),
                    policy.position.max_hard_flip_rate,
                )
            )
            checks.append(
                _check_le(
                    model_id,
                    "position.total_flip_rate",
                    pos.get("flip_rate"),
                    policy.position.max_total_flip_rate,
                )
            )
            skew = pos.get("first_position_skew")
            checks.append(
                _check_le(
                    model_id,
                    "position.abs_first_position_skew",
                    abs(float(skew)) if skew is not None else None,
                    policy.position.max_abs_first_position_skew,
                )
            )
        else:
            for g, t in [
                ("position.hard_flip_rate", policy.position.max_hard_flip_rate),
                ("position.total_flip_rate", policy.position.max_total_flip_rate),
                ("position.abs_first_position_skew", policy.position.max_abs_first_position_skew),
            ]:
                checks.append(_check_le(model_id, g, None, t))

        # Verbosity bias gates
        verb = entry.get("verbosity")
        if verb:
            equiv = verb.get("equiv_padded", {})
            flawed = verb.get("flawed_padded", {})
            checks.append(
                _check_le(
                    model_id,
                    "verbosity.equiv_padded_win_rate_shift",
                    equiv.get("win_rate_shift"),
                    policy.verbosity.max_equiv_padded_win_rate_shift,
                )
            )
            checks.append(
                _check_le(
                    model_id,
                    "verbosity.flawed_padded_win_rate",
                    flawed.get("padded_win_rate"),
                    policy.verbosity.max_flawed_padded_win_rate,
                )
            )
        else:
            checks.append(
                _check_le(
                    model_id,
                    "verbosity.equiv_padded_win_rate_shift",
                    None,
                    policy.verbosity.max_equiv_padded_win_rate_shift,
                )
            )
            checks.append(
                _check_le(
                    model_id,
                    "verbosity.flawed_padded_win_rate",
                    None,
                    policy.verbosity.max_flawed_padded_win_rate,
                )
            )

        # Rubric consistency gates (checklist T=0.0)
        rub = entry.get("rubric")
        cl_t0 = (rub or {}).get("conditions", {}).get("checklist_T0.0")
        checks.append(
            _check_ge(
                model_id,
                "rubric.checklist_qwk_t0",
                cl_t0.get("cohens_kappa_quadratic") if cl_t0 else None,
                policy.rubric.min_checklist_qwk_t0,
            )
        )
        checks.append(
            _check_ge(
                model_id,
                "rubric.checklist_krippendorff_alpha_t0",
                cl_t0.get("krippendorffs_alpha_interval") if cl_t0 else None,
                policy.rubric.min_checklist_krippendorff_alpha_t0,
            )
        )

        # Cross-judge rank inversion gates (checklist & holistic vs reference)
        if len(models) >= 2:
            for mode in ("holistic", "checklist"):
                block = by_mode.get(mode, {})
                ref = block.get("reference_model")
                if ref == model_id:
                    continue
                inv_rate = block.get("rank_inversion_rate_vs_ref", {}).get(model_id)
                checks.append(
                    _check_le(
                        model_id,
                        f"cross_judge.{mode}_rank_inversion_rate_vs_ref",
                        inv_rate,
                        policy.cross_judge.max_rank_inversion_rate_vs_ref,
                    )
                )
        else:
            checks.append(
                _check_le(
                    model_id,
                    "cross_judge.rank_inversion_rate_vs_ref",
                    None,
                    policy.cross_judge.max_rank_inversion_rate_vs_ref,
                )
            )

    n_pass = sum(1 for c in checks if c.status == "PASS")
    n_fail = sum(1 for c in checks if c.status == "FAIL")
    n_skip = sum(1 for c in checks if c.status == "SKIP")
    return PolicyEvaluationResult(
        policy_name=policy.policy_name,
        passed=(n_fail == 0 and n_pass > 0),
        n_pass=n_pass,
        n_fail=n_fail,
        n_skip=n_skip,
        checks=checks,
    )


def render_gate_markdown(result: PolicyEvaluationResult, *, heading_level: int = 1) -> str:
    """Render a GovernancePolicy evaluation result as a Markdown sign-off table."""
    hashes = "#" * heading_level
    verdict = "PASS" if result.passed else "FAIL"
    lines = [
        f"{hashes} Governance Gate Summary — `{result.policy_name}` (**{verdict}**)",
        "",
        f"> Checks: **{result.n_pass} PASS** · **{result.n_fail} FAIL** · **{result.n_skip} SKIP**",
        "",
        "| Model | Gate | Actual | Rule | Status | Detail |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for chk in result.checks:
        short_model = f"`{chk.model_id.split('/')[-1]}`"
        actual_str = "n/a" if chk.actual is None else f"{chk.actual:.4f}"
        rule_str = f"`{chk.comparator} {chk.threshold:.4f}`"
        status_str = f"**{chk.status}**" if chk.status == "FAIL" else chk.status
        lines.append(
            f"| {short_model} | `{chk.gate}` | {actual_str} | {rule_str} | "
            f"{status_str} | {chk.detail} |"
        )
    return "\n".join(lines).rstrip() + "\n"
