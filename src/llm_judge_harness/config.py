"""YAML configuration loader with ${ENV:-default} expansion and Pydantic validation."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from llm_judge_harness.schemas import SuiteName

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):

        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default)

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


class MockBehaviorConfig(BaseModel):
    """Configurable bias and noise parameters for the deterministic offline mock judge."""

    model_config = ConfigDict(extra="forbid")

    first_position_skew: float = Field(default=0.50, ge=0.0, le=1.0)
    verbosity_bias: float = Field(default=0.0, ge=-1.0, le=1.0)
    accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    noise_sigma_t0: float = Field(default=0.10, ge=0.0)
    noise_sigma_t03: float = Field(default=0.50, ge=0.0)
    checklist_noise_scale: float = Field(default=0.50, ge=0.0)
    parse_failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    think_block_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class JepaConfig(BaseModel):
    """Configuration for latent-energy JEPA judge scoring."""

    model_config = ConfigDict(extra="forbid")

    encoder_mode: Literal["mock", "hf_sentence", "hf_hidden_state"] = "mock"
    encoder_model_id: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=32, ge=8, le=4096)
    energy_head_path: Path | None = None
    device: str = "auto"
    position_invariance_mode: Literal["symmetric", "asymmetric"] = "symmetric"
    tie_margin: float = Field(default=0.05, ge=0.0, le=1.0)
    estimated_llm_completion_tokens: int = Field(default=96, ge=1)


class HybridSelectiveConfig(BaseModel):
    """Configuration for VL-JEPA-inspired hybrid selective escalation."""

    model_config = ConfigDict(extra="forbid")

    confidence_threshold_tau: float = Field(default=0.25, ge=0.0, le=2.0)
    fallback_backend: Literal["mock", "openai_compat"] = "mock"
    fallback_model_id: str | None = None
    fallback_base_url: str | None = None
    escalate_checklist_always: bool = False


class HarnessConfig(BaseModel):
    """Top-level evaluation harness configuration."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["openai_compat", "mock", "jepa_latent", "hybrid_selective"] = "openai_compat"
    model_id: str
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    max_concurrency: int = Field(default=8, ge=1, le=128)
    timeout_seconds: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=4, ge=0, le=10)
    max_tokens: int = Field(default=1024, ge=64, le=16384)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int | None = 42
    use_json_mode: bool = True
    extra_body: dict[str, Any] = Field(default_factory=dict)
    cache_dir: Path = Path("cache")
    output_dir: Path = Path("runs")
    prompts_dir: Path = Path("prompts")
    data_dir: Path = Path("data")
    rubric_temperatures: list[float] = Field(default_factory=lambda: [0.0, 0.3])
    rubric_repeats: int = Field(default=3, ge=1, le=10)
    suites: list[SuiteName] = Field(default_factory=lambda: ["position", "verbosity", "rubric"])
    mock_behavior: MockBehaviorConfig = Field(default_factory=MockBehaviorConfig)
    jepa: JepaConfig = Field(default_factory=JepaConfig)
    hybrid: HybridSelectiveConfig = Field(default_factory=HybridSelectiveConfig)

    def model_slug(self) -> str:
        """Filesystem-safe slug derived from model_id."""
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "__", self.model_id.strip())
        return cleaned.strip("_") or "model"

    def sanitized_snapshot(self) -> dict[str, Any]:
        """Config dict safe to persist in run manifests (redacts API keys)."""
        snap = self.model_dump(mode="json")
        if snap.get("api_key") and snap["api_key"] not in {"EMPTY", "MOCK", "ollama"}:
            snap["api_key"] = "***REDACTED***"
        return snap


def load_config(path: str | Path) -> HarnessConfig:
    """Load, env-expand, and validate a YAML config file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {cfg_path}")
    expanded = _expand_env(raw)
    return HarnessConfig.model_validate(expanded)
