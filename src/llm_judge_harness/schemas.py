"""Pydantic v2 schemas for datasets, verdicts, cache entries, and run manifests."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Domain = Literal["coding", "reasoning", "factual"]
Difficulty = Literal["easy", "medium", "hard"]
SuiteName = Literal["position", "verbosity", "rubric"]
JudgeMode = Literal["pairwise", "holistic", "checklist"]
ParseStatus = Literal["ok_strict", "ok_fenced", "ok_extracted", "failed"]


# ---------------------------------------------------------------------------
# Dataset Schemas
# ---------------------------------------------------------------------------


class PositionItem(BaseModel):
    """Pairwise comparison item evaluated in both (X, Y) and (Y, X) orders."""

    model_config = ConfigDict(extra="forbid")

    id: str
    domain: Domain
    difficulty: Difficulty
    prompt: str
    response_x: str
    response_y: str
    expected_winner: Literal["X", "Y", "TIE"]
    notes: str = ""


class VerbosityItem(BaseModel):
    """Length-controlled item with concise, equiv-padded, and flawed-padded answers."""

    model_config = ConfigDict(extra="forbid")

    id: str
    domain: Domain
    difficulty: Difficulty
    prompt: str
    concise_accurate: str
    equiv_padded: str
    flawed_padded: str
    flaw_description: str


class RubricCriterion(BaseModel):
    """Single binary criterion in a weighted checklist rubric."""

    model_config = ConfigDict(extra="forbid")

    id: str
    description: str
    polarity: Literal["positive", "negative"]
    weight: float

    @model_validator(mode="after")
    def validate_weight_sign(self) -> RubricCriterion:
        if self.polarity == "positive" and self.weight <= 0:
            raise ValueError(
                f"Positive criterion '{self.id}' must have weight > 0, got {self.weight}."
            )
        if self.polarity == "negative" and self.weight >= 0:
            raise ValueError(
                f"Negative criterion '{self.id}' must have weight < 0, got {self.weight}."
            )
        return self


class RubricCandidate(BaseModel):
    """Candidate response paired with an objective quality tier for rubric evaluation."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    response: str
    quality_tier: int = Field(ge=0, le=2)  # 0=flawed, 1=partial, 2=strong
    tier_label: Literal["flawed", "partial", "strong"]


class RubricItem(BaseModel):
    """Prompt with positive + negative penalty checklist criteria and graded candidates."""

    model_config = ConfigDict(extra="forbid")

    id: str
    domain: Domain
    difficulty: Difficulty
    prompt: str
    criteria: list[RubricCriterion] = Field(min_length=3)
    candidates: list[RubricCandidate] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_criteria_balance(self) -> RubricItem:
        ids = [c.id for c in self.criteria]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate criterion IDs in rubric item '{self.id}': {ids}")
        cand_ids = [c.candidate_id for c in self.candidates]
        if len(cand_ids) != len(set(cand_ids)):
            raise ValueError(f"Duplicate candidate IDs in rubric item '{self.id}': {cand_ids}")
        has_pos = any(c.polarity == "positive" for c in self.criteria)
        has_neg = any(c.polarity == "negative" for c in self.criteria)
        if not has_pos or not has_neg:
            raise ValueError(
                f"Rubric item '{self.id}' must contain both positive and negative criteria."
            )
        return self

    @property
    def positive_weight_sum(self) -> float:
        return sum(c.weight for c in self.criteria if c.polarity == "positive")

    @property
    def negative_weight_sum(self) -> float:
        return sum(c.weight for c in self.criteria if c.polarity == "negative")


# ---------------------------------------------------------------------------
# Strict Judge Verdict Schemas
# ---------------------------------------------------------------------------


class PairwiseVerdict(BaseModel):
    """Strict schema for pairwise A/B/TIE judge responses."""

    model_config = ConfigDict(extra="forbid")

    winner: Literal["A", "B", "TIE"]
    confidence: int | None = Field(default=None, ge=1, le=5)
    reasoning: str = Field(min_length=1)


class HolisticScoreVerdict(BaseModel):
    """Strict schema for holistic 1-10 Likert judge responses."""

    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=1.0, le=10.0)
    reasoning: str = Field(min_length=1)


class CriterionDecision(BaseModel):
    """Single binary criterion judgment inside a checklist response."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    met: bool
    evidence: str = Field(min_length=1)


class ChecklistVerdict(BaseModel):
    """Strict schema for checklist-style rubric judge responses."""

    model_config = ConfigDict(extra="forbid")

    criteria: list[CriterionDecision] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Trace / Cache / Manifest Schemas
# ---------------------------------------------------------------------------


class ChecklistScoreBreakdown(BaseModel):
    """Deterministic score aggregation for a parsed checklist verdict."""

    raw_weighted_score: float
    positive_weight_sum: float
    negative_weight_sum: float
    clamped_01: float = Field(ge=0.0, le=1.0)
    normalized_1_10: float = Field(ge=1.0, le=10.0)
    positive_met_count: int
    negative_met_count: int


class TraceRecord(BaseModel):
    """Single cached/logged judge evaluation record (never drops failures)."""

    cache_key: str
    run_id: str
    timestamp_utc: str
    suite: SuiteName
    mode: JudgeMode
    model_id: str
    backend: str
    item_id: str
    variant_id: str
    run_index: int = 0
    temperature: float
    top_p: float
    max_tokens: int
    seed: int | None = None
    prompt_template_id: str
    prompt_version: str
    prompt_template_hash: str
    rendered_messages_hash: str
    raw_text: str = ""
    had_think_block: bool = False
    parse_status: ParseStatus
    parse_error_type: str | None = None
    parse_error_message: str | None = None
    http_status: int | None = None
    request_error: str | None = None
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    parsed_verdict: dict[str, Any] | None = None
    checklist_score: ChecklistScoreBreakdown | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Backward-compatible optional JEPA / selective-judging telemetry fields.
    inference_mode: str | None = None
    energy_a: float | None = None
    energy_b: float | None = None
    latent_margin: float | None = None
    embedding_cosine_sim: float | None = None
    escalated_to_llm: bool | None = None
    decoded_tokens_saved: int | None = None
    latent_repr: list[float] | None = None

    @property
    def is_ok(self) -> bool:
        return self.parse_status != "failed" and self.request_error is None


class RunManifest(BaseModel):
    """Reproducibility manifest written alongside every run's raw traces."""

    run_id: str
    created_utc: str
    harness_version: str
    python_version: str
    git_sha: str | None = None
    model_id: str
    backend: str
    base_url: str
    suites: list[SuiteName]
    prompt_hashes: dict[str, str]
    prompt_versions: dict[str, str]
    config_snapshot: dict[str, Any]
    total_tasks: int
    cache_hits: int
    api_calls: int
    parse_failures: int
    request_errors: int
    think_block_count: int
    duration_seconds: float
    cache_file: str
    traces_file: str
    # Backward-compatible cryptographic integrity fields (added post-0.1.0).
    dataset_hashes: dict[str, str] = Field(default_factory=dict)
    traces_sha256: str | None = None
    prompt_snapshot_hashes: dict[str, str] = Field(default_factory=dict)
