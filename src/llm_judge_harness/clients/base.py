"""Abstract protocol and request/response types for unified judge backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class JudgeRequest:
    """Normalized request passed to any judge backend."""

    cache_key: str
    messages: list[dict[str, str]]
    mode: str
    temperature: float
    top_p: float
    max_tokens: int
    seed: int | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    debug_meta: dict[str, Any] = field(default_factory=dict)
    template_context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JudgeResponse:
    """Normalized response returned by any judge backend."""

    raw_text: str
    latency_ms: float
    http_status: int | None = 200
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)


class JudgeClient(Protocol):
    """Protocol implemented by OpenAI-compatible and mock judge clients."""

    async def evaluate(self, request: JudgeRequest) -> JudgeResponse: ...

    async def aclose(self) -> None: ...
