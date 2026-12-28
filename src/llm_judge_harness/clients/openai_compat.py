"""Async OpenAI-compatible judge client (vLLM, Ollama, LM Studio, OpenRouter)."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import Any

import httpx

from llm_judge_harness.clients.base import JudgeRequest, JudgeResponse

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class OpenAICompatibleClient:
    """Async httpx client targeting OpenAI-compatible /v1/chat/completions endpoints."""

    def __init__(
        self,
        *,
        model_id: str,
        base_url: str,
        api_key: str = "EMPTY",
        max_concurrency: int = 8,
        timeout_seconds: float = 120.0,
        max_retries: int = 4,
        use_json_mode: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.max_retries = max_retries
        self._use_json_mode = use_json_mode
        self._semaphore = asyncio.Semaphore(max_concurrency)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
        )

    def _build_payload(self, request: JudgeRequest, *, include_json_mode: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": request.messages,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
        }
        if request.seed is not None:
            payload["seed"] = request.seed
        if include_json_mode:
            payload["response_format"] = {"type": "json_object"}
        if request.extra_body:
            payload.update(request.extra_body)
        return payload

    async def evaluate(self, request: JudgeRequest) -> JudgeResponse:
        async with self._semaphore:
            t0 = time.perf_counter()
            last_error: str | None = None
            last_status: int | None = None
            json_mode_for_call = self._use_json_mode

            for attempt in range(self.max_retries + 1):
                payload = self._build_payload(request, include_json_mode=json_mode_for_call)
                try:
                    resp = await self._client.post("/chat/completions", json=payload)
                    last_status = resp.status_code

                    # Graceful one-time fallback if a server rejects response_format.
                    if (
                        resp.status_code == 400
                        and json_mode_for_call
                        and "response_format" in resp.text.lower()
                    ):
                        logger.warning(
                            "Endpoint rejected response_format=json_object; "
                            "disabling JSON mode for subsequent calls."
                        )
                        self._use_json_mode = False
                        json_mode_for_call = False
                        continue

                    if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                        backoff = (2**attempt) * 0.5 + random.uniform(0.0, 0.25)
                        last_error = f"HTTP {resp.status_code}: {resp.text[:240]}"
                        await asyncio.sleep(backoff)
                        continue

                    if resp.status_code >= 400:
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        return JudgeResponse(
                            raw_text="",
                            latency_ms=elapsed_ms,
                            http_status=resp.status_code,
                            error=f"HTTP {resp.status_code}: {resp.text[:400]}",
                        )

                    data = resp.json()
                    choices = data.get("choices") or []
                    content = ""
                    if choices and isinstance(choices[0], dict):
                        message = choices[0].get("message") or {}
                        content = message.get("content") or ""
                    usage = data.get("usage") or {}
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return JudgeResponse(
                        raw_text=content,
                        latency_ms=elapsed_ms,
                        http_status=resp.status_code,
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                    )

                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    if attempt < self.max_retries:
                        backoff = (2**attempt) * 0.5 + random.uniform(0.0, 0.25)
                        await asyncio.sleep(backoff)
                        continue

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return JudgeResponse(
                raw_text="",
                latency_ms=elapsed_ms,
                http_status=last_status,
                error=last_error or "Unknown request failure",
            )

    async def aclose(self) -> None:
        await self._client.aclose()
