"""Tests for OpenAICompatibleClient (respx-mocked) and deterministic MockJudgeClient."""

from __future__ import annotations

import json

import httpx
import respx

from llm_judge_harness.clients import JudgeRequest, MockJudgeClient, OpenAICompatibleClient
from llm_judge_harness.config import MockBehaviorConfig


def _sample_req(**overrides) -> JudgeRequest:
    base = dict(
        cache_key="k_test",
        messages=[{"role": "user", "content": "hi"}],
        mode="pairwise",
        temperature=0.0,
        top_p=1.0,
        max_tokens=1024,
        seed=42,
    )
    base.update(overrides)
    return JudgeRequest(**base)


@respx.mock
async def test_openai_compat_retries_429_and_passes_extra_body() -> None:
    route = respx.post("http://localhost:8000/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(429, text="rate limited"),
            httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": '{"winner": "A", "reasoning": "ok"}'}}
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 12},
                },
            ),
        ]
    )
    client = OpenAICompatibleClient(
        model_id="Qwen/Qwen3-30B-A3B-Instruct-2507",
        base_url="http://localhost:8000/v1",
        max_retries=2,
    )
    try:
        req = _sample_req(extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        resp = await client.evaluate(req)
    finally:
        await client.aclose()

    assert route.call_count == 2
    sent = json.loads(route.calls[1].request.content)
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["response_format"] == {"type": "json_object"}
    assert resp.error is None
    assert resp.completion_tokens == 12


@respx.mock
async def test_openai_compat_json_mode_400_fallback() -> None:
    route = respx.post("http://localhost:8000/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(400, text="response_format is not supported"),
            httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"winner": "B", "reasoning": "ok"}'}}]},
            ),
        ]
    )
    client = OpenAICompatibleClient(
        model_id="local-model",
        base_url="http://localhost:8000/v1",
        max_retries=1,
    )
    try:
        resp = await client.evaluate(_sample_req())
    finally:
        await client.aclose()

    assert route.call_count == 2
    second_payload = json.loads(route.calls[1].request.content)
    assert "response_format" not in second_payload
    assert resp.error is None
    assert "B" in resp.raw_text


async def test_mock_judge_is_deterministic() -> None:
    cfg = MockBehaviorConfig(first_position_skew=0.70, think_block_rate=0.5)
    c1 = MockJudgeClient(behavior=cfg, seed=123)
    c2 = MockJudgeClient(behavior=cfg, seed=123)
    req = _sample_req(debug_meta={"suite": "position", "true_slot": "TIE"})
    r1 = await c1.evaluate(req)
    r2 = await c2.evaluate(req)
    assert r1.raw_text == r2.raw_text
