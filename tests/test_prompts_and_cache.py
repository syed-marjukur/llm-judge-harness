"""Tests for versioned prompt templates, SHA-256 hashing, and Drive-safe JSONL cache."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import jinja2
import pytest

from llm_judge_harness.cache import JsonlResponseCache, build_cache_key
from llm_judge_harness.prompts import PromptRegistry
from llm_judge_harness.schemas import TraceRecord

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def _make_record(key: str, *, parse_status: str = "ok_strict", run_index: int = 0) -> TraceRecord:
    return TraceRecord(
        cache_key=key,
        run_id="r1",
        timestamp_utc="2026-12-28T00:00:00+00:00",
        suite="rubric",
        mode="holistic",
        model_id="mock",
        backend="mock",
        item_id="item_1",
        variant_id=f"holistic_T0p0_r{run_index}",
        run_index=run_index,
        temperature=0.0,
        top_p=1.0,
        max_tokens=1024,
        seed=42,
        prompt_template_id="holistic_likert_judge",
        prompt_version="1.0.0",
        prompt_template_hash="abc",
        rendered_messages_hash="def",
        raw_text='{"score": 8, "reasoning": "good"}',
        parse_status=parse_status,  # type: ignore[arg-type]
        parsed_verdict={"score": 8.0, "reasoning": "good"} if parse_status != "failed" else None,
    )


def test_prompt_registry_strict_undefined_and_hashes(tmp_path: Path) -> None:
    reg = PromptRegistry(PROMPTS_DIR)
    hashes = reg.hashes()
    assert set(hashes.keys()) == {"pairwise", "holistic", "checklist"}
    assert all(len(h) == 64 for h in hashes.values())

    tpl = reg.get("pairwise")
    with pytest.raises(jinja2.UndefinedError):
        tpl.render_messages({"prompt": "hi"})  # missing response_a/response_b

    snap = tmp_path / "prompts_snapshot"
    reg.snapshot_to(snap)
    assert (snap / "pairwise_v1.yaml").exists()
    assert (snap / "holistic_likert_v1.yaml").exists()
    assert (snap / "checklist_rubric_v1.yaml").exists()


def test_cache_key_isolates_run_index_and_extra_body() -> None:
    base = dict(
        model_id="Qwen/Qwen3-30B-A3B-Instruct-2507",
        backend="openai_compat",
        prompt_template_id="holistic_likert_judge",
        prompt_version="1.0.0",
        prompt_template_hash="a" * 64,
        rendered_messages_hash="b" * 64,
        temperature=0.0,
        top_p=1.0,
        max_tokens=1024,
        seed=42,
        suite="rubric",
        item_id="rub_01__c_strong",
        variant_id="holistic_T0p0",
    )
    k0 = build_cache_key(**base, run_index=0, extra_body={})
    k1 = build_cache_key(**base, run_index=1, extra_body={})
    k_think_off = build_cache_key(
        **base,
        run_index=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    assert k0 != k1
    assert k0 != k_think_off


async def test_cache_concurrent_appends_and_truncated_line_recovery(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cache_path = tmp_path / "drive_cache.jsonl"
    cache = JsonlResponseCache(cache_path)

    async def _write(i: int) -> None:
        rec = _make_record(f"key_{i}", run_index=i % 3)
        await cache.put(rec)

    await asyncio.gather(*(_write(i) for i in range(40)))
    assert len(cache) == 40

    # Simulate a Colab runtime disconnect mid-flush leaving a truncated trailing line.
    with cache_path.open("a", encoding="utf-8") as fh:
        fh.write('{"cache_key": "key_corrupt", "run_id": "trun')

    with caplog.at_level(logging.WARNING):
        reloaded = JsonlResponseCache(cache_path)

    assert len(reloaded) == 40
    assert reloaded.skipped_corrupt_lines == 1
    assert "truncated trailing line" in caplog.text


async def test_cache_retry_failed_behavior(tmp_path: Path) -> None:
    cache_path = tmp_path / "retry.jsonl"
    cache = JsonlResponseCache(cache_path)
    await cache.put(_make_record("ok_key", parse_status="ok_strict"))
    await cache.put(_make_record("fail_key", parse_status="failed"))

    assert cache.get("ok_key", retry_failed=True) is not None
    assert cache.get("fail_key", retry_failed=False) is not None
    assert cache.get("fail_key", retry_failed=True) is None
