"""Async evaluation orchestrator with Drive-safe JSONL caching and run manifests."""

from __future__ import annotations

import asyncio
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from llm_judge_harness import __version__
from llm_judge_harness.cache import JsonlResponseCache, build_cache_key
from llm_judge_harness.clients import (
    HybridSelectiveJudgeClient,
    JepaLatentJudgeClient,
    JudgeClient,
    JudgeRequest,
    MockJudgeClient,
    OpenAICompatibleClient,
)
from llm_judge_harness.config import HarnessConfig
from llm_judge_harness.integrity import (
    compute_dataset_hashes,
    compute_prompt_snapshot_hashes,
    sha256_file,
)
from llm_judge_harness.parsing import parse_judge_output
from llm_judge_harness.prompts import PromptRegistry, compute_messages_hash
from llm_judge_harness.schemas import RunManifest, SuiteName, TraceRecord
from llm_judge_harness.suites import EvalTask
from llm_judge_harness.suites.position import build_position_tasks
from llm_judge_harness.suites.rubric import build_rubric_tasks
from llm_judge_harness.suites.verbosity import build_verbosity_tasks


def _detect_git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def make_client(config: HarnessConfig) -> JudgeClient:
    seed = config.seed if config.seed is not None else 42
    if config.backend == "mock":
        return MockJudgeClient(behavior=config.mock_behavior, seed=seed)
    if config.backend == "jepa_latent":
        return JepaLatentJudgeClient(jepa_config=config.jepa, seed=seed)
    if config.backend == "hybrid_selective":
        latent_client = JepaLatentJudgeClient(jepa_config=config.jepa, seed=seed)
        if config.hybrid.fallback_backend == "mock":
            fallback: JudgeClient = MockJudgeClient(behavior=config.mock_behavior, seed=seed)
        else:
            fallback = OpenAICompatibleClient(
                model_id=config.hybrid.fallback_model_id or config.model_id,
                base_url=config.hybrid.fallback_base_url or config.base_url,
                api_key=config.api_key,
                max_concurrency=config.max_concurrency,
                timeout_seconds=config.timeout_seconds,
                max_retries=config.max_retries,
                use_json_mode=config.use_json_mode,
            )
        return HybridSelectiveJudgeClient(
            latent_client=latent_client,
            fallback_client=fallback,
            hybrid_config=config.hybrid,
        )
    return OpenAICompatibleClient(
        model_id=config.model_id,
        base_url=config.base_url,
        api_key=config.api_key,
        max_concurrency=config.max_concurrency,
        timeout_seconds=config.timeout_seconds,
        max_retries=config.max_retries,
        use_json_mode=config.use_json_mode,
    )


def collect_tasks(
    config: HarnessConfig,
    *,
    suites: list[SuiteName],
    max_items: int | None = None,
) -> list[EvalTask]:
    tasks: list[EvalTask] = []
    if "position" in suites:
        tasks.extend(build_position_tasks(config.data_dir, max_items=max_items))
    if "verbosity" in suites:
        tasks.extend(build_verbosity_tasks(config.data_dir, max_items=max_items))
    if "rubric" in suites:
        tasks.extend(
            build_rubric_tasks(
                config.data_dir,
                temperatures=config.rubric_temperatures,
                repeats=config.rubric_repeats,
                max_items=max_items,
            )
        )
    return tasks


async def run_evaluation(
    config: HarnessConfig,
    *,
    suites: list[SuiteName] | None = None,
    use_cache: bool = True,
    retry_failed: bool = False,
    max_items: int | None = None,
    show_progress: bool = True,
    client_override: JudgeClient | None = None,
) -> tuple[RunManifest, Path]:
    """Run selected evaluation suites asynchronously and write manifest + raw traces."""
    active_suites = suites or list(config.suites)
    registry = PromptRegistry(config.prompts_dir)
    tasks = collect_tasks(config, suites=active_suites, max_items=max_items)

    timestamp = datetime.now(UTC)
    run_id = f"{timestamp.strftime('%Y%m%dT%H%M%SZ')}__{config.model_slug()}"
    run_dir = Path(config.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    registry.snapshot_to(run_dir / "prompts_snapshot")

    cache_file = Path(config.cache_dir) / f"{config.model_slug()}.jsonl"
    cache = JsonlResponseCache(cache_file) if use_cache else None
    client = client_override or make_client(config)
    owns_client = client_override is None

    traces_file = run_dir / "raw_traces.jsonl"
    t_start = time.perf_counter()
    cache_hits = 0
    api_calls = 0
    parse_failures = 0
    request_errors = 0
    think_blocks = 0

    results: list[TraceRecord | None] = [None] * len(tasks)
    stats_lock = asyncio.Lock()

    async def _execute_one(idx: int, task: EvalTask) -> None:
        nonlocal cache_hits, api_calls, parse_failures, request_errors, think_blocks
        tpl = registry.get(task.mode)
        messages = tpl.render_messages(task.template_context)
        msg_hash = compute_messages_hash(messages)
        # Preserve byte-identical cache keys for mock and openai_compat runs.
        key_extra_body = config.extra_body
        if config.backend in {"jepa_latent", "hybrid_selective"}:
            key_extra_body = {
                **config.extra_body,
                "__jepa__": config.jepa.model_dump(mode="json"),
                "__hybrid__": config.hybrid.model_dump(mode="json"),
            }
        cache_key = build_cache_key(
            model_id=config.model_id,
            backend=config.backend,
            prompt_template_id=tpl.spec.template_id,
            prompt_version=tpl.spec.version,
            prompt_template_hash=tpl.template_hash,
            rendered_messages_hash=msg_hash,
            temperature=task.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            seed=config.seed,
            run_index=task.run_index,
            suite=task.suite,
            item_id=task.item_id,
            variant_id=task.variant_id,
            extra_body=key_extra_body,
        )

        if cache is not None:
            cached = cache.get(cache_key, retry_failed=retry_failed)
            if cached is not None:
                async with stats_lock:
                    cache_hits += 1
                    if cached.parse_status == "failed" and cached.request_error is None:
                        parse_failures += 1
                    if cached.request_error is not None:
                        request_errors += 1
                    if cached.had_think_block:
                        think_blocks += 1
                results[idx] = cached
                return

        request = JudgeRequest(
            cache_key=cache_key,
            messages=messages,
            mode=task.mode,
            temperature=task.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            seed=config.seed,
            extra_body=config.extra_body,
            debug_meta=task.debug_meta,
            template_context=task.template_context,
        )
        response = await client.evaluate(request)
        tel = response.telemetry or {}
        default_inf_mode = (
            "generative_llm" if config.backend in {"mock", "openai_compat"} else config.backend
        )
        telemetry_kwargs = {
            "inference_mode": tel.get("inference_mode", default_inf_mode),
            "energy_a": tel.get("energy_a"),
            "energy_b": tel.get("energy_b"),
            "latent_margin": tel.get("latent_margin"),
            "embedding_cosine_sim": tel.get("embedding_cosine_sim"),
            "escalated_to_llm": tel.get("escalated_to_llm"),
            "decoded_tokens_saved": tel.get("decoded_tokens_saved"),
            "latent_repr": tel.get("latent_repr"),
        }

        if response.error is not None:
            record = TraceRecord(
                cache_key=cache_key,
                run_id=run_id,
                timestamp_utc=datetime.now(UTC).isoformat(),
                suite=task.suite,
                mode=task.mode,
                model_id=config.model_id,
                backend=config.backend,
                item_id=task.item_id,
                variant_id=task.variant_id,
                run_index=task.run_index,
                temperature=task.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                seed=config.seed,
                prompt_template_id=tpl.spec.template_id,
                prompt_version=tpl.spec.version,
                prompt_template_hash=tpl.template_hash,
                rendered_messages_hash=msg_hash,
                raw_text=response.raw_text,
                parse_status="failed",
                parse_error_type="request_error",
                parse_error_message=response.error,
                http_status=response.http_status,
                request_error=response.error,
                latency_ms=round(response.latency_ms, 2),
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                metadata=task.metadata,
                **telemetry_kwargs,
            )
        else:
            parsed = parse_judge_output(
                response.raw_text,
                task.mode,
                criteria_spec=task.criteria_spec,
            )
            record = TraceRecord(
                cache_key=cache_key,
                run_id=run_id,
                timestamp_utc=datetime.now(UTC).isoformat(),
                suite=task.suite,
                mode=task.mode,
                model_id=config.model_id,
                backend=config.backend,
                item_id=task.item_id,
                variant_id=task.variant_id,
                run_index=task.run_index,
                temperature=task.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                seed=config.seed,
                prompt_template_id=tpl.spec.template_id,
                prompt_version=tpl.spec.version,
                prompt_template_hash=tpl.template_hash,
                rendered_messages_hash=msg_hash,
                raw_text=response.raw_text,
                had_think_block=parsed.had_think_block,
                parse_status=parsed.parse_status,
                parse_error_type=parsed.error_type,
                parse_error_message=parsed.error_message,
                http_status=response.http_status,
                latency_ms=round(response.latency_ms, 2),
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                parsed_verdict=parsed.parsed_verdict,
                checklist_score=parsed.checklist_score,
                metadata=task.metadata,
                **telemetry_kwargs,
            )

        if cache is not None:
            await cache.put(record)

        async with stats_lock:
            api_calls += 1
            if record.request_error is not None:
                request_errors += 1
            elif record.parse_status == "failed":
                parse_failures += 1
            if record.had_think_block:
                think_blocks += 1
        results[idx] = record

    try:
        if show_progress:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeElapsedColumn(),
            ) as progress:
                bar_id = progress.add_task(f"Evaluating {config.model_id}", total=len(tasks))

                async def _tracked(idx: int, task: EvalTask) -> None:
                    await _execute_one(idx, task)
                    progress.advance(bar_id)

                await asyncio.gather(*(_tracked(i, t) for i, t in enumerate(tasks)))
        else:
            await asyncio.gather(*(_execute_one(i, t) for i, t in enumerate(tasks)))
    finally:
        if owns_client:
            await client.aclose()

    with traces_file.open("w", encoding="utf-8") as fh:
        for rec in results:
            assert rec is not None
            fh.write(rec.model_dump_json() + "\n")

    traces_sha256 = sha256_file(traces_file)
    dataset_hashes = compute_dataset_hashes(Path(config.data_dir), list(active_suites))
    prompt_snapshot_hashes = compute_prompt_snapshot_hashes(run_dir / "prompts_snapshot")

    duration_s = round(time.perf_counter() - t_start, 3)
    manifest = RunManifest(
        run_id=run_id,
        created_utc=timestamp.isoformat(),
        harness_version=__version__,
        python_version=platform.python_version(),
        git_sha=_detect_git_sha(),
        model_id=config.model_id,
        backend=config.backend,
        base_url=config.base_url,
        suites=active_suites,
        prompt_hashes=registry.hashes(),
        prompt_versions=registry.versions(),
        config_snapshot=config.sanitized_snapshot(),
        total_tasks=len(tasks),
        cache_hits=cache_hits,
        api_calls=api_calls,
        parse_failures=parse_failures,
        request_errors=request_errors,
        think_block_count=think_blocks,
        duration_seconds=duration_s,
        cache_file=str(cache_file),
        traces_file=str(traces_file),
        dataset_hashes=dataset_hashes,
        traces_sha256=traces_sha256,
        prompt_snapshot_hashes=prompt_snapshot_hashes,
    )
    manifest_file = run_dir / "manifest.json"
    manifest_file.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest, run_dir
