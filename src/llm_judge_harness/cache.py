"""Drive-safe, append-only, content-hashed JSONL response cache."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from llm_judge_harness.prompts import canonical_json, sha256_text
from llm_judge_harness.schemas import TraceRecord

logger = logging.getLogger(__name__)


def build_cache_key(
    *,
    model_id: str,
    backend: str,
    prompt_template_id: str,
    prompt_version: str,
    prompt_template_hash: str,
    rendered_messages_hash: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int | None,
    run_index: int,
    suite: str,
    item_id: str,
    variant_id: str,
    extra_body: dict[str, Any] | None = None,
) -> str:
    """Compute a portable SHA-256 cache key.

    Excludes base_url and api_key so caches remain reusable across restarts/endpoints.
    Includes run_index so repeated rubric runs produce distinct cached evaluations.
    """
    payload = {
        "model_id": model_id,
        "backend": backend,
        "prompt_template_id": prompt_template_id,
        "prompt_version": prompt_version,
        "prompt_template_hash": prompt_template_hash,
        "rendered_messages_hash": rendered_messages_hash,
        "temperature": round(float(temperature), 6),
        "top_p": round(float(top_p), 6),
        "max_tokens": int(max_tokens),
        "seed": seed,
        "run_index": int(run_index),
        "suite": suite,
        "item_id": item_id,
        "variant_id": variant_id,
        "extra_body": extra_body or {},
    }
    return sha256_text(canonical_json(payload))


class JsonlResponseCache:
    """Thread/async-safe append-only JSONL cache resilient to mid-flush disconnects."""

    def __init__(self, cache_file: Path, *, fsync: bool = False) -> None:
        self.cache_file = Path(cache_file)
        self.fsync = fsync
        self._lock = asyncio.Lock()
        self._records: dict[str, TraceRecord] = {}
        self.skipped_corrupt_lines: int = 0
        self.load()

    def load(self) -> None:
        """Load existing valid cache records, warning and skipping truncated/corrupt lines."""
        self._records.clear()
        self.skipped_corrupt_lines = 0
        if not self.cache_file.exists():
            return

        with self.cache_file.open("r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()

        total_lines = len(lines)
        for line_no, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
                record = TraceRecord.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as exc:
                self.skipped_corrupt_lines += 1
                is_trailing = line_no == total_lines
                label = "truncated trailing line" if is_trailing else "corrupt line"
                logger.warning(
                    "Skipping %s in cache %s (line %d/%d): %s",
                    label,
                    self.cache_file,
                    line_no,
                    total_lines,
                    exc,
                )
                continue
            self._records[record.cache_key] = record

    def get(self, cache_key: str, *, retry_failed: bool = False) -> TraceRecord | None:
        record = self._records.get(cache_key)
        if record is None:
            return None
        if retry_failed and not record.is_ok:
            return None
        return record

    def __len__(self) -> int:
        return len(self._records)

    async def put(self, record: TraceRecord) -> None:
        """Append a single record safely under an asyncio.Lock with immediate flush."""
        line = record.model_dump_json() + "\n"
        async with self._lock:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_file.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                if self.fsync:
                    os.fsync(fh.fileno())
            self._records[record.cache_key] = record
