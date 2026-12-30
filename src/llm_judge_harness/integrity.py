"""Cryptographic SHA-256 integrity verification for run manifests, traces, and snapshots."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from llm_judge_harness.schemas import RunManifest

CheckStatus = Literal["PASS", "FAIL", "SKIP"]

_SUITE_DATASET_FILES: dict[str, str] = {
    "position": "position_bias.jsonl",
    "verbosity": "verbosity_bias.jsonl",
    "rubric": "rubric_consistency.jsonl",
}


def sha256_file(path: Path) -> str:
    """Compute lowercase hex SHA-256 digest of a file streamed in 64 KiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_nonempty_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def compute_dataset_hashes(data_dir: Path, suites: list[str]) -> dict[str, str]:
    """Return SHA-256 hashes for dataset JSONL files used by the selected suites."""
    hashes: dict[str, str] = {}
    for suite in suites:
        filename = _SUITE_DATASET_FILES.get(suite)
        if filename is None:
            continue
        file_path = data_dir / filename
        if file_path.exists():
            hashes[filename] = sha256_file(file_path)
    return dict(sorted(hashes.items()))


def compute_prompt_snapshot_hashes(snapshot_dir: Path) -> dict[str, str]:
    """Return SHA-256 hashes for every YAML file inside a run's prompts_snapshot/."""
    if not snapshot_dir.exists():
        return {}
    hashes = {
        path.name: sha256_file(path)
        for path in sorted(snapshot_dir.glob("*.yaml"))
        if path.is_file()
    }
    return hashes


class ManifestCheck(BaseModel):
    """Single integrity verification check entry."""

    model_config = ConfigDict(extra="forbid")

    name: str
    target: str
    status: CheckStatus
    expected: str | None = None
    actual: str | None = None
    detail: str = ""


class ManifestVerificationResult(BaseModel):
    """Structured result returned by verify_run_manifest."""

    model_config = ConfigDict(extra="forbid")

    run_dir: str
    run_id: str | None = None
    passed: bool
    checks: list[ManifestCheck] = Field(default_factory=list)


def verify_run_manifest(
    run_dir: str | Path,
    data_dir: str | Path | None = None,
    strict: bool = False,
) -> ManifestVerificationResult:
    """Verify manifest schema, traces SHA-256, line count, prompt snapshot, and datasets.

    When strict=True, any SKIP check (e.g., legacy manifest missing hash fields) fails.
    """
    run_path = Path(run_dir)
    manifest_path = run_path / "manifest.json"
    checks: list[ManifestCheck] = []

    if not manifest_path.exists():
        checks.append(
            ManifestCheck(
                name="manifest_exists",
                target=str(manifest_path),
                status="FAIL",
                detail="manifest.json not found in run directory.",
            )
        )
        return ManifestVerificationResult(
            run_dir=str(run_path),
            passed=False,
            checks=checks,
        )

    try:
        manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        checks.append(
            ManifestCheck(
                name="manifest_schema",
                target="manifest.json",
                status="PASS",
                detail=f"Valid RunManifest (run_id={manifest.run_id}).",
            )
        )
    except (ValidationError, ValueError) as exc:
        checks.append(
            ManifestCheck(
                name="manifest_schema",
                target="manifest.json",
                status="FAIL",
                detail=f"Manifest validation failed: {exc}",
            )
        )
        return ManifestVerificationResult(
            run_dir=str(run_path),
            passed=False,
            checks=checks,
        )

    # 1. Verify raw_traces.jsonl existence, line count, and SHA-256.
    traces_path = run_path / "raw_traces.jsonl"
    if not traces_path.exists():
        checks.append(
            ManifestCheck(
                name="traces_exists",
                target="raw_traces.jsonl",
                status="FAIL",
                detail="raw_traces.jsonl not found in run directory.",
            )
        )
    else:
        actual_lines = count_nonempty_lines(traces_path)
        checks.append(
            ManifestCheck(
                name="traces_line_count",
                target="raw_traces.jsonl",
                status="PASS" if actual_lines == manifest.total_tasks else "FAIL",
                expected=str(manifest.total_tasks),
                actual=str(actual_lines),
                detail=(
                    "Line count matches total_tasks."
                    if actual_lines == manifest.total_tasks
                    else f"Expected {manifest.total_tasks} lines, found {actual_lines}."
                ),
            )
        )

        actual_traces_sha = sha256_file(traces_path)
        if manifest.traces_sha256 is None:
            checks.append(
                ManifestCheck(
                    name="traces_sha256",
                    target="raw_traces.jsonl",
                    status="SKIP",
                    actual=actual_traces_sha,
                    detail="Legacy manifest lacks traces_sha256.",
                )
            )
        else:
            ok = actual_traces_sha == manifest.traces_sha256
            checks.append(
                ManifestCheck(
                    name="traces_sha256",
                    target="raw_traces.jsonl",
                    status="PASS" if ok else "FAIL",
                    expected=manifest.traces_sha256,
                    actual=actual_traces_sha,
                    detail="SHA-256 matches manifest."
                    if ok
                    else "raw_traces.jsonl digest mismatch.",
                )
            )

    # 2. Verify prompts_snapshot/*.yaml hashes.
    snapshot_dir = run_path / "prompts_snapshot"
    if not manifest.prompt_snapshot_hashes:
        checks.append(
            ManifestCheck(
                name="prompt_snapshot_hashes",
                target="prompts_snapshot/",
                status="SKIP",
                detail="Legacy manifest lacks prompt_snapshot_hashes.",
            )
        )
    else:
        actual_snap = compute_prompt_snapshot_hashes(snapshot_dir)
        expected_snap = manifest.prompt_snapshot_hashes
        all_names = sorted(set(expected_snap) | set(actual_snap))
        for fname in all_names:
            exp = expected_snap.get(fname)
            act = actual_snap.get(fname)
            if exp is None:
                checks.append(
                    ManifestCheck(
                        name="prompt_snapshot_sha256",
                        target=f"prompts_snapshot/{fname}",
                        status="FAIL",
                        actual=act,
                        detail="Unexpected extra file in prompts_snapshot/.",
                    )
                )
            elif act is None:
                checks.append(
                    ManifestCheck(
                        name="prompt_snapshot_sha256",
                        target=f"prompts_snapshot/{fname}",
                        status="FAIL",
                        expected=exp,
                        detail="Missing expected snapshot file.",
                    )
                )
            else:
                ok = exp == act
                checks.append(
                    ManifestCheck(
                        name="prompt_snapshot_sha256",
                        target=f"prompts_snapshot/{fname}",
                        status="PASS" if ok else "FAIL",
                        expected=exp,
                        actual=act,
                        detail="SHA-256 matches manifest." if ok else "Prompt snapshot tampered.",
                    )
                )

    # 3. Optional dataset hash verification when --data-dir is supplied.
    if data_dir is not None:
        data_path = Path(data_dir)
        if not manifest.dataset_hashes:
            checks.append(
                ManifestCheck(
                    name="dataset_hashes",
                    target=str(data_path),
                    status="SKIP",
                    detail="Legacy manifest lacks dataset_hashes.",
                )
            )
        else:
            for fname, exp in sorted(manifest.dataset_hashes.items()):
                file_path = data_path / fname
                if not file_path.exists():
                    checks.append(
                        ManifestCheck(
                            name="dataset_sha256",
                            target=f"{data_path / fname}",
                            status="FAIL",
                            expected=exp,
                            detail="Dataset file missing.",
                        )
                    )
                else:
                    act = sha256_file(file_path)
                    ok = act == exp
                    checks.append(
                        ManifestCheck(
                            name="dataset_sha256",
                            target=f"{data_path / fname}",
                            status="PASS" if ok else "FAIL",
                            expected=exp,
                            actual=act,
                            detail="SHA-256 matches manifest."
                            if ok
                            else "Dataset digest mismatch.",
                        )
                    )

    if strict:
        passed = all(c.status == "PASS" for c in checks)
    else:
        passed = all(c.status != "FAIL" for c in checks)
    return ManifestVerificationResult(
        run_dir=str(run_path),
        run_id=manifest.run_id,
        passed=passed,
        checks=checks,
    )
