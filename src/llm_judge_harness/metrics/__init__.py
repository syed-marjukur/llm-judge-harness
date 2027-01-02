"""Aggregation entrypoint for analyzing one or more saved run directories."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from llm_judge_harness.metrics.latent import compute_cost_summary, compute_latent_metrics
from llm_judge_harness.metrics.position import compute_position_metrics
from llm_judge_harness.metrics.rubric import compute_cross_judge_metrics, compute_rubric_metrics
from llm_judge_harness.metrics.verbosity import compute_verbosity_metrics
from llm_judge_harness.schemas import RunManifest, TraceRecord

_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB]")


def estimate_model_size_b(model_id: str) -> float:
    """Best-effort parameter count heuristic (in billions) for ordering judges."""
    matches = _SIZE_RE.findall(model_id)
    if not matches:
        return 0.0
    # Prefer the largest matching token (e.g., 30 in Qwen3-30B-A3B).
    return max(float(m) for m in matches)


def load_runs(runs_dir: Path) -> dict[str, tuple[RunManifest, list[TraceRecord]]]:
    """Load the latest run per model_id from a directory of run subdirectories."""
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")

    candidates: dict[str, list[tuple[RunManifest, list[TraceRecord]]]] = defaultdict(list)
    for manifest_path in sorted(runs_dir.glob("*/manifest.json")):
        manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        traces_path = manifest_path.parent / "raw_traces.jsonl"
        if not traces_path.exists():
            continue
        traces: list[TraceRecord] = []
        with traces_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    traces.append(TraceRecord.model_validate_json(stripped))
        candidates[manifest.model_id].append((manifest, traces))

    if not candidates:
        raise ValueError(
            f"No valid run directories (manifest.json + raw_traces.jsonl) in {runs_dir}"
        )

    # Keep the latest run per model_id (sorted by created_utc).
    latest: dict[str, tuple[RunManifest, list[TraceRecord]]] = {}
    for model_id, items in candidates.items():
        items.sort(key=lambda pair: pair[0].created_utc)
        latest[model_id] = items[-1]
    return latest


def analyze_runs(runs_dir: Path) -> dict[str, Any]:
    """Compute all suite metrics and cross-judge correlations strictly offline."""
    runs = load_runs(runs_dir)
    ordered_models = sorted(
        runs.keys(),
        key=lambda m: (estimate_model_size_b(m), m),
    )

    models_report: dict[str, Any] = {}
    rubric_traces_by_model: dict[str, list[TraceRecord]] = {}
    for model_id in ordered_models:
        manifest, traces = runs[model_id]
        pos_traces = [t for t in traces if t.suite == "position"]
        verb_traces = [t for t in traces if t.suite == "verbosity"]
        rub_traces = [t for t in traces if t.suite == "rubric"]
        rubric_traces_by_model[model_id] = rub_traces

        models_report[model_id] = {
            "manifest": manifest.model_dump(mode="json"),
            "position": compute_position_metrics(pos_traces) if pos_traces else None,
            "verbosity": compute_verbosity_metrics(verb_traces) if verb_traces else None,
            "rubric": compute_rubric_metrics(rub_traces) if rub_traces else None,
            "latent": compute_latent_metrics(traces),
            "compute": compute_cost_summary(traces),
            "total_records": len(traces),
            "parse_failures": sum(
                1 for t in traces if t.parse_status == "failed" and t.request_error is None
            ),
            "request_errors": sum(1 for t in traces if t.request_error is not None),
            "think_block_count": sum(1 for t in traces if t.had_think_block),
        }

    cross_judge = compute_cross_judge_metrics(rubric_traces_by_model, ordered_models)
    return {
        "model_order": ordered_models,
        "models": models_report,
        "cross_judge": cross_judge,
    }


def save_metrics(metrics: dict[str, Any], output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
