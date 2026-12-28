#!/usr/bin/env bash
set -euo pipefail

# Recompute all metrics, PNG charts, and Markdown report offline from saved runs/.
RUNS_DIR="${1:-runs}"
OUT_DIR="${2:-reports}"

llm-judge analyze --runs-dir "${RUNS_DIR}" --output-dir "${OUT_DIR}"
llm-judge report --metrics "${OUT_DIR}/metrics.json" --output "${OUT_DIR}/REPORT.md"
echo "Reproduced report in ${OUT_DIR}/REPORT.md"
