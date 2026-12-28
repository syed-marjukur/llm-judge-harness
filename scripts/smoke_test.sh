#!/usr/bin/env bash
set -euo pipefail

# End-to-end offline smoke test (<5s) using the deterministic mock backend.
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

llm-judge validate-data --data-dir data
llm-judge run --config configs/mock.yaml \
  --cache-dir "${TMP_DIR}/cache" \
  --output-dir "${TMP_DIR}/runs" \
  --quiet
llm-judge analyze --runs-dir "${TMP_DIR}/runs" --output-dir "${TMP_DIR}/reports"
llm-judge report --metrics "${TMP_DIR}/reports/metrics.json" --output "${TMP_DIR}/reports/REPORT.md"

test -f "${TMP_DIR}/reports/metrics.json"
test -f "${TMP_DIR}/reports/REPORT.md"
test -f "${TMP_DIR}/reports/figures/position_bias.png"
test -f "${TMP_DIR}/reports/figures/verbosity_bias.png"
test -f "${TMP_DIR}/reports/figures/rubric_variance.png"
test -f "${TMP_DIR}/reports/figures/cross_judge_correlation.png"

echo "Smoke test passed!"
