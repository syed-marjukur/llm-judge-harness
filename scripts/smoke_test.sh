#!/usr/bin/env bash
set -euo pipefail

# End-to-end offline smoke test (<5s) using the deterministic mock backend.
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

llm-judge validate-data --data-dir data

# 1. Default mock run (intentionally biased / 3% parse fail) -> must pass verify-manifest, FAIL gate.
llm-judge run --config configs/mock.yaml \
  --cache-dir "${TMP_DIR}/cache" \
  --output-dir "${TMP_DIR}/runs_biased" \
  --quiet
RUN_DIR="$(find "${TMP_DIR}/runs_biased" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
llm-judge verify-manifest "${RUN_DIR}" --data-dir data
llm-judge analyze --runs-dir "${TMP_DIR}/runs_biased" --output-dir "${TMP_DIR}/reports_biased"
llm-judge report \
  --metrics "${TMP_DIR}/reports_biased/metrics.json" \
  --policy configs/policy_default.yaml \
  --output "${TMP_DIR}/reports_biased/REPORT.md"

test -f "${TMP_DIR}/reports_biased/metrics.json"
test -f "${TMP_DIR}/reports_biased/REPORT.md"
test -f "${TMP_DIR}/reports_biased/figures/position_bias.png"
test -f "${TMP_DIR}/reports_biased/figures/verbosity_bias.png"
test -f "${TMP_DIR}/reports_biased/figures/rubric_variance.png"
test -f "${TMP_DIR}/reports_biased/figures/cross_judge_correlation.png"
test -f "${TMP_DIR}/reports_biased/figures/compute_vs_reliability.png"

set +e
llm-judge gate \
  --metrics "${TMP_DIR}/reports_biased/metrics.json" \
  --policy configs/policy_default.yaml \
  --output "${TMP_DIR}/reports_biased/GATE_SUMMARY.md"
BIAS_GATE_RC=$?
set -e
if [ "${BIAS_GATE_RC}" -ne 1 ]; then
  echo "Expected biased mock gate to exit 1, got ${BIAS_GATE_RC}" >&2
  exit 1
fi

# 2. Calibrated mock run -> must PASS gate with exit code 0.
cat > "${TMP_DIR}/mock_calibrated.yaml" <<'EOF'
backend: mock
model_id: mock-judge-calibrated
cache_dir: cache
output_dir: runs
prompts_dir: prompts
data_dir: data
seed: 42
mock_behavior:
  first_position_skew: 0.50
  verbosity_bias: 0.0
  accuracy: 1.0
  noise_sigma_t0: 0.0
  noise_sigma_t03: 0.25
  checklist_noise_scale: 0.0
  parse_failure_rate: 0.0
  think_block_rate: 0.0
EOF

llm-judge run --config "${TMP_DIR}/mock_calibrated.yaml" \
  --cache-dir "${TMP_DIR}/cache" \
  --output-dir "${TMP_DIR}/runs_cal" \
  --quiet
CAL_RUN_DIR="$(find "${TMP_DIR}/runs_cal" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
llm-judge verify-manifest "${CAL_RUN_DIR}" --data-dir data
llm-judge analyze --runs-dir "${TMP_DIR}/runs_cal" --output-dir "${TMP_DIR}/reports_cal"
llm-judge gate \
  --metrics "${TMP_DIR}/reports_cal/metrics.json" \
  --policy configs/policy_default.yaml \
  --output "${TMP_DIR}/reports_cal/GATE_SUMMARY.md"

echo "Smoke test passed! Verified integrity, plots, report, failing gate (rc=1), and passing gate (rc=0)."
