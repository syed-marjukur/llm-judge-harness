$ErrorActionPreference = "Stop"

# End-to-end offline smoke test (<5s) using the deterministic mock backend.
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("llm-judge-smoke-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

try {
    $cacheDir = Join-Path $tmp "cache"
    $runsBiased = Join-Path $tmp "runs_biased"
    $reportsBiased = Join-Path $tmp "reports_biased"
    $runsCal = Join-Path $tmp "runs_cal"
    $reportsCal = Join-Path $tmp "reports_cal"

    uv run llm-judge validate-data --data-dir data
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    # 1. Default mock run -> passes verify-manifest, FAILS strict gate (exit 1).
    uv run llm-judge run --config configs/mock.yaml --cache-dir $cacheDir --output-dir $runsBiased --quiet
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $biasedRunDir = (Get-ChildItem -Directory $runsBiased | Select-Object -First 1).FullName
    uv run llm-judge verify-manifest $biasedRunDir --data-dir data
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run llm-judge analyze --runs-dir $runsBiased --output-dir $reportsBiased
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $metricsBiased = Join-Path $reportsBiased "metrics.json"
    $reportBiased = Join-Path $reportsBiased "REPORT.md"
    $gateBiased = Join-Path $reportsBiased "GATE_SUMMARY.md"
    uv run llm-judge report --metrics $metricsBiased --policy configs/policy_default.yaml --output $reportBiased
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $expected = @(
        $metricsBiased,
        $reportBiased,
        (Join-Path $reportsBiased "figures\position_bias.png"),
        (Join-Path $reportsBiased "figures\verbosity_bias.png"),
        (Join-Path $reportsBiased "figures\rubric_variance.png"),
        (Join-Path $reportsBiased "figures\cross_judge_correlation.png"),
        (Join-Path $reportsBiased "figures\compute_vs_reliability.png")
    )
    foreach ($f in $expected) {
        if (-not (Test-Path $f)) {
            throw "Missing expected smoke test artifact: $f"
        }
    }

    uv run llm-judge gate --metrics $metricsBiased --policy configs/policy_default.yaml --output $gateBiased
    if ($LASTEXITCODE -ne 1) {
        throw "Expected biased mock gate to exit 1, got $LASTEXITCODE"
    }

    # 2. Calibrated mock run -> PASSES gate (exit 0).
    $calCfg = Join-Path $tmp "mock_calibrated.yaml"
    @"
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
"@ | Set-Content -Path $calCfg -Encoding UTF8

    uv run llm-judge run --config $calCfg --cache-dir $cacheDir --output-dir $runsCal --quiet
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $calRunDir = (Get-ChildItem -Directory $runsCal | Select-Object -First 1).FullName
    uv run llm-judge verify-manifest $calRunDir --data-dir data
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run llm-judge analyze --runs-dir $runsCal --output-dir $reportsCal
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $metricsCal = Join-Path $reportsCal "metrics.json"
    $gateCal = Join-Path $reportsCal "GATE_SUMMARY.md"
    uv run llm-judge gate --metrics $metricsCal --policy configs/policy_default.yaml --output $gateCal
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "Smoke test passed! Verified integrity, plots, report, failing gate (rc=1), and passing gate (rc=0)." -ForegroundColor Green
}
finally {
    if (Test-Path $tmp) {
        Remove-Item -Recurse -Force $tmp
    }
}
