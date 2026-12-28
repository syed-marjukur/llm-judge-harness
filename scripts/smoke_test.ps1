$ErrorActionPreference = "Stop"

# End-to-end offline smoke test (<5s) using the deterministic mock backend.
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("llm-judge-smoke-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null

try {
    $cacheDir = Join-Path $tmp "cache"
    $runsDir = Join-Path $tmp "runs"
    $reportsDir = Join-Path $tmp "reports"
    $metricsPath = Join-Path $reportsDir "metrics.json"
    $reportPath = Join-Path $reportsDir "REPORT.md"

    uv run llm-judge validate-data --data-dir data
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run llm-judge run --config configs/mock.yaml --cache-dir $cacheDir --output-dir $runsDir --quiet
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run llm-judge analyze --runs-dir $runsDir --output-dir $reportsDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run llm-judge report --metrics $metricsPath --output $reportPath
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $expected = @(
        $metricsPath,
        $reportPath,
        (Join-Path $reportsDir "figures\position_bias.png"),
        (Join-Path $reportsDir "figures\verbosity_bias.png"),
        (Join-Path $reportsDir "figures\rubric_variance.png"),
        (Join-Path $reportsDir "figures\cross_judge_correlation.png")
    )
    foreach ($f in $expected) {
        if (-not (Test-Path $f)) {
            throw "Missing expected smoke test artifact: $f"
        }
    }
    Write-Host "Smoke test passed! Verified all metrics, plots, and REPORT.md." -ForegroundColor Green
}
finally {
    if (Test-Path $tmp) {
        Remove-Item -Recurse -Force $tmp
    }
}
