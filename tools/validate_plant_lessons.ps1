param([ValidateRange(1, 8)][int]$Workers = 2)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$previousLocation = Get-Location
try {
    Set-Location -LiteralPath $projectRoot
    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $runDirectory = Join-Path $projectRoot ('saves/validation/plants-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
    New-Item -ItemType Directory -Path $runDirectory | Out-Null
    Write-Host "Fresh islands only: 240 days, 96x96, four seeds, three lesson groups."
    Write-Host "Results and progress: $runDirectory"
    $results = Join-Path $runDirectory 'results.jsonl'
    $progress = Join-Path $runDirectory 'progress.log'
    # Windows PowerShell 5 treats redirected native progress as error records.
    $ErrorActionPreference = 'Continue'
    & python tools/plant_teaching_test.py --days 240 --size 96 --seeds 11 13 29 37 --arms baseline extra_general plants --workers $Workers 2> $progress | Tee-Object -FilePath $results
    $validationExitCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($validationExitCode -ne 0) {
        throw "Validation failed. Keep the partial results and progress log in $runDirectory."
    }
    Write-Host "Finished all 12 islands. Results: $results"
}
finally {
    Set-Location -LiteralPath $previousLocation.Path
}
