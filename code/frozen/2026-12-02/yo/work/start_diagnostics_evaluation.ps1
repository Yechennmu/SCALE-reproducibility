param([int]$TrainerId)

$ErrorActionPreference = 'Stop'
$python = 'D:/chenye/medlossless/.venv-medll/Scripts/python.exe'
$results = Join-Path (Split-Path -Parent $PSScriptRoot) 'outputs/masklink-a6-diagnostics'
$runner = Join-Path $PSScriptRoot 'run_diagnostics.py'

foreach ($entry in @(
    @{ Dataset = 'mrnet'; Checkpoint = 'M1/mrnet-calibrator.json' },
    @{ Dataset = 'ct'; Checkpoint = 'C1/ct-calibrator.json' }
)) {
    $filepath = Join-Path $results ('checkpoints/' + $entry.Checkpoint)
    while (-not (Test-Path -LiteralPath $filepath)) {
        $process = Get-Process -Id $TrainerId -ErrorAction SilentlyContinue
        if (-not $process) { throw "Training exited before writing $filepath" }
        Start-Sleep -Seconds 5
    }
    & $python -B -u $runner $entry.Dataset
    if ($LASTEXITCODE -ne 0) { throw "Evaluation for $($entry.Dataset) exited with code $LASTEXITCODE" }
}

