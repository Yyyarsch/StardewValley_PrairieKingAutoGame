param(
    [int[]]$StepTargets,
    [string]$Config,
    [string]$Resume,
    [int]$Episodes,
    [int]$TopCheckpoints,
    [double]$StopDeathlessRate,
    [double]$StopGoalRate,
    [double]$StopPickupRate,
    [double]$StopMaxGoalSeconds,
    [int]$Patience,
    [int]$WarmupRounds,
    [int]$MaxRollbacksPerBest,
    [double]$RegressionGoalDrop,
    [double]$RegressionDeathlessDrop,
    [double]$RegressionLivesIncrease,
    [string]$HoldoutReport,
    [switch]$SkipTests,
    [string]$InitFrom
)

$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonExe = Join-Path $projectRoot 'build\tools\rl-env\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    throw "Training Python interpreter not found at $pythonExe"
}

# Keep defaults, step validation and early-stop decisions in the same Python module.
$pipelineArgs = @()
foreach ($key in $PSBoundParameters.Keys) {
    if ($key -eq 'SkipTests') { continue }
    $option = ($key -creplace '([a-z])([A-Z])', '$1-$2').ToLowerInvariant()
    $pipelineArgs += "--$option"
    foreach ($value in $PSBoundParameters[$key]) {
        $pipelineArgs += [string]$value
    }
}

Push-Location $projectRoot
try {
    if ($Config -and [System.IO.Path]::GetFileNameWithoutExtension($Config) -eq 'residual') {
        if ($SkipTests) { throw 'Residual training requires the complete offline suite.' }
        & $pythonExe -B -c @'
import sys, unittest
sys.path.insert(0, 'src')
suite = unittest.defaultTestLoader.discover('tests', pattern='test_*.py')
result = unittest.TextTestRunner().run(suite)
for case, reason in result.skipped:
    print(case, reason)
sys.exit(0 if result.testsRun and result.wasSuccessful() and not result.skipped else 1)
'@
        if ($LASTEXITCODE -ne 0) { throw 'Offline tests failed or skipped. Residual training did not start.' }
    } elseif (-not $SkipTests) {
        Write-Host '[Pipeline] Running offline unit tests...' -ForegroundColor Cyan
        & $pythonExe -B -m unittest discover -s tests -p 'test_*.py'
        if ($LASTEXITCODE -ne 0) {
            throw "Offline unit tests failed (exit $LASTEXITCODE). Pipeline aborted before training."
        }
    }
    & $pythonExe -B '.\src\prairieking_training\pipeline.py' @pipelineArgs
    if ($LASTEXITCODE -ne 0) { throw "Training pipeline stopped (exit $LASTEXITCODE)." }
} finally {
    Pop-Location
}
