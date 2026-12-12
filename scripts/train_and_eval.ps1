param(
    [int[]]$StepTargets = @(500000),
    [string]$Config = 'real_game',
    [string]$Resume = 'latest',
    [int]$Episodes = 10,
    [int]$TopCheckpoints = 1,
    [double]$StopDeathlessRate = 0.90,
    [double]$StopGoalRate = 1.00,
    [double]$StopPickupRate = 0.85,
    [double]$StopMaxGoalSeconds = 1250.0,
    [switch]$SkipTests,
    [string]$InitFrom = ''
)

# Automated local pipeline: unit tests -> multi-round PPO training -> same-seed promotion & strict early graduation.
$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonExe = Join-Path $projectRoot 'build\tools\rl-env\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw "Training Python interpreter not found at $pythonExe"
}
if ($null -eq $StepTargets -or $StepTargets.Count -lt 1) {
    throw 'Pass at least one target step count in -StepTargets.'
}
$previousTarget = 0
foreach ($target in $StepTargets) {
    if ($target -lt 10000 -or $target -le $previousTarget) {
        throw "-StepTargets must be strictly increasing integers >= 10000 (got: $($StepTargets -join ', '))."
    }
    $previousTarget = $target
}
if ($Episodes -lt 1 -or $Episodes -gt 100) { throw '-Episodes must be between 1 and 100.' }
if ($TopCheckpoints -lt 1 -or $TopCheckpoints -gt 20) { throw '-TopCheckpoints must be between 1 and 20.' }

$configPath = if ($Config -cin @('real_game', 'stage1_clear', 'stage2_deathless', 'stage3_polish')) {
    Join-Path $projectRoot "src\prairieking_training\configs\$Config.json"
} elseif ([System.IO.Path]::IsPathRooted($Config)) {
    $Config
} else {
    Join-Path $projectRoot $Config
}
if (-not (Test-Path -LiteralPath $configPath)) {
    throw "Training config not found: $configPath"
}
$configJson = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
$evalOptions = @()
if ([int]$configJson.n_envs -gt 1) { $evalOptions += '--parallel' }
$outputDir = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $configJson.output))
$runsDir = Join-Path $outputDir 'runs'
$trainLog = Join-Path $outputDir 'train.log'

Push-Location $projectRoot
try {
    if (-not $SkipTests) {
        Write-Host '[Pipeline] Running offline unit tests...' -ForegroundColor Cyan
        & $pythonExe -m unittest discover -s tests
        if ($LASTEXITCODE -ne 0) {
            throw "Offline unit tests failed (exit $LASTEXITCODE). Pipeline aborted before training."
        }
    }

    for ($round = 0; $round -lt $StepTargets.Count; $round++) {
        $target = $StepTargets[$round]
        $roundNumber = $round + 1
        $resumeMode = if ($round -eq 0) { $Resume } else { 'latest' }
        $modelParts = @(if (Test-Path -LiteralPath $outputDir) {
            Get-ChildItem -LiteralPath $outputDir -File |
                Where-Object { $_.Name -match '^(latest|best_model)\.' }
        })
        $latestParts = @($modelParts | Where-Object { $_.Name -match '^latest(?:\.(?:pending|recovery))?\.(?:zip|json)$' })
        if ($resumeMode -eq 'latest' -and $latestParts.Count -eq 0) {
            Write-Host '[Pipeline] No existing latest.zip found; switching Round 1 resume mode to auto.' -ForegroundColor Yellow
            $resumeMode = 'auto'
        }

        $beforeRuns = @()
        if (Test-Path -LiteralPath $runsDir) {
            $beforeRuns = @(Get-ChildItem -LiteralPath $runsDir -Directory | Select-Object -ExpandProperty FullName)
        }

        Write-Host ("[Pipeline] === Round {0}/{1}: training to {2} steps (resume={3}) ===" -f $roundNumber, $StepTargets.Count, $target, $resumeMode) -ForegroundColor Cyan
        $trainArgs = @('--config', $Config, '--resume', $resumeMode, '--timesteps', $target)
        if ($round -eq 0 -and $InitFrom -and $modelParts.Count -eq 0) {
            $trainArgs += @('--init-from', $InitFrom)
        }
        & $pythonExe '.\src\prairieking_training\train.py' @trainArgs
        $trainExit = $LASTEXITCODE
        if ($trainExit -ne 0) {
            throw "Training failed in round $roundNumber (exit $trainExit)."
        }
        if (-not (Test-Path -LiteralPath $trainLog) -or -not (Select-String -LiteralPath $trainLog -Pattern '^\[RL complete\]' -Quiet)) {
            Write-Host "[Pipeline] Training stopped before target completion (user Ctrl+C or guard). Exiting cleanly without evaluation." -ForegroundColor Yellow
            exit 0
        }

        $candidateRun = $null
        if (Test-Path -LiteralPath $runsDir) {
            $newRuns = @(Get-ChildItem -LiteralPath $runsDir -Directory | Where-Object { $beforeRuns -notcontains $_.FullName } | Sort-Object Name)
            if ($newRuns.Count -gt 0) {
                $candidateRun = $newRuns[-1]
            }
        }

        $checkpoints = @()
        if ($null -ne $candidateRun) {
            $allSteps = @(
                Get-ChildItem -LiteralPath $candidateRun.FullName -Filter 'step_*.zip' -File |
                    Sort-Object { [int]($_.BaseName -replace '^step_', '') }
            )
            if ($allSteps.Count -gt $TopCheckpoints) {
                $checkpoints = @($allSteps | Select-Object -Last $TopCheckpoints | Select-Object -ExpandProperty FullName)
            } else {
                $checkpoints = @($allSteps | Select-Object -ExpandProperty FullName)
            }
        }
        if ($checkpoints.Count -eq 0) {
            $alreadyComplete = Select-String -LiteralPath $trainLog -Pattern '^\[RL complete\] checkpoint already at \d+ steps; target=\d+; checkpoint=(.+)$' |
                Select-Object -Last 1
            $checkpoint = if ($alreadyComplete) {
                $alreadyComplete.Matches[0].Groups[1].Value
            } else {
                Join-Path $outputDir 'latest.zip'
            }
            if (-not (Test-Path -LiteralPath $checkpoint -PathType Leaf)) {
                throw "No checkpoint found to evaluate after round ${roundNumber}: $checkpoint"
            }
            $checkpoints = @($checkpoint)
        }

        Write-Host ("[Pipeline] === Round {0}/{1}: evaluating {2} checkpoint(s) across {3} fixed seeds ===" -f $roundNumber, $StepTargets.Count, $checkpoints.Count, $Episodes) -ForegroundColor Cyan
        $evalLines = New-Object System.Collections.Generic.List[string]
        & $pythonExe '.\src\prairieking_training\evaluate.py' @checkpoints --episodes $Episodes --promote @evalOptions | ForEach-Object {
            $line = [string]$_
            Write-Host $line
            $evalLines.Add($line)
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Evaluation failed in round $roundNumber (exit $LASTEXITCODE)."
        }

        $jsonStart = -1
        $jsonEnd = -1
        for ($i = 0; $i -lt $evalLines.Count; $i++) {
            if ($evalLines[$i] -eq '{') { $jsonStart = $i }
            if ($evalLines[$i] -eq '}') { $jsonEnd = $i }
        }
        if ($jsonStart -lt 0 -or $jsonEnd -le $jsonStart) {
            throw 'Could not locate trailing JSON report in evaluate.py output.'
        }
        $jsonText = ($evalLines.GetRange($jsonStart, $jsonEnd - $jsonStart + 1)) -join [Environment]::NewLine
        $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
        $roundReportPath = Join-Path $outputDir ("eval_{0}_round{1}_{2}.json" -f $stamp, $roundNumber, $target)
        $latestReportPath = Join-Path $projectRoot 'eval_latest.json'
        Set-Content -LiteralPath $roundReportPath -Value $jsonText -Encoding UTF8
        Set-Content -LiteralPath $latestReportPath -Value $jsonText -Encoding UTF8

        $report = $jsonText | ConvertFrom-Json
        $promoStatus = $report.promotion.status
        $activeMetrics = $null
        if ($promoStatus -eq 'promoted') {
            $promotedPath = $report.promotion.candidate
            $matched = @($report.checkpoints | Where-Object { $_.checkpoint -eq $promotedPath })
            if ($matched.Count -gt 0) { $activeMetrics = $matched[0].metrics }
        } elseif ($report.reference.checkpoint -ne 'balanced_rules' -and
                  $report.reference.checkpoint -ne $report.curriculum_reference.checkpoint) {
            $activeMetrics = $report.reference.metrics
        }

        Write-Host ("[Pipeline] Round {0} report saved to {1} (also copied to eval_latest.json). Promotion={2}" -f $roundNumber, $roundReportPath, $promoStatus) -ForegroundColor Green
        if ($null -ne $activeMetrics) {
            $deathless = [double]$activeMetrics.deathless_pre_final_boss_rate
            $goalRate = [double]$activeMetrics.pre_final_boss_rate
            $pickupRate = if ($null -ne $activeMetrics.item_pickup_rate) { [double]$activeMetrics.item_pickup_rate } else { 0.0 }
            $goalSeconds = if ($null -ne $activeMetrics.mean_goal_seconds) { [double]$activeMetrics.mean_goal_seconds } else { [double]::PositiveInfinity }
            Write-Host ("[Pipeline] Best promoted metrics: deathless={0:P1}, goal={1:P1}, pickup={2:P1}, mean_goal_seconds={3:F1}s, mean_lives_lost={4:F2}" -f $deathless, $goalRate, $pickupRate, $goalSeconds, [double]$activeMetrics.mean_lives_lost) -ForegroundColor Cyan

            if ($deathless -ge $StopDeathlessRate -and $goalRate -ge $StopGoalRate -and $pickupRate -ge $StopPickupRate -and $goalSeconds -le $StopMaxGoalSeconds) {
                Write-Host ("[Pipeline] STRICT EARLY GRADUATION MET! (deathless>={0:P0}, goal>={1:P0}, pickup>={2:P0}, seconds<={3}s). Stopping remaining rounds." -f $StopDeathlessRate, $StopGoalRate, $StopPickupRate, $StopMaxGoalSeconds) -ForegroundColor Green
                break
            }
        }
    }
    Write-Host '[Pipeline] All scheduled rounds finished cleanly.' -ForegroundColor Green
} finally {
    Pop-Location
}
