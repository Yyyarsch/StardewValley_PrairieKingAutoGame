param(
    [string]$GamePath = $env:STARDEW_GAME_PATH,
    [string]$SmapiPath,
    [ValidateSet('ReadOnly', 'Training')][string]$Target = 'ReadOnly'
)

# Compile only. Does not install a mod, launch the game, or run a test.
$ErrorActionPreference = 'Stop'
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$toolRoot = Join-Path $projectRoot 'build\tools'
$assemblyName = if ($Target -eq 'Training') { 'PrairieKingTraining' } else { 'PrairieKingStateBridge' }
$outputName = if ($Target -eq 'Training') { 'training-release' } else { 'release' }
$objectName = if ($Target -eq 'Training') { 'training-obj' } else { 'obj' }
if ([string]::IsNullOrWhiteSpace($GamePath)) {
    throw 'Pass -GamePath with your Stardew Valley installation directory.'
}
if ([string]::IsNullOrWhiteSpace($SmapiPath)) {
    $SmapiPath = Join-Path $toolRoot 'smapi-reference'
}
$sdk = Get-ChildItem -LiteralPath $toolRoot -Directory |
    Where-Object { $_.Name -match '^dotnet-\d+\.\d+\.\d+$' -and (Test-Path -LiteralPath (Join-Path $_.FullName 'dotnet.exe')) } |
    Sort-Object { [version]($_.Name -replace '^dotnet-', '') } -Descending |
    Select-Object -First 1
if ($null -eq $sdk) { throw 'No project-local SDK was found in build/tools.' }
$settings = @{
    DOTNET_ROOT = $sdk.FullName
    DOTNET_CLI_HOME = (Join-Path $toolRoot 'sdk-home')
    DOTNET_CLI_TELEMETRY_OPTOUT = '1'
    DOTNET_SKIP_FIRST_TIME_EXPERIENCE = '1'
    DOTNET_GENERATE_ASPNET_CERTIFICATE = 'false'
    DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE = 'true'
    DOTNET_MULTILEVEL_LOOKUP = '0'
    NUGET_PACKAGES = (Join-Path $toolRoot 'nuget-packages')
    NUGET_HTTP_CACHE_PATH = (Join-Path $toolRoot 'nuget-http-cache')
    NUGET_PLUGINS_CACHE_PATH = (Join-Path $toolRoot 'nuget-plugins')
    TEMP = (Join-Path $toolRoot 'temp')
    TMP = (Join-Path $toolRoot 'temp')
}
$previous = @{}
try {
    foreach ($name in $settings.Keys) {
        $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
        [Environment]::SetEnvironmentVariable($name, $settings[$name], 'Process')
    }
    foreach ($folder in @('sdk-home', 'nuget-packages', 'nuget-http-cache', 'nuget-plugins', 'temp')) {
        New-Item -ItemType Directory -Path (Join-Path $toolRoot $folder) -Force | Out-Null
    }
    $config = Join-Path $toolRoot 'NuGet.Config'
    if (-not (Test-Path -LiteralPath $config)) {
        Set-Content -LiteralPath $config -Encoding utf8 -Value '<configuration><packageSources><clear/><add key="nuget.org" value="https://api.nuget.org/v3/index.json" /></packageSources></configuration>'
    }
    & (Join-Path $sdk.FullName 'dotnet.exe') build (Join-Path $projectRoot "bridge\$assemblyName\$assemblyName.csproj") `
        --configuration Release --output (Join-Path $projectRoot "build\bridge\$outputName") `
        "-p:GamePath=$GamePath" "-p:SmapiPath=$SmapiPath" `
        ("-p:BaseIntermediateOutputPath=" + (Join-Path $projectRoot "build\bridge\$objectName") + '\') `
        "-p:RestoreConfigFile=$config" -p:NuGetAudit=false --nologo
    if ($LASTEXITCODE -ne 0) { throw "Bridge compilation failed (exit $LASTEXITCODE)." }
    $release = Join-Path $projectRoot "build\bridge\$outputName"
    $package = Join-Path $projectRoot "build\bridge\$assemblyName"
    New-Item -ItemType Directory -Path $package -Force | Out-Null
    foreach ($file in @("$assemblyName.dll", 'manifest.json')) {
        Copy-Item -LiteralPath (Join-Path $release $file) -Destination (Join-Path $package $file) -Force
    }
    $version = (Get-Content -LiteralPath (Join-Path $package 'manifest.json') -Raw | ConvertFrom-Json).Version
    Compress-Archive -LiteralPath $package -DestinationPath (Join-Path $projectRoot "build\bridge\$assemblyName-$version.zip") -Force
} finally {
    foreach ($name in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process')
    }
}
