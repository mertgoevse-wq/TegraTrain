param([switch]$BuildOnly)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $buildArgs = @('scripts/build-release.sh')
    if ($BuildOnly) { $buildArgs += '--build-only' }
    & wsl.exe --exec bash @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "SwitchTrain NX build failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
