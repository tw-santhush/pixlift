param()

$ErrorActionPreference = "Stop"

function Get-PeSubsystem {
    param([string]$Path)
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    $peOffset = [BitConverter]::ToInt32($bytes, 0x3C)
    $optionalOffset = $peOffset + 24
    $subsystem = [BitConverter]::ToUInt16($bytes, $optionalOffset + 68)
    return $subsystem
}

$root = Split-Path -Parent $PSScriptRoot
$src = Join-Path $root "dist\pixlift"
if (-not (Test-Path $src)) {
    $src = Join-Path $root "target\release"
}
if (-not (Test-Path (Join-Path $src "pixlift.exe"))) {
    throw "Staged release folder not found: $src"
}

$dest = Join-Path $env:TEMP "pixlift-portable-test"
if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
New-Item -ItemType Directory -Force -Path $dest | Out-Null

Copy-Item (Join-Path $src "pixlift.exe") $dest
Copy-Item (Join-Path $src "pixlift-cli.exe") $dest
Get-ChildItem (Join-Path $src "*.dll") | Copy-Item -Destination $dest
New-Item -ItemType Directory -Force -Path (Join-Path $dest "models") | Out-Null
$modelsReadme = Join-Path $src "models\README.md"
if (-not (Test-Path $modelsReadme)) { $modelsReadme = Join-Path $root "models\README.md" }
if (Test-Path $modelsReadme) { Copy-Item $modelsReadme (Join-Path $dest "models") }

Push-Location $dest
try {
    Write-Host "== pixlift-cli list-gpus =="
    & ".\pixlift-cli.exe" list-gpus
    if ($LASTEXITCODE -ne 0) { throw "list-gpus failed with exit code $LASTEXITCODE" }

    Write-Host "== pixlift-cli check-ffmpeg =="
    & ".\pixlift-cli.exe" check-ffmpeg
    if ($LASTEXITCODE -ne 0) { throw "check-ffmpeg failed with exit code $LASTEXITCODE" }

    $guiSub = Get-PeSubsystem (Join-Path $dest "pixlift.exe")
    $cliSub = Get-PeSubsystem (Join-Path $dest "pixlift-cli.exe")
    Write-Host "pixlift.exe subsystem: $guiSub"
    Write-Host "pixlift-cli.exe subsystem: $cliSub"
    if ($guiSub -ne 2) { throw "pixlift.exe is not WINDOWS_GUI (subsystem 2)" }
    if ($cliSub -ne 3) { throw "pixlift-cli.exe is not WINDOWS_CUI (subsystem 3)" }

    Write-Host "Portable test PASSED"
} finally {
    Pop-Location
}
