param(
    [string]$InstallDir = "$env:LOCALAPPDATA\PixLift\hq_engine",
    [ValidateSet("q8","q4")][string]$Model = "q8",
    [string]$PythonExe = "",
    [switch]$SkipCudaCheck
)

# Keep going on missing commands / stderr; we check $LASTEXITCODE explicitly.
$ErrorActionPreference = "Continue"

function Write-ProgressLine([string]$msg) {
    Write-Output $msg
}

function Test-PythonCandidate {
    param(
        [string]$Exe,
        [string[]]$PrefixArgs = @()
    )
    if ([string]::IsNullOrWhiteSpace($Exe)) { return $null }
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) { return $null }
    $src = ""
    try { $src = (Get-Command $Exe -ErrorAction SilentlyContinue).Source } catch {}
    if ($src -and $src.ToLower().Contains("windowsapps")) { return $null }
    if ($Exe.ToLower().Contains("windowsapps")) { return $null }
    try {
        $allArgs = @()
        if ($PrefixArgs) { $allArgs += $PrefixArgs }
        $allArgs += "-c"
        $allArgs += "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"
        $out = & $Exe @allArgs 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
        $ver = ($out | Out-String).Trim()
        if ($ver -eq "3.12" -or $ver -eq "3.13") { return $ver }
    } catch {}
    return $null
}

Write-ProgressLine "Install dir: $InstallDir"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

# Resolve a compatible Python (3.12 preferred, 3.13 fallback).
$pythonCmd = $null
$pythonPrefix = @()
$pythonVersion = $null
$usedUv = $false

# 1. Explicit override
if ($PythonExe) {
    $v = Test-PythonCandidate -Exe $PythonExe -PrefixArgs @()
    if ($v) { $pythonCmd = $PythonExe; $pythonVersion = $v }
}

# 2. py launcher
if (-not $pythonCmd) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($ver in @("3.12","3.13")) {
            $v = Test-PythonCandidate -Exe "py" -PrefixArgs @("-$ver")
            if ($v) { $pythonCmd = "py"; $pythonPrefix = @("-$ver"); $pythonVersion = $v; break }
        }
    }
}

# 3. Every python.exe from where.exe (skip WindowsApps stubs)
if (-not $pythonCmd) {
    $whereOut = & where.exe python 2>$null
    foreach ($p in $whereOut) {
        $p = $p.Trim()
        if (-not $p) { continue }
        if ($p.ToLower().Contains("windowsapps")) { continue }
        $v = Test-PythonCandidate -Exe $p -PrefixArgs @()
        if ($v) { $pythonCmd = $p; $pythonVersion = $v; break }
    }
}

# 4. Bare python / python3 on PATH (skipping WindowsApps stubs)
if (-not $pythonCmd) {
    foreach ($name in @("python","python3")) {
        $ci = Get-Command $name -ErrorAction SilentlyContinue
        if ($ci) {
            $src = $ci.Source
            if ($src -and -not $src.ToLower().Contains("windowsapps")) {
                $v = Test-PythonCandidate -Exe $name -PrefixArgs @()
                if ($v) { $pythonCmd = $name; $pythonVersion = $v; break }
            }
        }
    }
}

# 5. Standard Windows install locations
if (-not $pythonCmd) {
    $globs = @()
    if ($env:LOCALAPPDATA) {
        $globs += "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
        $globs += "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
    }
    if ($env:ProgramFiles) {
        $globs += "$env:ProgramFiles\Python312\python.exe"
        $globs += "$env:ProgramFiles\Python313\python.exe"
    }
    $globs += "C:\Python312\python.exe"
    $globs += "C:\Python313\python.exe"
    foreach ($g in $globs) {
        if (Test-Path $g) {
            $v = Test-PythonCandidate -Exe $g -PrefixArgs @()
            if ($v) { $pythonCmd = $g; $pythonVersion = $v; break }
        }
    }
}

# 6. uv fallback
if (-not $pythonCmd) {
    $uvCmd = $null
    $ci = Get-Command uv -ErrorAction SilentlyContinue
    if ($ci) { $uvCmd = $ci.Source }
    if (-not $uvCmd -and $env:USERPROFILE) {
        $candidate = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
        if (Test-Path $candidate) { $uvCmd = $candidate }
    }
    if (-not $uvCmd) {
        $w = & where.exe uv 2>$null
        if ($w) { $uvCmd = ($w | Select-Object -First 1).ToString().Trim() }
    }
    if ($uvCmd) {
        Write-ProgressLine "No system Python 3.12/3.13 found. Using uv to create isolated venv (auto-installs Python 3.12)."
        $venvDir = Join-Path $InstallDir ".venv"
        New-Item -ItemType Directory -Force -Path $venvDir | Out-Null
        if (-not (Test-Path (Join-Path $venvDir "Scripts\python.exe"))) {
            & $uvCmd venv --seed --python 3.12 "$venvDir"
            if ($LASTEXITCODE -ne 0) { throw "uv venv failed (exit $LASTEXITCODE)" }
        }
        $pythonCmd = Join-Path $venvDir "Scripts\python.exe"
        $pythonPrefix = @()
        $pythonVersion = "3.12"
        $usedUv = $true
    } else {
        $found = "none"
        try {
            $out = & python -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
            if ($LASTEXITCODE -eq 0) { $found = "Python $((($out | Out-String).Trim()))" }
        } catch {}
        throw "No compatible Python 3.12 or 3.13 found. Found: $found, which is untested/unsupported for SeedVR2 v2.5.24. Install Python 3.12 (winget install Python.Python.3.12) or install uv (https://docs.astral.sh/uv/)."
    }
}

Write-ProgressLine "Python: $pythonCmd ($pythonVersion)"

$repoDir = Join-Path $InstallDir "repo"
$venvDir = Join-Path $InstallDir ".venv"
$modelsDir = Join-Path $InstallDir "models"
New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null

# Clone repo (pinned to verified commit of v2.5.24; upstream has no v2.5.24 tag)
$repoUrl = "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git"
$repoSha = "f7362118d67db1045f4374428a0f5c814c7d0b7a"
if (-not (Test-Path (Join-Path $repoDir "inference_cli.py"))) {
    # Remove any empty/partial repo folder left by a failed clone. Never touch models/ or .venv/.
    if (Test-Path $repoDir) {
        Remove-Item -Recurse -Force $repoDir
    }
    New-Item -ItemType Directory -Force -Path $repoDir | Out-Null
    if (Get-Command git -ErrorAction SilentlyContinue) {
        Push-Location $repoDir
        git init
        if ($LASTEXITCODE -ne 0) { Pop-Location; throw "git init failed (exit $LASTEXITCODE)" }
        git remote add origin $repoUrl
        if ($LASTEXITCODE -ne 0) { Pop-Location; throw "git remote add failed (exit $LASTEXITCODE)" }
        git fetch --depth 1 origin $repoSha
        if ($LASTEXITCODE -ne 0) { Pop-Location; throw "git fetch failed (exit $LASTEXITCODE)" }
        git checkout FETCH_HEAD
        if ($LASTEXITCODE -ne 0) { Pop-Location; throw "git checkout failed (exit $LASTEXITCODE)" }
        Pop-Location
    } else {
        # Zip fallback pointing at the same verified commit.
        $tempZip = Join-Path $env:TEMP "seedvr2_$repoSha.zip"
        $tempExtract = Join-Path $env:TEMP "seedvr2_$repoSha"
        if (Test-Path $tempExtract) { Remove-Item -Recurse -Force $tempExtract }
        Invoke-WebRequest -Uri "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler/archive/$repoSha.zip" -OutFile $tempZip -UseBasicParsing
        if (-not (Test-Path $tempZip)) { throw "download of repo archive failed" }
        Expand-Archive -Path $tempZip -DestinationPath $tempExtract -Force
        $extracted = Get-ChildItem $tempExtract -Directory | Select-Object -First 1
        if (-not $extracted) { throw "repo archive extraction failed" }
        Copy-Item -Path (Join-Path $extracted.FullName "*") -Destination $repoDir -Recurse -Force
        if ($LASTEXITCODE -ne 0) { throw "copying repo archive failed" }
        Remove-Item $tempZip -Force -ErrorAction SilentlyContinue
        Remove-Item $tempExtract -Recurse -Force -ErrorAction SilentlyContinue
    }
    if (-not (Test-Path (Join-Path $repoDir "inference_cli.py"))) {
        throw "repo clone incomplete: inference_cli.py missing"
    }
}

# venv
if (-not $usedUv) {
    if (-not (Test-Path (Join-Path $venvDir "Scripts\python.exe"))) {
        & $pythonCmd @pythonPrefix -m venv $venvDir
        if ($LASTEXITCODE -ne 0) { throw "venv creation failed (exit $LASTEXITCODE)" }
    }
}

$venvPy = Join-Path $venvDir "Scripts\python.exe"

# install torch cu128
& $venvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
& $venvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { throw "torch install failed" }

# requirements
$req = Join-Path $repoDir "requirements.txt"
if (Test-Path $req) {
    & $venvPy -m pip install -r $req
    if ($LASTEXITCODE -ne 0) { throw "requirements install failed" }
} else {
    & $venvPy -m pip install gguf
    if ($LASTEXITCODE -ne 0) { throw "gguf install failed" }
}

# download models (SHA256 verified)
function Download-Verified([string]$Url,[string]$Dest,[string]$Sha256) {
    if (Test-Path $Dest) {
        $h = (Get-FileHash $Dest -Algorithm SHA256).Hash.ToLower()
        if ($h -eq $Sha256.ToLower()) { Write-ProgressLine "Already present: $Dest"; return }
    }
    Write-ProgressLine "Downloading $Url"
    Invoke-WebRequest -Uri $Url -OutFile $Dest -UseBasicParsing
    if ($LASTEXITCODE -ne 0) { throw "download failed for $Url" }
    $h = (Get-FileHash $Dest -Algorithm SHA256).Hash.ToLower()
    if ($h -ne $Sha256.ToLower()) { throw "SHA256 mismatch for $Dest" }
}

$VaeUrl = "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors"
$VaeSha = "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1"
Download-Verified $VaeUrl (Join-Path $modelsDir "ema_vae_fp16.safetensors") $VaeSha

if ($Model -eq "q8") {
    $GgufUrl = "https://huggingface.co/AInVFX/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b-Q8_0.gguf"
    $GgufSha = "be0d60083a2051a265eb4b77f28edf494e6db67ffc250216f32b72292e5cbd96"
    $GgufName = "seedvr2_ema_3b-Q8_0.gguf"
} else {
    $GgufUrl = "https://huggingface.co/AInVFX/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b-Q4_K_M.gguf"
    $GgufSha = "e665e3909de1a8c88a69c609bca9d43ff5a134647face2ce4497640cc3597f0e"
    $GgufName = "seedvr2_ema_3b-Q4_K_M.gguf"
}
Download-Verified $GgufUrl (Join-Path $modelsDir $GgufName) $GgufSha

# verify torch
if (-not $SkipCudaCheck) {
    $check = & $venvPy -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))" 2>&1
    Write-ProgressLine "TORCH: $check"
}

Write-ProgressLine "DONE"