param(
    [string]$InstallDir = "$env:LOCALAPPDATA\PixLift\hq_engine",
    [ValidateSet("q8","q4")][string]$Model = "q8",
    [switch]$SkipCudaCheck
)

$ErrorActionPreference = "Stop"

function Write-ProgressLine([string]$msg) {
    Write-Output $msg
}

Write-ProgressLine "Install dir: $InstallDir"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

# Python 3.12+
$python = $null
foreach ($c in @("py -3.12","python","python3")) {
    try {
        $parts = $c -split " "
        $out = & $parts[0] $parts[1..($parts.Length-1)] -c "import sys; print(sys.version_info.major, sys.version_info.minor)" 2>$null
        $v = $out -split " "
        if ($v[0] -eq "3" -and [int]$v[1] -ge 12) { $python = $c; break }
    } catch {}
}
if (-not $python) {
    throw "Python 3.12+ not found. Install Python 3.12 first."
}
Write-ProgressLine "Python: $python"

$repoDir = Join-Path $InstallDir "repo"
$venvDir = Join-Path $InstallDir ".venv"
$modelsDir = Join-Path $InstallDir "models"
New-Item -ItemType Directory -Force -Path $modelsDir | Out-Null

# Clone repo (pinned main = v2.5.24)
if (-not (Test-Path (Join-Path $repoDir "inference_cli.py"))) {
    if (Get-Command git -ErrorAction SilentlyContinue) {
        git clone --depth 1 --branch v2.5.24 https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git $repoDir
    } else {
        throw "git not found"
    }
}

# venv
if (-not (Test-Path (Join-Path $venvDir "Scripts\python.exe"))) {
    $parts = $python -split " "
    & $parts[0] $parts[1..($parts.Length-1)] -m venv $venvDir
}

$venvPy = Join-Path $venvDir "Scripts\python.exe"

# install torch cu128
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# requirements
$req = Join-Path $repoDir "requirements.txt"
if (Test-Path $req) {
    & $venvPy -m pip install -r $req
} else {
    & $venvPy -m pip install gguf
}

# download models (SHA256 verified)
function Download-Verified([string]$Url,[string]$Dest,[string]$Sha256) {
    if (Test-Path $Dest) {
        $h = (Get-FileHash $Dest -Algorithm SHA256).Hash.ToLower()
        if ($h -eq $Sha256.ToLower()) { Write-ProgressLine "Already present: $Dest"; return }
    }
    Write-ProgressLine "Downloading $Url"
    Invoke-WebRequest -Uri $Url -OutFile $Dest -UseBasicParsing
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