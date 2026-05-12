<#
.SYNOPSIS
  One-time installer: creates a Python venv at <repo>/.venv and installs
  all of minimind's requirements (including the correct CUDA build of PyTorch).

.DESCRIPTION
  Steps:
    1. Find a Python 3.10+ interpreter
    2. Create the venv (default: <repo>/.venv)
    3. Upgrade pip / setuptools / wheel
    4. Install torch + torchvision from the PyTorch CUDA index (default cu121)
    5. Install the rest of requirements.txt
    6. Print a health check (torch.cuda info)

  After this runs, use start.ps1 to launch the lab, or dot-source
  activate.ps1 to activate the venv into the current PowerShell session.

.PARAMETER VenvPath
  Path to create the venv in. Defaults to <repo>/.venv.

.PARAMETER CudaVersion
  PyTorch CUDA wheel index: cpu / cu118 / cu121 / cu124 / cu126.
  Default cu124 (where torch 2.6.0 is actually published).
  Note: cu121 does NOT have torch 2.6.0 (only up to 2.5.1).

.PARAMETER NoFallback
  Disable automatic fallback. By default, if the chosen channel fails,
  the script tries cu124 -> cu118 -> cu126 -> cpu in order.

.PARAMETER Force
  Delete and recreate the venv if it already exists.

.PARAMETER PyExe
  Override the python executable. Default: auto-detect via `py -3.X`.

.EXAMPLE
  .\setup_env.ps1
  # Default: <repo>/.venv with PyTorch CUDA 12.4 (auto-fallback if it fails)

.EXAMPLE
  .\setup_env.ps1 -CudaVersion cu118
  # Older CUDA driver

.EXAMPLE
  .\setup_env.ps1 -CudaVersion cpu -Force
  # Force a rebuild as CPU-only
#>

[CmdletBinding()]
param(
    [string]$VenvPath = "",
    [ValidateSet("cpu", "cu118", "cu121", "cu124", "cu126")]
    [string]$CudaVersion = "cu124",
    [switch]$NoFallback,
    [switch]$Force,
    [string]$PyExe = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..")

if (-not $VenvPath) {
    $VenvPath = Join-Path $ProjectRoot ".venv"
}

function Write-Step($msg) {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor DarkGray
    Write-Host " >> $msg" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor DarkGray
}
function Write-Ok($msg)   { Write-Host "[OK] $msg"   -ForegroundColor Green  }
function Write-Warn($msg) { Write-Host "[WARN] $msg" -ForegroundColor Yellow }
function Write-Err($msg)  { Write-Host "[ERR] $msg"  -ForegroundColor Red    }

# ----------------------------------------------------------------------------
#  Step 1: locate a usable Python (3.10+)
# ----------------------------------------------------------------------------
Write-Step "Step 1/6 - Locating Python 3.10+"

function Find-Python {
    if ($PyExe) {
        try {
            $v = & $PyExe --version 2>&1
            if ($LASTEXITCODE -eq 0) {
                return @{ Exe = $PyExe; Args = @(); Version = $v }
            }
        } catch {}
    }
    foreach ($cand in @("py -3.11", "py -3.10", "py -3.12", "py -3", "python3.11", "python3.10", "python")) {
        $parts = $cand -split ' '
        $exe = $parts[0]
        $rest = @($parts | Select-Object -Skip 1)
        try {
            $v = & $exe @rest --version 2>&1
            if ($LASTEXITCODE -eq 0) {
                if ($v -match "Python (\d+)\.(\d+)") {
                    $maj = [int]$Matches[1]
                    $min = [int]$Matches[2]
                    if ($maj -eq 3 -and $min -ge 10) {
                        return @{ Exe = $exe; Args = $rest; Version = $v.ToString().Trim() }
                    }
                }
            }
        } catch {}
    }
    return $null
}

$py = Find-Python
if ($null -eq $py) {
    Write-Err "No Python 3.10+ found. Install from https://www.python.org/downloads/"
    exit 1
}
$pyArgsString = ($py.Args -join ' ')
Write-Ok "Found $($py.Version)  (using: $($py.Exe) $pyArgsString)"

# ----------------------------------------------------------------------------
#  Step 2: create the venv
# ----------------------------------------------------------------------------
Write-Step "Step 2/6 - Creating venv at $VenvPath"

if (Test-Path $VenvPath) {
    if ($Force) {
        Write-Warn "Removing existing venv (-Force given)"
        Remove-Item -Recurse -Force $VenvPath
    } else {
        Write-Warn "venv already exists. Skipping create. Use -Force to rebuild."
    }
}

if (-not (Test-Path $VenvPath)) {
    & $py.Exe @($py.Args) -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) {
        Write-Err "Failed to create venv"
        exit 1
    }
    Write-Ok "venv created"
}

$VenvPython = Join-Path $VenvPath "Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Err "python.exe not found in venv: $VenvPython"
    exit 1
}

# ----------------------------------------------------------------------------
#  Step 3: upgrade pip and base tooling
# ----------------------------------------------------------------------------
Write-Step "Step 3/6 - Upgrading pip + setuptools + wheel"

& $VenvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { Write-Err "pip upgrade failed"; exit 1 }
Write-Ok "pip toolchain ready"

# ----------------------------------------------------------------------------
#  Step 4: install PyTorch from the right CUDA index (with auto-fallback)
# ----------------------------------------------------------------------------
Write-Step "Step 4/6 - Installing PyTorch 2.6.0 ($CudaVersion)"

# Heads-up about a known mismatch
if ($CudaVersion -eq "cu121") {
    Write-Warn "cu121 does NOT publish torch 2.6.0 (only up to 2.5.1)."
    if ($NoFallback) {
        Write-Err "  -NoFallback was set, so we will not retry on other channels."
    } else {
        Write-Warn "  Will auto-fallback to cu124 if cu121 fails."
    }
}

# Build the ordered list of channels to try
if ($NoFallback) {
    $candidates = @($CudaVersion)
} else {
    $defaultChain = @("cu124", "cu118", "cu126", "cpu")
    $candidates = @($CudaVersion) + ($defaultChain | Where-Object { $_ -ne $CudaVersion })
}

$installed = $false
$lastChannel = $null
foreach ($ch in $candidates) {
    $idx = if ($ch -eq "cpu") {
        "https://download.pytorch.org/whl/cpu"
    } else {
        "https://download.pytorch.org/whl/$ch"
    }
    Write-Host ""
    Write-Host "  Trying channel: $ch" -ForegroundColor Cyan
    Write-Host "  Index: $idx"        -ForegroundColor DarkGray

    & $VenvPython -m pip install --index-url $idx torch==2.6.0 torchvision==0.21.0
    if ($LASTEXITCODE -eq 0) {
        $installed = $true
        $lastChannel = $ch
        break
    }
    Write-Warn "  Channel $ch failed, trying next..."
}

if (-not $installed) {
    Write-Err "PyTorch install failed on all channels."
    Write-Host "  Possible fixes:" -ForegroundColor Yellow
    Write-Host "    1. Check internet/firewall - reach https://download.pytorch.org" -ForegroundColor Yellow
    Write-Host "    2. Try explicitly: .\setup_env.ps1 -CudaVersion cpu" -ForegroundColor Yellow
    Write-Host "    3. Pin to a different torch version in requirements.txt" -ForegroundColor Yellow
    exit 1
}
Write-Ok "PyTorch installed via channel: $lastChannel"

# ----------------------------------------------------------------------------
#  Step 5: install the rest of requirements.txt
#
#  Some pins in requirements.txt have no prebuilt Windows wheels for
#  modern Python (3.11+), which causes pip to try to compile from source
#  and demands MSVC Build Tools (~7 GB). We relax those pins to the
#  nearest version that ships a wheel.
#
#  Known offenders:
#    - ujson==5.1.0  -> relaxed to ujson>=5.4.0  (5.10.0 has wheels for
#                       py3.7-3.13, but 5.1.0 only has py3.10 and older)
# ----------------------------------------------------------------------------
Write-Step "Step 5/6 - Installing remaining requirements.txt"

$ReqFile = Join-Path $ProjectRoot "requirements.txt"
if (-not (Test-Path $ReqFile)) {
    Write-Err "requirements.txt not found at $ReqFile"
    exit 1
}

# Build a sanitized temp requirements file:
#   1. Skip torch / torchvision (already installed from CUDA index)
#   2. Relax known-broken Windows pins
$TempReq = Join-Path $env:TEMP "minimind-req-sanitized.txt"
$relaxed = New-Object System.Collections.Generic.List[string]
Get-Content $ReqFile | Where-Object {
    $_ -notmatch "^(torch|torchvision)\s*=="
} | ForEach-Object {
    $line = $_
    if ($line -match "^ujson\s*==") {
        $relaxed.Add("ujson 5.1.0 -> >=5.4.0 (Windows wheel availability)")
        "ujson>=5.4.0"
    } else {
        $line
    }
} | Set-Content $TempReq -Encoding UTF8

if ($relaxed.Count -gt 0) {
    Write-Warn "Relaxed pins for Windows wheel compatibility:"
    $relaxed | ForEach-Object { Write-Host "  - $_" -ForegroundColor DarkYellow }
}

# Use --prefer-binary so pip picks wheels over sdists whenever a wheel exists
& $VenvPython -m pip install --prefer-binary -r $TempReq
if ($LASTEXITCODE -ne 0) {
    Write-Warn "Bulk install failed. Retrying packages one by one..."
    $failed = New-Object System.Collections.Generic.List[string]
    foreach ($line in Get-Content $TempReq) {
        $pkg = $line.Trim()
        if ([string]::IsNullOrWhiteSpace($pkg) -or $pkg.StartsWith("#")) { continue }
        Write-Host "  pip install --prefer-binary $pkg" -ForegroundColor DarkGray
        & $VenvPython -m pip install --prefer-binary $pkg 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) {
            $failed.Add($pkg)
            Write-Warn "  [SKIP] $pkg (will continue without it)"
        }
    }
    if ($failed.Count -gt 0) {
        Write-Warn "Could not install $($failed.Count) package(s):"
        $failed | ForEach-Object { Write-Host "  - $_" -ForegroundColor DarkYellow }
        Write-Host ""
        Write-Host "  Workarounds:" -ForegroundColor Yellow
        Write-Host "    1. Install MSVC Build Tools (heavy but unlocks sdist builds):"
        Write-Host "       https://visualstudio.microsoft.com/visual-cpp-build-tools/"
        Write-Host "    2. Manually pin to a version with a wheel, e.g.:"
        Write-Host "       .\.venv\Scripts\python.exe -m pip install <pkg>~=<newer-version>"
        Write-Host "    3. The lab still works as long as core deps (torch, transformers,"
        Write-Host "       flask) installed - skipped packages are usually non-critical."
    }
}
Remove-Item $TempReq -ErrorAction SilentlyContinue
Write-Ok "Dependency install pass complete"

# ----------------------------------------------------------------------------
#  Step 6: health check
# ----------------------------------------------------------------------------
Write-Step "Step 6/6 - Health check"

$check = @"
import torch, transformers, flask
print('torch        :', torch.__version__)
print('transformers :', transformers.__version__)
print('flask        :', flask.__version__)
print('CUDA OK      :', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU          :', torch.cuda.get_device_name(0))
    print('VRAM (GB)    :', round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1))
"@
& $VenvPython -c $check

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  DONE - environment is ready" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""
Write-Host "Launch the lab (one command):"
Write-Host "    cd $ScriptDir; .\start.ps1" -ForegroundColor Yellow
Write-Host ""
Write-Host "Activate the venv into the current PowerShell session:"
$activateLine = "    `& '" + (Join-Path $VenvPath "Scripts\Activate.ps1") + "'"
Write-Host $activateLine -ForegroundColor Yellow
Write-Host "  (or dot-source learning\activate.ps1 for a friendlier wrapper)"
Write-Host ""
Write-Host "After activation, all commands go through the venv (no conda):"
Write-Host "    python eval_llm.py --weight full_sft"
Write-Host "    cd trainer; python train_pretrain.py"
Write-Host ""
