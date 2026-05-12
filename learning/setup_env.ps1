<#
.SYNOPSIS
  一次性建立 minimind 的 venv 环境，装好 requirements.txt 中全部依赖
  (含正确版本的 PyTorch + CUDA wheel)。

.DESCRIPTION
  本脚本会：
    1. 检查 Python 版本 (>=3.10)
    2. 在 <项目根>/.venv 创建虚拟环境
    3. 升级 pip
    4. 从 PyTorch 官方 CUDA 索引装 torch / torchvision (默认 cu121)
    5. 装其余 requirements.txt
    6. 显示如何手动激活 / 启动实验台

  装好后无需重复运行。日常用 `.\start.ps1` 启动，或者
  `. .\activate.ps1` 把环境激活到当前 shell。

.PARAMETER VenvPath
  venv 目录。默认 <项目根>/.venv（建议保持默认）。

.PARAMETER CudaVersion
  PyTorch CUDA 版本: cu118 / cu121 / cu124 / cpu
  默认 cu121 (兼容性最好，适用于 RTX 30/40 系)
  如果你显卡驱动较新（>=550）可以用 cu124。
  没有 NVIDIA 显卡选 cpu。

.PARAMETER Force
  如果 venv 已存在，删除重建。

.PARAMETER PyExe
  使用哪个 python 可执行文件。默认尝试 `py -3.10`、`py -3.11`、`python`。

.EXAMPLE
  .\setup_env.ps1
  # 默认设置：项目根 .venv + cu121

.EXAMPLE
  .\setup_env.ps1 -CudaVersion cu124
  # 用 CUDA 12.4 版 PyTorch

.EXAMPLE
  .\setup_env.ps1 -CudaVersion cpu -Force
  # 强制重建为纯 CPU 环境
#>

[CmdletBinding()]
param(
    [string]$VenvPath = "",
    [ValidateSet("cpu", "cu118", "cu121", "cu124")]
    [string]$CudaVersion = "cu121",
    [switch]$Force,
    [string]$PyExe = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..")

if (-not $VenvPath) {
    $VenvPath = Join-Path $ProjectRoot ".venv"
}

function Write-Step($msg) {
    Write-Host ""
    Write-Host "──────────────────────────────────────────────────────────" -ForegroundColor DarkGray
    Write-Host " ► $msg" -ForegroundColor Cyan
    Write-Host "──────────────────────────────────────────────────────────" -ForegroundColor DarkGray
}
function Write-Ok($msg)   { Write-Host "✅ $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "⚠️  $msg" -ForegroundColor Yellow }
function Write-Err($msg)  { Write-Host "❌ $msg" -ForegroundColor Red }

# ────────────────────────────────────────────────────────────────────────────
#  Step 1: 找一个可用的 Python
# ────────────────────────────────────────────────────────────────────────────
Write-Step "Step 1/6 — 查找 Python 3.10+"

function Find-Python {
    if ($PyExe) {
        try {
            $v = & $PyExe --version 2>&1
            if ($LASTEXITCODE -eq 0) { return $PyExe }
        } catch {}
    }
    # 试 launcher
    foreach ($cand in @("py -3.11", "py -3.10", "py -3.12", "py -3", "python3.11", "python3.10", "python")) {
        $parts = $cand -split ' '
        $exe = $parts[0]; $rest = $parts | Select-Object -Skip 1
        try {
            $v = & $exe @rest --version 2>&1
            if ($LASTEXITCODE -eq 0) {
                if ($v -match "Python (\d+)\.(\d+)") {
                    $maj = [int]$Matches[1]; $min = [int]$Matches[2]
                    if ($maj -eq 3 -and $min -ge 10) {
                        return @{ Exe = $exe; Args = $rest; Version = $v }
                    }
                }
            }
        } catch {}
    }
    return $null
}

$py = Find-Python
if ($null -eq $py) {
    Write-Err "找不到可用的 Python 3.10+。请先到 https://www.python.org/downloads/ 安装"
    exit 1
}
Write-Ok "发现 $($py.Version)  ($($py.Exe) $($py.Args -join ' '))"

# ────────────────────────────────────────────────────────────────────────────
#  Step 2: 创建 venv
# ────────────────────────────────────────────────────────────────────────────
Write-Step "Step 2/6 — 创建 venv at $VenvPath"

if (Test-Path $VenvPath) {
    if ($Force) {
        Write-Warn "删除已有 venv (--Force)"
        Remove-Item -Recurse -Force $VenvPath
    } else {
        Write-Warn "venv 已存在。跳过创建。如需重建请加 -Force"
    }
}

if (-not (Test-Path $VenvPath)) {
    & $py.Exe @($py.Args) -m venv $VenvPath
    if ($LASTEXITCODE -ne 0) {
        Write-Err "创建 venv 失败"
        exit 1
    }
    Write-Ok "venv 创建完成"
}

$VenvPython = Join-Path $VenvPath "Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Err "venv 中找不到 python.exe: $VenvPython"
    exit 1
}

# ────────────────────────────────────────────────────────────────────────────
#  Step 3: 升级 pip & 装基础工具
# ────────────────────────────────────────────────────────────────────────────
Write-Step "Step 3/6 — 升级 pip + setuptools + wheel"

& $VenvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { Write-Err "pip 升级失败"; exit 1 }
Write-Ok "pip 工具链就绪"

# ────────────────────────────────────────────────────────────────────────────
#  Step 4: 装 PyTorch (从指定 CUDA 索引)
# ────────────────────────────────────────────────────────────────────────────
Write-Step "Step 4/6 — 安装 PyTorch 2.6.0 ($CudaVersion)"

if ($CudaVersion -eq "cpu") {
    $torchIndex = "https://download.pytorch.org/whl/cpu"
} else {
    $torchIndex = "https://download.pytorch.org/whl/$CudaVersion"
}

Write-Host "  索引: $torchIndex" -ForegroundColor DarkGray
& $VenvPython -m pip install --index-url $torchIndex `
    torch==2.6.0 torchvision==0.21.0
if ($LASTEXITCODE -ne 0) {
    Write-Err "PyTorch 安装失败。换个 -CudaVersion 试试 (cu118 / cu121 / cu124 / cpu)"
    exit 1
}
Write-Ok "PyTorch 安装完成"

# ────────────────────────────────────────────────────────────────────────────
#  Step 5: 装 requirements.txt 其余部分
# ────────────────────────────────────────────────────────────────────────────
Write-Step "Step 5/6 — 安装 requirements.txt 其余依赖"

$ReqFile = Join-Path $ProjectRoot "requirements.txt"
if (-not (Test-Path $ReqFile)) {
    Write-Err "找不到 requirements.txt at $ReqFile"
    exit 1
}

# 用临时 req 文件排除掉 torch / torchvision (已经从 CUDA 索引装好)
$TempReq = Join-Path $env:TEMP "minimind-req-no-torch.txt"
Get-Content $ReqFile | Where-Object {
    $_ -notmatch "^(torch|torchvision)\s*=="
} | Set-Content $TempReq -Encoding UTF8

& $VenvPython -m pip install -r $TempReq
if ($LASTEXITCODE -ne 0) {
    Write-Err "依赖安装失败"
    exit 1
}
Remove-Item $TempReq -ErrorAction SilentlyContinue
Write-Ok "全部依赖安装完成"

# ────────────────────────────────────────────────────────────────────────────
#  Step 6: 验证关键包 + GPU
# ────────────────────────────────────────────────────────────────────────────
Write-Step "Step 6/6 — 健康检查"

$check = @"
import torch, transformers, flask
print(f'torch        : {torch.__version__}')
print(f'transformers : {transformers.__version__}')
print(f'flask        : {flask.__version__}')
print(f'CUDA 可用     : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU          : {torch.cuda.get_device_name(0)}')
    print(f'显存         : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
"@
& $VenvPython -c $check

Write-Host ""
Write-Host "╔══════════════════════════════════════════════════════════╗" -ForegroundColor Green
Write-Host "║  🎉 安装完成！                                          ║" -ForegroundColor Green
Write-Host "╚══════════════════════════════════════════════════════════╝" -ForegroundColor Green
Write-Host ""
Write-Host "▶ 启动实验台 (一行命令):"
Write-Host "    cd $ScriptDir; .\start.ps1" -ForegroundColor Yellow
Write-Host ""
Write-Host "▶ 手动激活到当前 PowerShell:"
Write-Host "    & '$VenvPath\Scripts\Activate.ps1'" -ForegroundColor Yellow
Write-Host ""
Write-Host "▶ 之后所有命令直接用 python (不用 conda):"
Write-Host "    python eval_llm.py --weight full_sft"
Write-Host "    cd trainer; python train_pretrain.py"
Write-Host ""
