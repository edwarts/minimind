<#
.SYNOPSIS
  启动 MiniMind 实验台后端 (learning/server.py)。
  自动激活 .venv，无需手动 conda activate。

.PARAMETER VenvPath
  venv 目录。默认 <项目根>/.venv

.PARAMETER NoBrowser
  不自动打开浏览器。

.PARAMETER Port
  改变监听端口 (默认 8765)。

.EXAMPLE
  .\start.ps1
  # 默认行为：激活 .venv → 启动 server.py → 自动打开浏览器

.EXAMPLE
  .\start.ps1 -NoBrowser
  # 不自动打开浏览器

.EXAMPLE
  .\start.ps1 -Port 9000
  # 监听 9000 端口（需要先修改 server.py 末尾 port 数）
#>

[CmdletBinding()]
param(
    [string]$VenvPath = "",
    [switch]$NoBrowser,
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..")

if (-not $VenvPath) {
    $VenvPath = Join-Path $ProjectRoot ".venv"
}

$VenvPython = Join-Path $VenvPath "Scripts\python.exe"
$ActivateScript = Join-Path $VenvPath "Scripts\Activate.ps1"
$ServerScript = Join-Path $ScriptDir "server.py"

# ────── 健康检查 ──────
if (-not (Test-Path $VenvPython)) {
    Write-Host "❌ 找不到 venv 中的 python: $VenvPython" -ForegroundColor Red
    Write-Host ""
    Write-Host "请先运行一次性安装脚本：" -ForegroundColor Yellow
    Write-Host "    .\setup_env.ps1" -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path $ServerScript)) {
    Write-Host "❌ 找不到 server.py: $ServerScript" -ForegroundColor Red
    exit 1
}

# ────── 显示信息 ──────
Write-Host ""
Write-Host "╔══════════════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║  🧠 MiniMind 学习实验台启动                              ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""
Write-Host "  venv      : $VenvPath" -ForegroundColor DarkGray
Write-Host "  server.py : $ServerScript" -ForegroundColor DarkGray
Write-Host "  URL       : http://localhost:$Port" -ForegroundColor Yellow
Write-Host ""

# ────── 激活 venv (使当前会话可用 python/pip) ──────
& $ActivateScript

# ────── 可选: 自动开浏览器 ──────
if (-not $NoBrowser) {
    $url = "http://localhost:$Port/index.html"
    # 等服务器启动后再开
    Start-Job -ScriptBlock {
        param($u)
        Start-Sleep -Seconds 2
        Start-Process $u
    } -ArgumentList $url | Out-Null
}

# ────── 启动 server.py (前台) ──────
Write-Host "按 Ctrl+C 停止服务" -ForegroundColor DarkGray
Write-Host ""
try {
    & $VenvPython $ServerScript
} finally {
    Write-Host ""
    Write-Host "👋 server.py 已停止" -ForegroundColor Cyan
}
