<#
.SYNOPSIS
  Activate the venv and launch the MiniMind learning lab (server.py).
  No conda required.

.PARAMETER VenvPath
  venv directory. Defaults to <repo>/.venv

.PARAMETER NoBrowser
  Skip auto-opening the browser.

.PARAMETER Port
  Display port (default 8765). To actually change the listening port,
  edit the trailing app.run() in server.py.

.EXAMPLE
  .\start.ps1
  # Activate venv, launch server.py, auto-open browser

.EXAMPLE
  .\start.ps1 -NoBrowser
#>

[CmdletBinding()]
param(
    [string]$VenvPath = "",
    [switch]$NoBrowser,
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$ScriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..")

if (-not $VenvPath) {
    $VenvPath = Join-Path $ProjectRoot ".venv"
}

$VenvPython     = Join-Path $VenvPath "Scripts\python.exe"
$ActivateScript = Join-Path $VenvPath "Scripts\Activate.ps1"
$ServerScript   = Join-Path $ScriptDir "server.py"

# ------ sanity checks ------
if (-not (Test-Path $VenvPython)) {
    Write-Host "[ERR] venv python not found: $VenvPython" -ForegroundColor Red
    Write-Host ""
    Write-Host "Run the one-time installer first:" -ForegroundColor Yellow
    Write-Host "    .\setup_env.ps1" -ForegroundColor Yellow
    exit 1
}
if (-not (Test-Path $ServerScript)) {
    Write-Host "[ERR] server.py not found: $ServerScript" -ForegroundColor Red
    exit 1
}

# ------ banner ------
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  MiniMind Learning Lab" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  venv      : $VenvPath"     -ForegroundColor DarkGray
Write-Host "  server.py : $ServerScript" -ForegroundColor DarkGray
Write-Host "  URL       : http://localhost:$Port" -ForegroundColor Yellow
Write-Host ""

# ------ force UTF-8 for any Python subprocess we launch ------
# Without this, training scripts that print Chinese crash on Windows
# because Python uses cp1252/cp936 for piped stdout by default.
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

# ------ activate venv into this shell ------
& $ActivateScript

# ------ optional: open browser ------
if (-not $NoBrowser) {
    $url = "http://localhost:$Port/index.html"
    Start-Job -ScriptBlock {
        param($u)
        Start-Sleep -Seconds 2
        Start-Process $u
    } -ArgumentList $url | Out-Null
}

# ------ run server (foreground) ------
Write-Host "Press Ctrl+C to stop." -ForegroundColor DarkGray
Write-Host ""
try {
    & $VenvPython $ServerScript
} finally {
    Write-Host ""
    Write-Host "server.py stopped." -ForegroundColor Cyan
}
