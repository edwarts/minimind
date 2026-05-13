<#
.SYNOPSIS
  Activate the project venv into the current PowerShell session.
  After this, `python` and `pip` use the venv automatically.

.NOTES
  This script must be DOT-SOURCED, otherwise activation is lost when
  the script exits:

      . .\learning\activate.ps1     # CORRECT  (note the leading dot+space)
      .\learning\activate.ps1       # WRONG    (activation evaporates)
#>

$ScriptDir      = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot    = Resolve-Path (Join-Path $ScriptDir "..")
$VenvPath       = Join-Path $ProjectRoot ".venv"
$ActivateScript = Join-Path $VenvPath "Scripts\Activate.ps1"

if (-not (Test-Path $ActivateScript)) {
    Write-Host "[ERR] venv not found at: $VenvPath" -ForegroundColor Red
    Write-Host "Run the one-time installer first:" -ForegroundColor Yellow
    Write-Host "    .\learning\setup_env.ps1" -ForegroundColor Yellow
    return
}

# Detect dot-source vs direct execution.
if ($MyInvocation.InvocationName -ne ".") {
    Write-Host "[WARN] You did NOT dot-source this script." -ForegroundColor Yellow
    Write-Host "       Activation only survives if you call it like this:" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "    . .\learning\activate.ps1" -ForegroundColor Cyan
    Write-Host "      ^ note the leading dot+space" -ForegroundColor DarkGray
    Write-Host ""
    return
}

& $ActivateScript

# Force UTF-8 for Python stdout/stderr (avoids cp1252 UnicodeEncodeError
# when training scripts print Chinese to a piped or redirected stream).
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

Write-Host ""
Write-Host "[OK] venv activated in current session." -ForegroundColor Green
Write-Host "[OK] PYTHONIOENCODING=utf-8 set (for Chinese print() output)" -ForegroundColor Green
Write-Host "     Commands now go through the venv:" -ForegroundColor DarkGray
Write-Host "       python eval_llm.py --weight full_sft" -ForegroundColor Yellow
Write-Host "       cd trainer; python train_pretrain.py" -ForegroundColor Yellow
Write-Host "       pip install xxx" -ForegroundColor Yellow
Write-Host ""
Write-Host "     Leave the venv with:  deactivate" -ForegroundColor DarkGray
Write-Host ""
