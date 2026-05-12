@echo off
REM ============================================================
REM   MiniMind Learning Lab launcher (double-click)
REM   - Wraps start.ps1
REM   - Bypasses ExecutionPolicy for this run only
REM ============================================================

cd /d "%~dp0"

echo.
echo Starting MiniMind Learning Lab...
echo.

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*

if errorlevel 1 (
    echo.
    echo Failed. Press any key to close...
    pause >nul
)
