@echo off
REM ============================================================
REM   MiniMind venv one-time installer (double-click)
REM   Default: PyTorch 2.6.0 + CUDA 12.1
REM ============================================================

cd /d "%~dp0"

echo.
echo Setting up MiniMind venv environment...
echo This will install:
echo   - Python 3.10+ venv at C:\code-base\minimind\.venv
echo   - PyTorch 2.6.0 (CUDA 12.1)
echo   - All requirements.txt dependencies
echo.
pause

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_env.ps1" %*

echo.
echo Press any key to close...
pause >nul
