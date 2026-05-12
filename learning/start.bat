@echo off
REM ============================================================
REM  MiniMind 实验台一键启动 (双击即可)
REM  - 直接调用 PowerShell 版的 start.ps1
REM  - 处理 ExecutionPolicy 限制
REM ============================================================

cd /d "%~dp0"

echo.
echo Starting MiniMind Learning Lab...
echo.

REM Bypass execution policy for THIS process only (不会改系统设置)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*

REM 如果脚本失败，等用户看到错误
if errorlevel 1 (
    echo.
    echo Failed. Press any key to close...
    pause >nul
)
