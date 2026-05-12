<#
.SYNOPSIS
  把项目 venv 激活到当前 PowerShell 会话。
  之后任何 python / pip 命令都自动走 .venv。

.NOTES
  ⚠️ 必须用 dot-source 调用，否则激活只在子进程生效：
      . .\learning\activate.ps1     ← 正确（前面有一个点+空格）
      .\learning\activate.ps1       ← 错误（激活会立刻丢失）
#>

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..")
$VenvPath = Join-Path $ProjectRoot ".venv"
$ActivateScript = Join-Path $VenvPath "Scripts\Activate.ps1"

if (-not (Test-Path $ActivateScript)) {
    Write-Host "❌ 找不到 venv: $VenvPath" -ForegroundColor Red
    Write-Host "请先运行：.\learning\setup_env.ps1" -ForegroundColor Yellow
    return
}

# Dot-source 检测：如果当前调用不是 dot-source，激活会丢失
if ($MyInvocation.InvocationName -ne ".") {
    Write-Host "⚠️ 检测到你没有用 dot-source 调用。激活脚本必须这样跑：" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "    . .\learning\activate.ps1" -ForegroundColor Cyan
    Write-Host "    ↑ 注意前面这个点和空格" -ForegroundColor DarkGray
    Write-Host ""
    return
}

& $ActivateScript

Write-Host ""
Write-Host "✅ venv 已激活 (当前会话)" -ForegroundColor Green
Write-Host "   现在可以直接用：" -ForegroundColor DarkGray
Write-Host "     python eval_llm.py --weight full_sft" -ForegroundColor Yellow
Write-Host "     cd trainer; python train_pretrain.py" -ForegroundColor Yellow
Write-Host "     pip install xxx" -ForegroundColor Yellow
Write-Host ""
Write-Host "   退出 venv: deactivate" -ForegroundColor DarkGray
Write-Host ""
