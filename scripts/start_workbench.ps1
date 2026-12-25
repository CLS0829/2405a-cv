# 工业质检工作台启动器（由“启动工作台.bat”调用）
# 逻辑：已在运行则直接开浏览器；否则启动 uvicorn，并在健康检查通过后自动开浏览器。
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $RepoRoot

$Py = "D:\Miniconda3\envs\yolo\python.exe"
if (-not (Test-Path -LiteralPath $Py)) { $Py = "python" }

$Url = "http://127.0.0.1:8000"
$Health = "$Url/api/health"
$Waiter = Join-Path $PSScriptRoot "open_browser_when_ready.ps1"

# 固定使用系统自带 Windows PowerShell，避免 PATH 异常时找不到 powershell
$PsExe = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
if (-not (Test-Path -LiteralPath $PsExe)) { $PsExe = "powershell.exe" }

function Test-WorkbenchHealth {
    try {
        Invoke-RestMethod -Uri $Health -TimeoutSec 2 | Out-Null
        return $true
    } catch {
        return $false
    }
}

Write-Host "============================================================"
Write-Host "  工业产品智能质检 MVP 工作台"
Write-Host "  项目目录: $RepoRoot"
Write-Host "  浏览器地址: $Url"
Write-Host "  首次启动需加载运行环境，可能等待 10-60 秒，请勿关闭本窗口"
Write-Host "  出现 Uvicorn running 后会自动打开浏览器"
Write-Host "============================================================"
Write-Host ""

if (Test-WorkbenchHealth) {
    Write-Host "检测到服务已在运行，直接打开浏览器..."
    Start-Process $Url | Out-Null
    exit 0
}

Write-Host "正在启动 API 服务，就绪后将自动打开浏览器..."
if (Test-Path -LiteralPath $Waiter) {
    Start-Process -FilePath $PsExe -WindowStyle Hidden -ArgumentList @(
        "-NoProfile",
        "-ExecutionPolicy", "Bypass",
        "-File", $Waiter,
        "-Url", $Url,
        "-TimeoutSec", "120"
    ) | Out-Null
}

& $Py -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
$code = $LASTEXITCODE

Write-Host ""
Write-Host "服务已退出（退出码 $code）。若上方有红色报错，请截图本窗口后再联系排查。"
exit $code
