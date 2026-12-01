# 生产启动脚本
# 用法：powershell -ExecutionPolicy Bypass -File run_prod.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = "utf-8"
$env:HF_ENDPOINT = $env:HF_ENDPOINT ?? "https://hf-mirror.com"

if (-not (Test-Path ".env")) {
    Write-Host "缺少 .env 文件。请先复制模板：" -ForegroundColor Yellow
    Write-Host "  Copy-Item .env.example .env" -ForegroundColor Yellow
    Write-Host "然后填入 DEEPSEEK_API_KEY 和 APP_API_KEYS" -ForegroundColor Yellow
    exit 1
}

New-Item -ItemType Directory -Force -Path logs | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$logFile = "logs/server-$stamp.log"

Write-Host "启动中，日志写入 $logFile" -ForegroundColor Cyan
Write-Host "监听 http://0.0.0.0:8000（同局域网可用本机 IP 访问）" -ForegroundColor Cyan

# 注意：
# - Windows 上 uvicorn --workers 多进程支持不好，这里用单进程
# - 不加 --reload，生产不需要热重载
# - host 用 0.0.0.0，否则只有本机可访问
& python -m uvicorn api:app `
    --host 0.0.0.0 `
    --port 8000 `
    --log-level info `
    2>&1 | Tee-Object -FilePath $logFile
