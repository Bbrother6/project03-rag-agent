# 一键验收脚本
# 用法：powershell -ExecutionPolicy Bypass -File verify.ps1

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

# Windows PowerShell 5.1 默认用 GBK 解码子进程输出，
# 而 Python 输出的是 UTF-8 —— 不统一编码，所有中文匹配都会失败。
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = "utf-8"

$pass = 0
$fail = 0
function Ok($msg) { Write-Host "  [PASS] $msg" -ForegroundColor Green; $script:pass++ }
function No($msg) { Write-Host "  [FAIL] $msg" -ForegroundColor Red; $script:fail++ }
function Title($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }

# ---------- 1. 环境 ----------
Title "1/7 环境检查"

$k = [Environment]::GetEnvironmentVariable("DEEPSEEK_API_KEY", "User")
if (-not $k) { $k = $env:DEEPSEEK_API_KEY }
if ($k) {
    $env:DEEPSEEK_API_KEY = $k
    Ok "找到 DEEPSEEK_API_KEY（尾号 ...$($k.Substring($k.Length - 4))）"
} else {
    No "没找到 DEEPSEEK_API_KEY，真实问答会失败"
}

$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:APP_API_KEYS = "verify-key"
$env:RATE_LIMIT_PER_MIN = "3"

if (Test-Path "agent.py") { Ok "当前目录是项目根目录" } else { No "不在项目目录，请先 cd 到 project03_rag_agent"; exit 1 }

# ---------- 2. 模块 ----------
Title "2/7 模块导入"
$out = & python -c "import agent, api, kb, hybrid, embedding; print('IMPORT_OK')" 2>&1
if ($out -match "IMPORT_OK") { Ok "5 个模块全部可导入" } else { No "导入失败：$out" }

# ---------- 3. 评测 ----------
Title "3/7 检索评测"
$evalLines = & python eval\compare.py eval\questions_v2.json 2>&1
$eval = $evalLines -join "`n"
$evalLines | Select-String -Pattern "【hybrid】|原词|改写|【拒答】" | ForEach-Object { Write-Host ("  " + $_.Line) }
if ($eval -match "原词\s+top1 30/30 100%") { Ok "原词题 top1 100%" } else { No "原词题未达标" }
if ($eval -match "改写\s+top1\s+11/12\s+92%") { Ok "改写题 top1 92%（rerank 生效）" } else { Write-Host "  [WARN] 改写题结果与预期不同" -ForegroundColor Yellow }
if ($eval -match "【拒答】7/8") { Ok "库外拒答 7/8" } else { Write-Host "  [WARN] 拒答结果与预期不同" -ForegroundColor Yellow }

# ---------- 4. 命令行问答 ----------
Title "4/7 命令行问答"
$ans = (& python agent.py "退款多久到账" 2>&1) -join "`n"
($ans -split "`n" | Select-Object -Last 2) | ForEach-Object { Write-Host ("  " + $_) }
if ($ans -match "1 到 7 个工作日") { Ok "库内问题答对" } else { No "库内问答失败" }

$reject = (& python agent.py "你们支持货到付款吗" 2>&1) -join "`n"
if ($reject -match "没有|无法确认|不知道") { Ok "库外问题正确拒答" } else { No "库外问题没有拒答" }

# ---------- 5. API ----------
Title "5/7 HTTP 接口"

$port = 8010
while (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) { $port++ }

$proc = Start-Process -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "$port" `
    -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 14

$base = "http://127.0.0.1:$port"
$okFile = Join-Path $env:TEMP "v_ok.json"
$badFile = Join-Path $env:TEMP "v_bad.json"
'{"question":"发票怎么开"}' | Out-File $okFile -Encoding utf8 -NoNewline
'{"q":"x"}' | Out-File $badFile -Encoding utf8 -NoNewline

function Code($curlArgs) { (& curl.exe -s -o NUL -w "%{http_code}" @curlArgs) }

try {
    $codes = @()
    $codes += Code @("$base/health")
    $codes += Code @("-X", "POST", "$base/chat", "-H", "Content-Type: application/json", "--data-binary", "@$okFile")
    $codes += Code @("-X", "POST", "$base/chat", "-H", "Content-Type: application/json", "-H", "X-API-Key: verify-key", "--data-binary", "@$badFile")
    1..4 | ForEach-Object {
        $codes += Code @("-X", "POST", "$base/chat", "-H", "Content-Type: application/json", "-H", "X-API-Key: verify-key", "--data-binary", "@$okFile")
    }

    Write-Host "  health=$($codes[0])  无key=$($codes[1])  缺字段=$($codes[2])  正常=$($codes[3]),$($codes[4]),$($codes[5])  超限=$($codes[6])"

    if ($codes[0] -eq "200") { Ok "/health 返回 200" } else { No "/health 异常" }
    if ($codes[1] -eq "401") { Ok "无 key 返回 401" } else { No "鉴权未生效" }
    if ($codes[2] -eq "422") { Ok "缺字段返回 422" } else { No "参数校验异常" }
    if ($codes[3] -eq "200" -and $codes[4] -eq "200" -and $codes[5] -eq "200") { Ok "3 次正常请求全部 200（422 未占用额度）" } else { No "限流把 422 也算进去了" }
    if ($codes[6] -eq "429") { Ok "第 4 次触发 429" } else { No "限流未生效" }
}
finally {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    Remove-Item $okFile, $badFile -ErrorAction SilentlyContinue
}

# ---------- 6. Git ----------
Title "6/7 Git 状态"
$commits = ((& git rev-list --count HEAD 2>&1) -join "").Trim()
Write-Host "  本地提交数：$commits"
$pending = ((& git rev-list --count "origin/main..main" 2>&1) -join "").Trim()
if ($pending -eq "0") { Ok "与远端同步" } else { Write-Host "  [WARN] 有 $pending 个提交未推送" -ForegroundColor Yellow }

# ---------- 7. 单元测试 ----------
Title "7/7 单元测试"
$pytestLines = & python -m pytest -q 2>&1
$pytestOut = $pytestLines -join "`n"
($pytestLines | Select-Object -Last 2) | ForEach-Object { Write-Host ("  " + $_) }
if ($pytestOut -match "(\d+) passed") { Ok "单元测试通过（$($Matches[1]) 项）" } else { No "单元测试未通过" }

# ---------- 汇总 ----------
Write-Host "`n================================" -ForegroundColor Cyan
Write-Host "  通过 $pass 项，失败 $fail 项" -ForegroundColor $(if ($fail -eq 0) { "Green" } else { "Red" })
Write-Host "================================`n" -ForegroundColor Cyan
