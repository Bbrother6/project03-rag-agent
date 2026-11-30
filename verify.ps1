# 一键验收脚本
# 用法：在项目目录下执行  powershell -ExecutionPolicy Bypass -File verify.ps1

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

$pass = 0
$fail = 0
function Ok($msg) { Write-Host "  [PASS] $msg" -ForegroundColor Green; $script:pass++ }
function No($msg) { Write-Host "  [FAIL] $msg" -ForegroundColor Red; $script:fail++ }
function Title($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }

# ---------- 1. 环境 ----------
Title "1/6 环境检查"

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
Title "2/6 模块导入"
$out = & python -c "import agent, api, kb, hybrid, embedding; print('IMPORT_OK')" 2>&1
if ($out -match "IMPORT_OK") { Ok "5 个模块全部可导入" } else { No "导入失败：$out" }

# ---------- 3. 评测 ----------
Title "3/6 检索评测"
$eval = & python eval\compare.py 2>&1
$eval | Select-Object -Last 9 | ForEach-Object { "  $_" }
if ($eval -match "hybrid\s+17/18\s+94%") { Ok "混合检索 top1 94%" } else { No "评测结果不符合预期" }
if ($eval -match "18/18\s+100%") { Ok "top3 召回 100%" } else { No "top3 未达标" }

# ---------- 4. 命令行问答 ----------
Title "4/6 命令行问答"
$ans = & python agent.py "退款多久到账" 2>&1
$ans | Select-Object -Last 2 | ForEach-Object { "  $_" }
if ($ans -match "1 到 7 个工作日") { Ok "库内问题答对" } else { No "库内问答失败" }

$reject = & python agent.py "你们支持货到付款吗" 2>&1
if ($reject -match "没有|无法确认|不知道") { Ok "库外问题正确拒答" } else { No "库外问题没有拒答" }

# ---------- 5. API ----------
Title "5/6 HTTP 接口"

$port = 8010
while (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
    $port++
}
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

    $codes += Code @("-X", "POST", "$base/chat",
        "-H", "Content-Type: application/json", "--data-binary", "@$okFile")

    $codes += Code @("-X", "POST", "$base/chat",
        "-H", "Content-Type: application/json", "-H", "X-API-Key: verify-key",
        "--data-binary", "@$badFile")

    1..4 | ForEach-Object {
        $codes += Code @("-X", "POST", "$base/chat",
            "-H", "Content-Type: application/json", "-H", "X-API-Key: verify-key",
            "--data-binary", "@$okFile")
    }

    "  health=$($codes[0])  无key=$($codes[1])  缺字段=$($codes[2])  正常=$($codes[3]),$($codes[4]),$($codes[5])  超限=$($codes[6])"

    if ($codes[0] -eq "200") { Ok "/health 返回 200" } else { No "/health 异常" }
    if ($codes[1] -eq "401") { Ok "无 key 返回 401" } else { No "鉴权未生效" }
    if ($codes[2] -eq "422") { Ok "缺字段返回 422" } else { No "参数校验异常" }
    if ($codes[3] -eq "200" -and $codes[4] -eq "200" -and $codes[5] -eq "200") {
        Ok "3 次正常请求全部 200（422 未占用额度）"
    } else {
        No "限流把 422 也算进去了"
    }
    if ($codes[6] -eq "429") { Ok "第 4 次触发 429" } else { No "限流未生效" }
}
finally {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    Remove-Item $okFile, $badFile -ErrorAction SilentlyContinue
}

# ---------- 6. Git ----------
Title "6/6 Git 状态"
$commits = (& git rev-list --count HEAD 2>&1)
"  本地提交数：$commits"
$pending = (& git rev-list --count "origin/main..main" 2>&1)
if ($pending -eq "0") { Ok "与远端同步" } else { Write-Host "  [WARN] 有 $pending 个提交未推送，网络恢复后 git push" -ForegroundColor Yellow }

# ---------- 汇总 ----------
Write-Host "`n================================" -ForegroundColor Cyan
Write-Host "  通过 $pass 项，失败 $fail 项" -ForegroundColor $(if ($fail -eq 0) { "Green" } else { "Red" })
Write-Host "================================`n" -ForegroundColor Cyan
