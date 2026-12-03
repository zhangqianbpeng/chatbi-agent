# Install LangChain / LangGraph and verify.
# Usage (in project root):
#   powershell -ExecutionPolicy Bypass -File scripts\install_frameworks.ps1
#
# Compatible with Windows PowerShell 5.1 (no here-strings, ASCII only).

$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
Write-Host "Project: $root" -ForegroundColor Cyan

$py = "D:\Anaconda\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Write-Host "Python : $py" -ForegroundColor Cyan
& $py -c "import sys; print('version', sys.version.split()[0])"

$pydBefore = & $py -c "import pydantic; print(pydantic.VERSION)" 2>$null
Write-Host "pydantic before: $pydBefore"

$mirrors = @(
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple",
    "https://pypi.org/simple"
)
$packages = @(
    "langchain-core>=0.3,<1.0",
    "langchain-openai>=0.2,<1.0",
    "langgraph>=0.2,<1.0",
    # langsmith 0.16.x 把 FeedbackConfigSchema 改名了，但自己的 schemas.py 还在引用旧名，
    # 导致 import 直接 NameError。langchain-core 0.3.x 是按 0.3.x 写的，钉死。
    "langsmith>=0.3.45,<0.4",
    # LlamaIndex：OpenAILike 才能接 DeepSeek 这类非 OpenAI 模型
    "llama-index-core>=0.11",
    "llama-index-llms-openai>=0.2",
    "llama-index-llms-openai-like>=0.2",
    "sqlalchemy>=2.0"
)

$installed = $false
foreach ($m in $mirrors) {
    Write-Host ""
    Write-Host "--- mirror: $m ---" -ForegroundColor Yellow
    & $py -m pip install --no-warn-script-location -i $m @packages
    if ($LASTEXITCODE -eq 0) { $installed = $true; break }
    Write-Host "failed, try next mirror" -ForegroundColor DarkYellow
}

if (-not $installed) {
    Write-Host ""
    Write-Host "INSTALL FAILED. Try manually:" -ForegroundColor Red
    Write-Host "  $py -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple langchain-core langchain-openai langgraph"
    exit 1
}

Write-Host ""
Write-Host "=== verify import ===" -ForegroundColor Green
& $py scripts\check_imports.py
$verify = $LASTEXITCODE

$pydAfter = & $py -c "import pydantic; print(pydantic.VERSION)" 2>$null
if ($pydBefore -ne $pydAfter) {
    Write-Host ""
    Write-Host "WARNING: pydantic changed $pydBefore -> $pydAfter" -ForegroundColor Yellow
    Write-Host "  rollback: $py -m pip install pydantic==$pydBefore" -ForegroundColor Yellow
}

if ($verify -ne 0) {
    Write-Host ""
    Write-Host "Some imports failed. Send the errors above." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "=== compare: native vs langchain vs llamaindex ===" -ForegroundColor Green
& $py -m eval.compare --all

Write-Host ""
Write-Host "Done. Later you can run:" -ForegroundColor Cyan
Write-Host "  $py -m eval.compare --all"
