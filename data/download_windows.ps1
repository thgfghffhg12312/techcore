# TechCore-600M verified-source fetcher (Windows PowerShell).
# Examples:
#   .\download_windows.ps1 --list
#   .\download_windows.ps1 --profile core
#   .\download_windows.ps1 --source docs-rust-book
#   $env:HF_TOKEN="hf_xxx"; .\download_windows.ps1 --profile full --cloud hf --hf-repo USER/techcore-raw
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:PYTHON) { $env:PYTHON } else { "python" }

try {
    & $Python --version *> $null
} catch {
    Write-Error "Python not found. Install Python 3.9+ and add it to PATH (or set PYTHON env var)."
    exit 127
}

& $Python (Join-Path $ScriptDir "techcore_fetch.py") @Rest
exit $LASTEXITCODE
