<#
.SYNOPSIS
    Starts both the FastAPI backend (port 8000) and Next.js frontend (port 3000)
    in separate PowerShell windows using the project root relative to this script.
#>
$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at $VenvPython. Please run setup first."
    exit 1
}

# Ensure Node.js is on PATH for the child window
$NodeDir = Join-Path $env:LOCALAPPDATA "Programs\nodejs"
$PathUpdate = ""
if (Test-Path $NodeDir) {
    $PathUpdate = "`$env:PATH = '$NodeDir;' + `$env:PATH;"
}

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$BackendCmd = "Set-Location '$RepoRoot'; `$env:PYTHONPATH = '$RepoRoot'; & '$VenvPython' -m uvicorn api.app.main:app --reload --port 8000 --host 127.0.0.1"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $BackendCmd

Write-Host "Starting Next.js frontend on http://localhost:3000 ..." -ForegroundColor Cyan
$FrontendCmd = "$PathUpdate Set-Location '$RepoRoot\web'; npm.cmd run dev"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $FrontendCmd

Write-Host ""
Write-Host "Both servers are starting:" -ForegroundColor Green
Write-Host "  Backend API : http://127.0.0.1:8000  (health: /health, ready: /ready)"
Write-Host "  Frontend UI : http://localhost:3000"
Write-Host ""
Write-Host "Tip: First backend load warms up DistilBERT (~10-20s)." -ForegroundColor Yellow
