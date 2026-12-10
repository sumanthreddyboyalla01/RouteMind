param(
    [switch]$Dev,
    [int]$Port = 8000,
    [int]$HealthTimeoutSeconds = 30
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    throw "Virtual environment missing at $venvPy. Run .\scripts\setup.ps1 first."
}

$distIdx = Join-Path $RepoRoot "frontend\dist\index.html"
if (-not $Dev -and -not (Test-Path $distIdx)) {
    Write-Host "[RouteMind] Building frontend production bundle..." -ForegroundColor Cyan
    Push-Location (Join-Path $RepoRoot "frontend")
    try {
        npm run build
        if ($LASTEXITCODE -ne 0) { throw "npm run build failed." }
    } finally {
        Pop-Location
    }
}

$dataDir = Join-Path $RepoRoot "data"
if (-not (Test-Path $dataDir)) { New-Item -ItemType Directory -Path $dataDir -Force | Out-Null }
$pidFile = Join-Path $dataDir "routemind_pids.json"
$logDir = Join-Path $dataDir "logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir -Force | Out-Null }

# Check if already listening cleanly
try {
    $existing = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/v1/health" -Method Get -TimeoutSec 2
    Write-Host "[RouteMind] Backend already active on http://127.0.0.1:$Port (status=$($existing.status)). Use .\scripts\stop.ps1 before restarting." -ForegroundColor Yellow
    exit 0
} catch {
    # Not running yet
}

Write-Host "[RouteMind] Launching FastAPI backend (single-worker CPU-safe binding on 127.0.0.1:$Port)..." -ForegroundColor Cyan
$backendOut = Join-Path $logDir "backend.stdout.log"
$backendErr = Join-Path $logDir "backend.stderr.log"
$backendProc = Start-Process -FilePath $venvPy `
    -ArgumentList @("-m", "uvicorn", "backend.api.main:app", "--host", "127.0.0.1", "--port", "$Port", "--workers", "1") `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $backendOut `
    -RedirectStandardError $backendErr `
    -PassThru `
    -WindowStyle Hidden

$tracked = [ordered]@{
    started_at_utc = (Get-Date).ToUniversalTime().ToString("o")
    backend_pid = $backendProc.Id
    backend_url = "http://127.0.0.1:$Port"
    frontend_pid = $null
    frontend_url = $null
}

if ($Dev) {
    Write-Host "[RouteMind] Launching Vite dev server on http://127.0.0.1:5173..." -ForegroundColor Cyan
    $feOut = Join-Path $logDir "frontend.stdout.log"
    $feErr = Join-Path $logDir "frontend.stderr.log"
    $feProc = Start-Process -FilePath "npm.cmd" `
        -ArgumentList @("run", "dev") `
        -WorkingDirectory (Join-Path $RepoRoot "frontend") `
        -RedirectStandardOutput $feOut `
        -RedirectStandardError $feErr `
        -PassThru `
        -WindowStyle Hidden
    $tracked.frontend_pid = $feProc.Id
    $tracked.frontend_url = "http://127.0.0.1:5173"
}

$tracked | ConvertTo-Json | Set-Content -Path $pidFile -Encoding UTF8

# Wait for /api/v1/health
$deadline = (Get-Date).AddSeconds($HealthTimeoutSeconds)
$healthy = $false
while ((Get-Date) -lt $deadline) {
    if ($backendProc.HasExited) {
        Write-Error "Backend process exited unexpectedly (code $($backendProc.ExitCode)). Check $backendErr"
        exit 1
    }
    try {
        $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/v1/health" -Method Get -TimeoutSec 2
        if ($h.status) {
            $healthy = $true
            break
        }
    } catch {
        Start-Sleep -Milliseconds 500
    }
}

if (-not $healthy) {
    Write-Error "Backend failed health check within $HealthTimeoutSeconds seconds. Check $backendErr"
    exit 1
}

Write-Host "[RouteMind] Online at http://127.0.0.1:$Port (OpenAPI docs: http://127.0.0.1:$Port/api/docs)" -ForegroundColor Green
if ($Dev) {
    Write-Host "[RouteMind] Vite Dev UI at http://127.0.0.1:5173" -ForegroundColor Green
}
Write-Host "[RouteMind] Stop safely anytime using: .\scripts\stop.ps1" -ForegroundColor Gray
