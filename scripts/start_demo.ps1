param(
    [int]$Port = 4173
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$feDir = Join-Path $RepoRoot "frontend"

if (-not (Test-Path (Join-Path $feDir "dist\index.html"))) {
    Write-Host "[RouteMind Demo] Building frontend production bundle..." -ForegroundColor Cyan
    Push-Location $feDir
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

Write-Host "[RouteMind Demo] Starting read-only static preview at http://127.0.0.1:$Port ..." -ForegroundColor Cyan
Write-Host "[RouteMind Demo] NOTE: Toggle 'Demo Mode' in the header banner to inspect frozen Phase 3-5 experiment bundles without Ollama." -ForegroundColor Yellow

$proc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList @("run", "preview", "--", "--port", "$Port") `
    -WorkingDirectory $feDir `
    -RedirectStandardOutput (Join-Path $logDir "demo.stdout.log") `
    -RedirectStandardError (Join-Path $logDir "demo.stderr.log") `
    -PassThru `
    -WindowStyle Hidden

@{
    started_at_utc = (Get-Date).ToUniversalTime().ToString("o")
    demo_pid = $proc.Id
    demo_url = "http://127.0.0.1:$Port"
} | ConvertTo-Json | Set-Content -Path $pidFile -Encoding UTF8

Start-Sleep -Seconds 2
Write-Host "[RouteMind Demo] Preview server running at http://127.0.0.1:$Port (PID=$($proc.Id)). Stop with .\scripts\stop.ps1" -ForegroundColor Green
