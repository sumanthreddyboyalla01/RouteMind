$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "[RouteMind Setup] Creating Python virtual environment .venv..." -ForegroundColor Cyan
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv" }
}

Write-Host "[RouteMind Setup] Installing Python dependencies via python -m pip (Windows Application Control safe)..." -ForegroundColor Cyan
& $venvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Python dependency installation failed." }

Write-Host "[RouteMind Setup] Installing frontend packages & building production bundle..." -ForegroundColor Cyan
Push-Location (Join-Path $RepoRoot "frontend")
try {
    if (Test-Path "package-lock.json") {
        npm ci
    } else {
        npm install
    }
    if ($LASTEXITCODE -ne 0) { throw "npm install failed." }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "Frontend production build failed." }
} finally {
    Pop-Location
}

Write-Host "[RouteMind Setup] Running environment verification..." -ForegroundColor Cyan
& (Join-Path $PSScriptRoot "check_environment.ps1")
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Setup finished with warnings (check output above)."
} else {
    Write-Host "[RouteMind Setup] Ready. Start with: .\scripts\start.ps1" -ForegroundColor Green
}
