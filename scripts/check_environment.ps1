param(
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$checks = [ordered]@{}

# 1. Python venv
$venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPy) {
    $pyVer = & $venvPy --version 2>&1
    $checks["python_venv"] = @{ ok = $true; detail = "$pyVer ($venvPy)" }
} else {
    $checks["python_venv"] = @{ ok = $false; detail = "Missing .venv\Scripts\python.exe" }
}

# 2. FastAPI + Uvicorn import check
if (Test-Path $venvPy) {
    & $venvPy -c "import fastapi, uvicorn, psutil, numpy" 2>$null
    $checks["backend_deps"] = @{ ok = ($LASTEXITCODE -eq 0); detail = if ($LASTEXITCODE -eq 0) { "fastapi, uvicorn, psutil, numpy importable" } else { "Missing backend packages in .venv" } }
}

# 3. Node.js & npm
$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
if ($nodeCmd) {
    $nodeVer = & node --version
    $npmVer = & npm --version
    $checks["node_npm"] = @{ ok = $true; detail = "node $nodeVer / npm $npmVer" }
} else {
    $checks["node_npm"] = @{ ok = $false; detail = "Node.js not found in PATH" }
}

# 4. Frozen Router Artifacts
$routerMeta = Join-Path $RepoRoot "models\router\v1\metadata.json"
$checks["router_v1"] = @{ ok = (Test-Path $routerMeta); detail = if (Test-Path $routerMeta) { "models/router/v1 present" } else { "Missing models/router/v1/metadata.json" } }

# 5. Frontend Build
$distIdx = Join-Path $RepoRoot "frontend\dist\index.html"
$checks["frontend_dist"] = @{ ok = (Test-Path $distIdx); detail = if (Test-Path $distIdx) { "frontend/dist/index.html built" } else { "Not built yet (run setup.ps1 or npm run build)" } }

# 6. Local Ollama service + lightweight models (non-fatal notice)
try {
    $resp = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 3
    $names = @($resp.models | ForEach-Object { $_.name })
    $has05 = $names -contains "qwen2.5:0.5b"
    $has15 = $names -contains "qwen2.5:1.5b"
    $checks["ollama"] = @{ ok = $true; detail = "Reachable on 127.0.0.1:11434; models=$($names -join ', '); 0.5b=$has05, 1.5b=$has15" }
} catch {
    $checks["ollama"] = @{ ok = $false; detail = "Ollama offline on 127.0.0.1:11434 (App launches in degraded/Recorded Demo mode)" }
}

if (-not $Quiet) {
    Write-Host "=== RouteMind Environment Check ($RepoRoot) ===" -ForegroundColor Cyan
    foreach ($k in $checks.Keys) {
        $entry = $checks[$k]
        $badge = if ($entry.ok) { "[OK]" } else { "[WARN]" }
        $color = if ($entry.ok) { "Green" } else { "Yellow" }
        Write-Host ("{0,-7} {1,-16} {2}" -f $badge, $k, $entry.detail) -ForegroundColor $color
    }
}

$coreOk = $checks["python_venv"].ok -and $checks["backend_deps"].ok -and $checks["router_v1"].ok
if (-not $coreOk) {
    exit 1
}
exit 0
