$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pidFile = Join-Path $RepoRoot "data\routemind_pids.json"

if (-not (Test-Path $pidFile)) {
    Write-Host "[RouteMind Stop] No active PID tracking file found at $pidFile. Nothing to stop." -ForegroundColor Yellow
    exit 0
}

$raw = Get-Content -Path $pidFile -Raw -Encoding UTF8
$info = $raw | ConvertFrom-Json

function Stop-TrackedPid([Nullable[int]]$ProcId, [string]$Role) {
    if ($null -eq $ProcId -or $ProcId -le 0) { return }
    $proc = Get-Process -Id $ProcId -ErrorAction SilentlyContinue
    if ($null -eq $proc) {
        Write-Host "[RouteMind Stop] $Role PID $ProcId already exited." -ForegroundColor Gray
        return
    }
    $name = $proc.ProcessName.ToLowerInvariant()
    if ($name -notin @("python", "python3", "uvicorn", "node", "cmd")) {
        Write-Warning "[RouteMind Stop] Skipping PID $ProcId ($name) because process name does not match RouteMind."
        return
    }
    Stop-Process -Id $ProcId -Force -ErrorAction SilentlyContinue
    Write-Host "[RouteMind Stop] Stopped $Role PID $ProcId ($name)." -ForegroundColor Green
}

Stop-TrackedPid $info.backend_pid "backend"
Stop-TrackedPid $info.frontend_pid "frontend"
Stop-TrackedPid $info.demo_pid "demo-preview"

Remove-Item -Path $pidFile -Force -ErrorAction SilentlyContinue
Write-Host "[RouteMind Stop] Cleanup complete (Ollama and unrelated processes left untouched)." -ForegroundColor Cyan
