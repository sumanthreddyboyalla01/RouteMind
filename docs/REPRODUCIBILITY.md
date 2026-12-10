# RouteMind Reproducibility & Verification Guide (`v1.0.0-rc.1`)

All experiments, builds, and tests operate locally with **₹0 budget** and zero paid APIs.

---

## 1. Software & Environment Prerequisites

- **OS**: Windows 11 (or Linux/macOS with compatible Python + Node + Ollama)
- **Python**: `3.14.4` (virtual environment `.venv\Scripts\python.exe`)
- **Node.js / npm**: `v26.14.0` / `11.14.1`
- **Ollama**: `0.40.21` running locally at `http://127.0.0.1:11434`

```powershell
# Pull required lightweight open-weight models
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:1.5b
```

---

## 2. Clean Dependency Installation (Policy-Compliant)

> **Windows Application Control Note**: Use `python -m pip` (standalone `pip.exe` may be blocked) and `@rollup/wasm-node` cleanly via `frontend/package.json`. Do not weaken OS execution policies.

```powershell
# Runtime-only serving installation:
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt

# Or full training, plotting & benchmark stack:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Frontend dependencies & builds:
Set-Location frontend
npm ci
npm run build        # Production build (frontend/dist)
npm run build:demo   # Static portfolio demo (frontend/dist-demo)
Set-Location ..
```

---

## 3. Verification Checksums (`models/router/v1/` & `routemind_final_v7`)

```powershell
# Verify frozen Phase 3 router artifact SHA-256 checksums:
.\.venv\Scripts\python.exe -c "from pathlib import Path; from backend.routing.live_policy import verify_router_bundle_integrity; print(verify_router_bundle_integrity(Path('models/router/v1')))"

# Re-generate/verify routemind_final_v7 corpus integrity & zero leakage:
.\.venv\Scripts\python.exe -m benchmarks.final_workloads
```

---

## 4. Reproducing Phase 7 Experiments

```powershell
# Stage 1 Dev Pilot (11 queries x 5 policies)
.\.venv\Scripts\python.exe -m benchmarks.final_runner --stage dev_pilot --limit 11 --seed 7100

# Stage 4 Independent Paired Final Evaluation (99 stratified queries x 7 policies, resumable)
.\.venv\Scripts\python.exe -m benchmarks.final_runner --stage final_eval --limit 99 --seed 7200

# Stage 5 Cache Repeat Mix (0%, 25%, 50%, 75%) & Live Serving Bursts / 50-Req Sustained
.\.venv\Scripts\python.exe -m benchmarks.final_runner --stage cache_mix
.\.venv\Scripts\python.exe -m benchmarks.final_runner --stage serving

# Task I & J Ablation Suites + Publication Plots
.\.venv\Scripts\python.exe -m benchmarks.phase7_embedding_ablation
.\.venv\Scripts\python.exe -m benchmarks.phase7_plots
```

---

## 5. Starting & Testing Locally

```powershell
# Cross-platform launcher (zero PowerShell bypass flags):
.\.venv\Scripts\python.exe scripts\launch.py check
.\.venv\Scripts\python.exe scripts\launch.py start
.\.venv\Scripts\python.exe scripts\launch.py stop

# Static demo preview without Ollama/FastAPI:
.\.venv\Scripts\python.exe scripts\launch.py demo

# Complete automated test suites:
.\.venv\Scripts\python.exe -m pytest tests\unit tests\integration -v
Set-Location frontend; npm run lint; npm test; Set-Location ..
```
