# Local Deployment Guide (Windows 11 / Localhost Only)

RouteMind is engineered for **zero-cost, 100% local execution** (`127.0.0.1` loopback binding, CPU-compatible, zero commercial API keys).

---

## 1. Verified Host Environment

- **OS**: Windows 11 (`Intel Core i7-13620H`, 10 physical cores / 16 logical processors, 15.70 GB RAM, CPU-only inference)
- **Python**: `3.14.4` (`.venv\Scripts\python.exe`)
- **Node.js / npm**: `node v26.14.0` / `npm 11.14.1`
- **Local Runtime**: Ollama `0.40.21` (`http://127.0.0.1:11434`) with lightweight quantized models `qwen2.5:0.5b` (`Q4_K_M`) and `qwen2.5:1.5b` (`Q4_K_M`). `qwen3.5:4b` remains policy-excluded by default due to system RAM saturation.

---

## 2. Fresh Setup & Verification (PowerShell)

> **Windows Note**: Always invoke Python packaging through `.\.venv\Scripts\python.exe -m pip` (Windows Application Control may block standalone `pip.exe`), and never weaken OS execution policies globally.

```powershell
# 1. Verify environment prerequisites (Python venv, FastAPI deps, Node, Router v1, Frontend build, Ollama)
.\.venv\Scripts\python.exe scripts\launch.py check

# 2. Manual fresh install & production frontend build (policy-safe, no PowerShell bypass needed)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location frontend; npm ci; npm run build; Set-Location ..
```

> If your organization/system permits local `.ps1` execution or signed scripts, `.\scripts\check_environment.ps1` and `.\scripts\setup.ps1` automate the exact same steps without modifying Windows execution policies.

---

## 3. Starting & Stopping the Platform

### Single-Origin Production Mode (Recommended)
Serves the compiled Vite/React SPA (`frontend/dist`) and FastAPI control plane from one process (`127.0.0.1:8000`, `workers=1` to protect CPU scheduler ownership):

```powershell
# Cross-platform launcher:
.\.venv\Scripts\python.exe scripts\launch.py start
# Or manual server command:
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --workers 1
# Or permitted PowerShell wrapper: .\scripts\start.ps1
```
- Web UI: `http://127.0.0.1:8000`
- OpenAPI Docs: `http://127.0.0.1:8000/api/docs`
- Tracked PIDs are stored in `data/routemind_pids.json`; server logs go to `data/logs/`.

### Developer Hot-Reload Mode (`FastAPI :8000` + `Vite :5173`)
```powershell
.\.venv\Scripts\python.exe scripts\launch.py start --dev
```

### Clean Shutdown
Terminates strictly the RouteMind backend/frontend PIDs recorded in `data/routemind_pids.json`, leaving Ollama and unrelated host processes running cleanly:

```powershell
.\.venv\Scripts\python.exe scripts\launch.py stop
```

### Static Recorded Demo Preview (Without Ollama/FastAPI)
```powershell
.\.venv\Scripts\python.exe scripts\launch.py demo
```
Opens `http://127.0.0.1:4173` directly from `frontend/dist-demo/` (`VITE_DEMO_ONLY=true`), making zero localhost network requests.

---

## 4. Free Public Static Portfolio Hosting (`frontend/dist-demo/`)

Because `frontend/vite.demo.config.ts` compiles with `base: "./"` and `VITE_DEMO_ONLY=true`, the `frontend/dist-demo/` folder is 100% self-contained, issues **zero requests to FastAPI, Ollama, or visitor localhost**, and runs cleanly at ₹0 cost on free subdomains:

### Option A: GitHub Pages (`https://<username>.github.io/RouteMind/`)
1. On public repositories, GitHub Pages hosts static sites completely free (`100 GB`/month soft bandwidth limit, custom domains optional).
2. Add a GitHub Actions workflow (or publish `frontend/dist-demo/` contents to the `gh-pages` branch):
   - Build command: `cd frontend && npm ci && npm run build:demo`
   - Publish directory: `frontend/dist-demo`

### Option B: Cloudflare Pages (`https://<project>.pages.dev`)
1. Cloudflare Pages free tier includes unlimited static sites/bandwidth (`500` builds/month) with no credit card required and `*.pages.dev` free subdomains.
2. Either upload `frontend/dist-demo/` directly in Cloudflare Pages Dashboard (*Direct Upload*) or connect your GitHub repository with:
   - Root directory: `frontend`
   - Build command: `npm ci && npm run build:demo`
   - Build output directory: `dist-demo`
