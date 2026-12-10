# RouteMind Phase 4 Command-Line Interface Guide

All commands run locally inside the project `.venv` with zero external API keys.

## 1. System Hardware, Guard & Cache Status

```powershell
.\.venv\Scripts\python.exe -m backend.cli status
.\.venv\Scripts\python.exe -m backend.cli status --json
```

Displays host RAM, CPU cores/utilization, CPU-only/GPU probe status, loaded Ollama models, `ResourceGuard` headroom status, scheduler active/queue counts, and 2-tier embedding cache hit statistics.

## 2. Live Candidate Registry & Operational Metrics

```powershell
.\.venv\Scripts\python.exe -m backend.cli models
.\.venv\Scripts\python.exe -m backend.cli models --json
```

Inspects local Ollama availability, digest verification against the frozen router catalog, default exclusions (`qwen3.5:4b`), model health, and live runtime latency/load statistics from `OnlinePerformanceRegistry`.

## 3. Routing Decision Explanation (Dry-Run Without Generation)

```powershell
.\.venv\Scripts\python.exe -m backend.cli explain --query "Extract all names from this paragraph." --policy switching-aware
```

Prints calibrated correctness probabilities, expected generation latency, estimated switching/transition latency, predicted private RAM demand, utility scores, and any excluded candidates. *(Predictions are estimated scores, not verified response accuracy.)*

## 4. Single-Request Live Inference

```powershell
.\.venv\Scripts\python.exe -m backend.cli generate --policy latency-first --query "What is 24 multiplied by 16?" --stream
```

Supported `--policy` values: `balanced`, `quality-first`, `latency-first`, `memory-first`, `confidence-abstention`, `switching-aware`, `always-0.5b`, `always-1.5b`, `query-length-heuristic`, `resource-aware-heuristic`, plus Phase 5 adaptive/verified policies: `verified`, `adaptive`, `resident-first`, `small-first-verified`, `small-first-fallback`, `neural-verified`, `neural-residency-fallback`, `verification-deterministic`, `cache-enabled-adaptive`.

## 4b. Phase 5 Verification, Fallback & Caching Commands

```powershell
# Standalone deterministic response verification (never touches benchmark ground truth)
.\.venv\Scripts\python.exe -m backend.cli verify --query "What is 12 multiplied by 8?" --response "96"

# Adaptive verified generation with execution trace and shared retry budget
.\.venv\Scripts\python.exe -m backend.cli generate --query "Extract the invoice number from INV-9042." --policy adaptive --max-attempts 2 --trace

# Inspect or clear exact, semantic, and embedding caches
.\.venv\Scripts\python.exe -m backend.cli cache status
.\.venv\Scripts\python.exe -m backend.cli cache clear
```

## 5. Interactive Local Streaming Chat

```powershell
.\.venv\Scripts\python.exe -m backend.cli chat --policy balanced
```

Streams live tokens from the dynamically selected local model, handles `Ctrl+C` cancellation safely, and reports selected model, total end-to-end latency, and process-tree private memory after each turn. Type `/exit` to quit.

## 6. Bounded Live Orchestration Benchmarks

```powershell
# CLI quick benchmark
.\.venv\Scripts\python.exe -m backend.cli benchmark --policy latency-first switching-aware --limit 10 --run-workloads

# Full resumable cross-policy benchmark runner
.\.venv\Scripts\python.exe -m benchmarks.live_runner --limit 30 --seed 7777 --output-dir results\live_benchmark_v4 --run-workloads
```

## 7. Launching the Phase 6 Web Platform

```powershell
# Start single-origin FastAPI control plane + built React UI (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe scripts\launch.py start
# Or if local PowerShell scripts are permitted: .\scripts\start.ps1

# Stop only tracked RouteMind processes cleanly (leaves Ollama untouched)
.\.venv\Scripts\python.exe scripts\launch.py stop
```

See [docs/LOCAL_DEPLOYMENT.md](LOCAL_DEPLOYMENT.md) for development hot-reload (`-Dev`) and static Recorded Demo preview (`start_demo.ps1`).
