# RouteMind User Guide

This guide covers everyday operation of the RouteMind local web control plane at `http://127.0.0.1:8000`.

---

## 1. Navigation Overview (11 Views)

1. **Overview**: Live engine health (`Ollama Online/Offline`), frozen router status (`31,683` parameters), system RAM headroom bar, active concurrency/queue slots, and recent live latency & resource trends.
2. **Inference Playground**:
   - Choose a routing policy (`switching_aware`, `small_first_fallback`, `neural_residency_fallback`, baselines `always_0.5b` / `always_1.5b`, or heuristics).
   - Toggle **SSE Streaming** + **Verified Buffered Stream**:
     - *Verified Buffered Stream ON*: buffers provisional tokens until deterministic checks & bounded fallback complete before finalizing output.
     - *Interactive Mode OFF*: streams raw candidate tokens as they arrive, then attaches final verification status cleanly without overwriting displayed tokens silently.
   - Click **Cancel Request** anytime during generation to trigger both client `AbortController.abort()` and `POST /api/v1/inference/cancel/{request_id}`.
   - Use **Policy Compare (2–4 Policies)** at the bottom to test identical prompts sequentially under controlled scheduling.
3. **Model Registry**: Displays discovered Ollama models, parameter counts, `Q4_K_M` quantization, SHA-256 digest alignment with `models/router/v1`, explicit load/unload actions (`POST /models/{id}/load`, `unload`), and the explicit policy exclusion badge for `qwen3.5:4b`.
4. **Hardware Monitor**: Continuous `psutil` & Windows process-tree telemetry showing total system RAM, available RAM, `ollama.exe` server RSS, active runner RSS, private memory estimates, and `ResourceGuard` safety margins.
5. **Routing Inspector**: Pre-flight inspection tool (`POST /api/v1/inference/explain`) showing feature extraction dimensions, embedding cache hit status, neural correctness/latency/memory predictions for each model, and feasibility filtering without executing an LLM call.
6. **Verification & Recovery**: Standalone sandbox testing (`POST /api/v1/verification/check`) for deterministic Arithmetic AST, JSON Schema, Extraction Entity Grounding (including the Phase 6 `INV-9042` wrapped-prose & conflicting-ID guards), Code AST syntax checks, and open-ended `UNCERTAIN` disclosures.
7. **Cache Management**: View hit rates and storage sizes for Exact Cache, Embedding Cache, and opt-in Guarded Semantic Cache, run the **Live 2-Call Exact-Repeat Speedup Demo**, or selectively purge cache layers via confirmation dialogs.
8. **Analytics**: Inspect sanitized historical request logs (filtered by model, policy, status, verification verdict, and cache hit), view latency/RAM line charts, and export CSV/JSON telemetry.
9. **Experiments & Benchmarks**: Browse allowlisted Phase 1–5 recorded evaluations, tables, and real Matplotlib diagnostic PNG/SVG charts.
10. **Settings**: Configure default timeouts, token budgets, recovery profiles, cache toggles, privacy opt-ins (`persist_response_cache_opt_in`, `telemetry_content_opt_in`), and UI theme (`Dark`/`Light`). Non-overridable `ResourceGuard` limits remain read-only.
11. **About & Architecture**: Summary of the 10-stage execution pipeline, neural router architecture, and explicit empirical & safety boundaries.

---

## 2. Recorded Demo Mode vs Live Mode

Clicking **Recorded Demo** in the top bar switches the UI into explicit read-only **RECORDED DEMO (READ-ONLY)** mode backed strictly by frozen Phase 3–5 artifacts (`results/router_phase3`, `results/live_benchmark_v4`, `results/adaptive_eval_v5`, `models/router/v1/metadata.json`). Live telemetry views clearly disclose when they require a live Ollama/FastAPI server rather than displaying synthetic placeholder metrics.
