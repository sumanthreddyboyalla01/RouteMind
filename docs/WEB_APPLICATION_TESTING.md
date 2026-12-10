# RouteMind Web Application Testing & Phase 6 Validation

## 1. Backend API & Phase 5 Audit Regression Tests

- **Phase 5 Audit & Verification Tests** ([test_phase5_adaptive.py](file:///d:/Project2/tests/unit/test_phase5_adaptive.py)):
  - Verifies the Phase 6 `ExtractionVerifier` fixes for wrapped conversational prose (`"The invoice number provided is INV-9042."` -> `VERIFIED`), conflicting identifiers (`"INV-9042 or INV-9999"` -> `INVALID`), missing identifiers (`INVALID`), negated identifiers (`INVALID`), unsupported entity types (`UNCERTAIN`), and empty source text (`UNSUPPORTED`).
  - Verifies `adaptive_reporting.py` verification coverage & precision/recall metrics (e.g., Phase 5 confusion accounting).
- **Phase 6 FastAPI Unit Tests** ([test_phase6_api.py](file:///d:/Project2/tests/unit/test_phase6_api.py)):
  - Tests `/api/v1/health`, `/hardware`, `/models`, `/models/qwen3.5:4b/load` (`403` policy exclusion), `/inference/generate`, `/inference/explain`, `/verification/check`, `/inference/stream` SSE event ordering, `/cache/status` & `/cache/clear`, `/analytics/summary` & sanitized `/analytics/export`, path traversal blocking on `/experiments/..`, localhost host/origin checks, `128 KB` body limits (`413`), and settings validation & non-overridable `ResourceGuard` boundaries.
- **Live FastAPI + Ollama Integration Test** ([test_phase6_live_api.py](file:///d:/Project2/tests/integration/test_phase6_live_api.py)):
  - Tests real end-to-end HTTP `POST /api/v1/inference/generate` against local Ollama including live `"Extract the invoice number from INV-9042."` verified as `VERIFIED` and repeat exact-memory cache speedup.

---

## 2. Frontend Component & Unit Tests

Implemented with Vitest + React Testing Library + JSDOM ([app.test.tsx](file:///d:/Project2/frontend/src/__tests__/app.test.tsx)):

- Navigation across all 11 sidebar routes (`Overview`, `Inference Playground`, `Model Registry`, `Hardware Monitor`, `Routing Inspector`, `Verification & Recovery`, `Cache Management`, `Analytics`, `Experiments & Benchmarks`, `Settings`, `About & Architecture`).
- Honest `Backend Offline` banner when FastAPI is unreachable and explicit `RECORDED DEMO (READ-ONLY)` toggle state.
- SSE streaming frame parsing & UI updates in `PlaygroundPage`.
- `VerificationEngine` sandbox trigger (`Run VerificationEngine`).
- Confirmation dialog enforcement before destructive `CachePage` clear actions.
- Settings update flow (`PATCH /api/v1/settings`).

Run commands inside `frontend/`:

```powershell
npm run lint
npm run build
npm test
```

---

## 3. End-to-End Live Browser Validation (Playwright)

Automated script: [verify_live_ui.mjs](file:///d:/Project2/frontend/e2e/verify_live_ui.mjs) executed headless Chrome against live `http://127.0.0.1:8000` (single-origin FastAPI serving `frontend/dist` with live Ollama):

| Workflow | Observed Outcome | Screenshot |
|---|---|---|
| Overview Desktop (1440px) | `Ollama Online (0.40.21)`, `Router v1 Active (31,683 params)`, 0 horizontal overflow, load `1083 ms` | [01_overview_desktop.png](file:///d:/Project2/docs/screenshots/01_overview_desktop.png) |
| Playground Arithmetic (`24 * 16`) | `qwen2.5:0.5b` streamed answer containing `384`, `VERIFIED (arithmetic_exact)`, `3435.4 ms` | [02_playground_arithmetic_verified.png](file:///d:/Project2/docs/screenshots/02_playground_arithmetic_verified.png) |
| Playground Extraction (`INV-9042`) | Initial invalid attempt recovered via bounded `llm_retry` (`2 attempts, 0 switches`) -> `VERIFIED (source_extraction_grounding)` | [03_playground_extraction_verified.png](file:///d:/Project2/docs/screenshots/03_playground_extraction_verified.png) |
| Playground Adaptive Recovery & Cancel | Tested `small_first_fallback` JSON flow & live `AbortController` `Cancel Request` cleanly (`ERR_ABORTED`) | [03b_playground_adaptive_trace.png](file:///d:/Project2/docs/screenshots/03b_playground_adaptive_trace.png) |
| Model Registry | Listed `qwen2.5:0.5b`, `qwen2.5:1.5b` (`Digest Status: verified`), and excluded `qwen3.5:4b` | [04_models_registry.png](file:///d:/Project2/docs/screenshots/04_models_registry.png) |
| Hardware Monitor | Live host RAM, CPU cores, process-tree RSS/private memory & `ResourceGuard` bounds | [05_hardware_monitor.png](file:///d:/Project2/docs/screenshots/05_hardware_monitor.png) |
| Routing Inspector | Pre-flight `Explain Routing Decision` estimates cleanly separated from verified truth | [06_routing_inspector.png](file:///d:/Project2/docs/screenshots/06_routing_inspector.png) |
| Cache 2-Call Exact-Repeat Demo | Call #1 `720.5 ms` (`miss`) -> Call #2 `0.4 ms` (`exact_memory_hit`, `1755.6x` identical repeat speedup) | [07_cache_2call_speedup.png](file:///d:/Project2/docs/screenshots/07_cache_2call_speedup.png) |
| Analytics & Experiments | Sanitized SHA/length history + Phase 5 benchmark table & 4 loaded PNG diagnostic plots | [08_analytics_sanitized.png](file:///d:/Project2/docs/screenshots/08_analytics_sanitized.png), [09_experiments_phase5.png](file:///d:/Project2/docs/screenshots/09_experiments_phase5.png) |
| Responsive (768px / 390px) & Demo | 0 horizontal overflow on desktop/tablet/mobile; working drawer & `RECORDED DEMO (READ-ONLY)` banner | [10_mobile_drawer.png](file:///d:/Project2/docs/screenshots/10_mobile_drawer.png) |

Browser runtime diagnostics across live navigation: **0 JS `console.error` events**, **0 uncaught `pageerror` exceptions**, and only the intentional aborted stream request from `Cancel Request`.
