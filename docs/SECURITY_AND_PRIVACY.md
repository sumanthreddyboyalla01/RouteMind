# Security, Privacy, and Local Execution Posture

RouteMind is built as a local-first AI infrastructure platform (`http://127.0.0.1:8000`) with zero external SaaS inference calls, zero API keys, and conservative defaults across networking, storage, verification, and resource safety.

---

## 1. Local Binding & Request Validation ([middleware.py](file:///d:/Project2/backend/api/middleware.py), [schemas.py](file:///d:/Project2/backend/api/schemas.py))

- **Loopback Binding Only**: FastAPI binds strictly to `127.0.0.1` (`--workers 1`) and never exposes `0.0.0.0` or external LAN/internet listeners by default.
- **Host & Origin Enforcement**: `LocalSecurityMiddleware` rejects non-loopback `Host` headers (`127.0.0.1`, `localhost`, `[::1]`) with `HTTP 403` and blocks cross-origin state-changing browser requests (`POST`/`PATCH`/`DELETE`/`PUT`) from untrusted `Origin` values (`HTTP 403`).
- **CORS Restrictions**: Restricted strictly to `http://127.0.0.1:8000`, `http://localhost:8000`, `http://127.0.0.1:5173`, `http://localhost:5173`, `http://127.0.0.1:4173`, `http://localhost:4173`.
- **Input & Payload Bounds**: Enforces a hard `128 KB` (`131,072` bytes) HTTP request body limit (`HTTP 413`), prompt character caps (`8,000` chars), bounded token caps (`16–512`), bounded deadlines (`2–180 s`), and sliding-window compute rate limits (`HTTP 429`).
- **Response Security Headers**: Sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/api/` responses.
- **Sanitized Server Errors**: Unhandled exceptions return generic HTTP 500 JSON responses without filesystem paths, stack traces, or local environment variables.

---

## 2. Filesystem & Execution Safety

- **No Path Traversal**: All dynamic route identifiers (`experiment_id`, `plot_name`, `model_id`, `request_id`) pass `validate_safe_identifier()` ([schemas.py](file:///d:/Project2/backend/api/schemas.py)) rejecting `..`, slashes, and disallowed characters. Experiment artifacts and diagnostic plots are resolved exclusively from an explicit allowlist (`_EXPERIMENT_CATALOG` in [experiments.py](file:///d:/Project2/backend/api/routes/experiments.py)).
- **No Arbitrary Code Execution**: Neither `VerificationEngine` nor backend routes execute LLM-generated Python code (`CodeVerifier` uses `ast.parse` only) or unrestricted `eval()` (`ArithmeticVerifier` uses a bounded AST whitelist).
- **No Arbitrary Shell / Model Download Endpoints**: No API route installs external models, triggers `ollama pull`, modifies OS firewall/execution policies, or runs shell commands.
- **No `dangerouslySetInnerHTML`**: Frontend JSX renders model responses and diagnostics strictly via React text escaping.

---

## 3. Privacy-Preserving Telemetry & Caching

- **Response Content Persistence Disabled by Default**: `ExactResponseCache` keeps disk SQLite content persistence `OFF` (`persist_response_content: false`) unless the user explicitly enables it in Settings.
- **Prompt/Response Telemetry Redacted by Default**: `LiveTelemetryLogger` stores metadata, SHA-256 query hashes, character counts, timings, and `ResourceGuard` events. `analytics.py` explicitly strips `opt_in_query_text` and `opt_in_response_text` across `/analytics/requests` and `/analytics/export` unless explicitly opted in.
- **Semantic Cache Disabled by Default**: Kept disabled unless enabled per request/setting to prevent unintended semantic answer reuse.

---

## 4. Non-Overridable Hardware Protection

`ResourceGuard` safety bounds (`min_available_ram_mb`, `min_available_ram_loaded_mb`, `max_ram_percent`, `critical_ram_percent`, `safety_margin_mb`) cannot be weakened or bypassed from `/api/v1/settings` or the frontend UI. `qwen3.5:4b` remains policy-excluded (`HTTP 403`) by default due to Phase 1 RAM saturation (`98.4%`).

> **Public Deployment Note**: RouteMind is designed strictly for single-user local workstation deployment. Exposing it publicly or multi-tenant would require authentication, per-tenant isolation, persistent TLS reverse-proxying, and dedicated OS sandboxing outside Phase 6 scope.

---

## 5. Phase 7 Security, Startup & Dependency Audits (`v1.0.0-rc.1`)

- **Removal of ExecutionPolicy Bypass Flags**: Removed all `powershell -ExecutionPolicy Bypass` examples from `README.md`, `scripts/setup.ps1`, `docs/CLI_GUIDE.md`, and `docs/LOCAL_DEPLOYMENT.md`. Added cross-platform policy-compliant `scripts/launch.py` (`check`, `start`, `demo`, `stop`) alongside direct `python -m uvicorn` / `npm` startup paths.
- **OS Control Preservation (`_DirectTorchMiniLM` & `@rollup/wasm-node`)**: Preserved Windows Application Control strictly untouched; replaced blocked native binary dependencies (`regex._regex.pyd` in `transformers` and native Rollup binaries in `frontend`) with pure local `torch`+`tokenizers`+`safetensors` and `@rollup/wasm-node` respectively.
- **Static & Runtime HTTP Guard Verification**: Tested DNS-rebinding `Host` header rejection (`HTTP 403`), unauthorized cross-origin state-changing POST rejection (`HTTP 403`), oversized request-body bounds (`128 KB`), path-traversal experiment/model identifier sanitization, and non-overridable `ResourceGuard` enforcement in `tests/unit/test_phase7_security_and_routing.py`.
- **Dependency Hygiene**: Audited `frontend/` production dependencies via `npm audit --omit=dev` (`46` production dependencies, `0` vulnerabilities). Remaining 3 advisories in `npm audit` reside strictly in dev-only `vitest` (`@vitest/mocker`, `tinypool`). Executed secret/path leak sweeps across source/docs/public bundle (`0` private credential or host path leaks).
