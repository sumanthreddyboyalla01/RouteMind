# Release Checklist — RouteMind `v1.0.0`

- [x] **Phase 8 Experimental Integrity Audit**: `99`-query subset (`90` objective) disclosed, `Final = Initial + Recovered − Damaged` reconciled, Holm-Bonferroni vs raw p-values & non-inferiority bounds distinguished, Phase 3 ablation marked exploratory.
- [x] **Frozen Phase 3 Model Integrity**: `models/router/v1/` SHA-256 manifest verified intact (`valid: True`, `frozen_lock_valid: True`, `0` mismatched files); `allow_pickle=False` enforced on live NumPy loading.
- [x] **Phase 7 Dataset Frozen & Audited**: `routemind_final_v7` (`300` unique queries: `102` dev / `198` eval) verified (`0` internal duplicates, `0` overlap with Phases 1–6, `0` dev/eval near-duplicates).
- [x] **License & Attribution Review**: Added [LICENSE](file:///d:/Project2/LICENSE), [THIRD_PARTY_NOTICES.md](file:///d:/Project2/THIRD_PARTY_NOTICES.md), and [DATASET_LICENSES.md](file:///d:/Project2/DATASET_LICENSES.md); excluded `datasets/raw/*.jsonl` via `.gitignore`.
- [x] **Security & Policy Audit**:
  - Removed all `-ExecutionPolicy Bypass` flags from docs and scripts; added cross-platform [launch.py](file:///d:/Project2/scripts/launch.py).
  - Verified DNS-rebinding `Host` rejection (`403`), `Origin: null` CSRF rejection (`403`), `128 KB` payload cap (`413`), path traversal blocking (`400`/`404`), `qwen3.5:4b` exclusion (`403`), offline `503` without mock substitution, cross-namespace cache isolation, and zero leaked secrets/user paths.
- [x] **Clean Installation & Dependency Validation**:
  - Fresh isolated `.venv-clean` + `requirements-runtime.txt` installed and live-tested with FastAPI + Ollama (`200 VERIFIED`) plus graceful `heuristic_fallback`; `npm ci` + builds passed cleanly.
  - Audited npm (`npm audit --omit=dev`: `0` vulnerabilities across 46 production packages; `3` dev-only advisories isolated inside `vitest` / `@vitest/mocker` / `tinypool`).
  - Configured official WASM Rollup (`@rollup/wasm-node@4.70.2`) for clean Windows Application Control compatibility.
- [x] **Frontend Optimization & Static Portfolio Build**:
  - Route-level `React.lazy()` + `<Suspense>` + manual vendor chunking reduced initial JS entry chunk from `751.49 kB` (`210.54 kB` gzip) -> **`229.88 kB` (`71.94 kB` gzip)** (`-69.4%` raw).
  - Dedicated `npm run build:demo` (`frontend/dist-demo/`, `base: "./"`) starts directly in `RECORDED DEMO` mode with genuine trace replays, embedded screenshots/plots, and zero localhost requests.
- [x] **Career & Portfolio Documentation Suite**: Prepared [README.md](file:///d:/Project2/README.md), [RESUME_BULLETS.md](file:///d:/Project2/docs/RESUME_BULLETS.md), [PORTFOLIO_CASE_STUDY.md](file:///d:/Project2/docs/PORTFOLIO_CASE_STUDY.md), [DEMO_VIDEO_SCRIPT.md](file:///d:/Project2/docs/DEMO_VIDEO_SCRIPT.md), [LINKEDIN_PROJECT.md](file:///d:/Project2/docs/LINKEDIN_PROJECT.md), [INTERVIEW_GUIDE.md](file:///d:/Project2/docs/INTERVIEW_GUIDE.md), [RELEASE_NOTES.md](file:///d:/Project2/docs/RELEASE_NOTES.md), and [CHANGELOG.md](file:///d:/Project2/CHANGELOG.md).
- [x] **Full Final Verification (`v1.0.0`)**: Re-verified all backend unit & live integration tests, frontend lint, TypeScript, production build, static demo build, Vitest suite, multi-viewport browser E2E, and broken-link checks cleanly after final edits.
