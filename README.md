# RouteMind — Hardware-Aware Adaptive LLM Routing and Inference Optimization Engine

**RouteMind** is a local AI inference orchestration platform that predicts language-model performance and balances response quality, latency, memory consumption, and execution reliability under hardware constraints.

> **Project Highlights**: Engineered end-to-end on consumer CPU hardware (`15.70 GB` RAM, `₹0` API/cloud budget) with a `31,683`-parameter PyTorch→NumPy multi-task router (`models/router/v1`), residency switching hysteresis, exact rational/AST/schema response verification (`routemind_verif_v5`), bounded recovery, exact/guarded semantic caching, a single-worker FastAPI control plane, and an 11-view React + TypeScript observability console (`230` backend unit/security/live tests + `6` frontend tests + headless Chrome live/CSP validation).

![RouteMind Overview Console](docs/screenshots/01_overview_desktop.png)

---

## 1. Project Overview & Live Recorded Demo

- **Source Repository**: https://github.com/sumanthreddyboyalla01/RouteMind (`v1.0.1` published release)
- **Recorded Static Portfolio Demo (`frontend/dist-demo/`)**: Ready for zero-cost static hosting on GitHub Pages or Cloudflare Pages (`VITE_DEMO_ONLY=true`, zero requests to visitor localhost).
  - **Local Preview & Packaging**: Run `.\.venv\Scripts\python.exe scripts\launch.py demo` (`http://127.0.0.1:4173`), deploy `frontend/dist-demo/` (see [docs/LOCAL_DEPLOYMENT.md](docs/LOCAL_DEPLOYMENT.md)), or inspect the standalone `RouteMind-v1.0.1-Static-Demo.zip` artifact produced during release closure.

**Measurement Scope Disclosure**:
- **Live Local Inference**: Executes real local `qwen2.5:0.5b` / `qwen2.5:1.5b` weights via Ollama on `127.0.0.1`.
- **Recorded Public Demonstration**: Displays strictly frozen Phase 3–7 benchmark snapshots and pre-recorded trace replays (`RECORDED DEMO — Live inference requires local installation`).
- **Offline Router Evaluation**: Evaluates `RouterPredictor` quality/latency/memory regression (`0.7851` ROC-AUC, `71.0%` candidate-level correctness prediction — *not* general chat accuracy).
- **Live End-to-End Benchmarks**: Measures true wall-clock latency, process-tree private RAM, switching delays, verification recovery, and caching under shared CPU execution.

---

## 2. Engineering Problem & Technical Contributions

Indiscriminately running `4B+` local models on consumer laptops saturates system RAM (`98.4%` in Phase 1 `qwen3.5:4b` tests, `34.2s` mean latency) and starves user applications, while blindly defaulting to `0.5B` models sacrifices multi-step reasoning, structured extraction, and code-trace accuracy. Worse, naive per-query LLM switching on CPU wastes **`2.7–3.7s`** per cold reload — invalidating optimistic offline-routing gains.

### Core Contributions
1. **Multi-Task Neural Router (`models/router/v1`)**: `31,683`-parameter PyTorch MLP exported cleanly to `117 KB` NumPy (`allow_pickle=False`), predicting `(P(correct), log latency, private RAM)` over `424` pre-inference features across `2,034` real CPU observations.
2. **Residency & Margin-Gated Scheduling**: `ModelResidencyManager` + `switching_aware_v2` model load-delay hysteresis and eliminate permanent cold `1.5B` lock-in, paired with monotonic `RequestDeadline` enforcement, `ResourceAwareScheduler` queues, and non-overridable `ResourceGuard` safety bounds.
3. **Zero-`regex` DirectTorch MiniLM**: Built `_DirectTorchMiniLM` (`torch` + `tokenizers` + `safetensors`) achieving bit-for-bit cosine parity (`1.000000000`, max diff `5.96e-8`) with `sentence-transformers` without triggering Windows Application Control restrictions on `regex._regex.pyd`.
4. **Scoped Deterministic Verification & Bounded Fallback**: Exact rational AST math solver (`routemind_verif_v5`), fail-closed JSON schema/field validators, field-role entity grounding, code syntax AST parsing (zero host execution), `17`-category taxonomy, and single-lease `FallbackController`.
5. **Exact & Adversarially Guarded Semantic Caching**: Content-hash exact response caching (`272.20 ms → 76.01 ms` repeat workload speedup) plus disabled-by-default semantic caching audited against `120` adversarial traps (`0/64` held-out false reuse).
6. **Full-Stack Control Plane & Code-Split SPA**: Single-worker FastAPI server (`127.0.0.1:8000`) with SSE verified/interactive streaming + 11-page React 19 + TypeScript UI (`751.49 kB → 229.88 kB` entry JS, `-69.4%`).

---

## 3. System Architecture

```mermaid
flowchart LR
    U[User Request / HTTP SSE] --> V[Input & Deadline Budget<br/>128 KB Cap · Monotonic Timer]
    V --> EC{Exact Response Cache<br/>SHA-256 + Policy + Verif Ver}
    EC -- Hit Verified --> R[Response Delivery & Telemetry]
    EC -- Miss --> HW[HardwareStateManager<br/>RAM · CPU · Process-Tree RSS · Guard]
    HW --> FE[Pre-Inference Feature Extractor<br/>40 Lexical/HW + 384 MiniLM Cached]
    FE --> NR[NumPy Multi-Task MLP<br/>p_correct · log_lat · priv_MB]
    NR --> POL[Residency & Margin Policy<br/>switching_aware_v2 · small_first_same_retry]
    POL --> SCH[ResourceAwareScheduler<br/>FIFO · Backpressure · Load/Switch Lock]
    SCH --> OL[Local Ollama Engine<br/>qwen2.5:0.5b · qwen2.5:1.5b]
    OL --> VER[VerificationEngine<br/>AST Math · JSON · Extraction · Code AST]
    VER -- INVALID + Budget OK --> REC[FallbackController<br/>Bounded Retry / Escalation]
    REC --> VER
    VER -- VERIFIED --> ADM[CacheAdmissionPolicy<br/>Privacy & Spec Validation]
    ADM --> R
```

---

## 4. Custom Neural Router Architecture (`models/router/v1/`)

- **Input Representation (`424` dimensions)**: `384`-d L2-normalized MiniLM query embedding (`all-MiniLM-L6-v2`) + `12` lexical/structural prompt features + `8` live hardware features + `20` candidate model capability/historical prior features (`train`-only fitted standardization).
- **Network Topology**: Candidate-conditioned shared encoder (`424 → 64`, `LayerNorm`, `GELU`, `Dropout(0.1)`, linear projection residual, `hidden1=64`, `hidden2=32`, `use_fc2=false` per [model_config.json](models/router/v1/model_config.json)) branching into 3 prediction heads: correctness logit (temperature-calibrated BCE), `log(latency_ms)` (Huber loss), and `private_ram_mb` (Huber loss).
- **Offline Held-Out Evaluation (`n = 150` unseen `routemind_v2.0.0` test queries, `300` candidate rows)**:
  - Candidate Correctness ROC-AUC: **`0.7851`** | PR-AUC: **`0.7520`** | Candidate Accuracy: **`71.0%`** *(predicting whether candidate `(q, m)` succeeds — not open-world accuracy)*
  - Calibrated ECE: `0.1004` | Latency Median Abs Error: `149.30 ms` | Private RAM MAE: `133.48 MB`
  - Cached NumPy Router + Guard Inference: `1.19–1.49 ms` | `_DirectTorchMiniLM` Cold Load: `620.53 ms` (`+67.57 MB` RSS), Warm Uncached Encode: `31.84 ms`.

---

## 5. Experimental Methodology

- **Training & Validation Corpus ([DATASET_CARD.md](docs/DATASET_CARD.md))**: `routemind_v2.0.0` (`1,017` unique queries: `717` train / `150` val / `150` test, `2,034` paired CPU observations, zero template/near-duplicate leakage across splits or `dev_v1`).
- **Phase 7 Frozen Protocol ([EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md))**: Pre-registered hypotheses `H1–H6`, practical accuracy non-inferiority margin `Δ ≥ −5.0 pp`, Wilson 95% CIs, exact paired McNemar tests, Holm-Bonferroni adjustment, paired 2,000-resample bootstrap CIs, and 3D Pareto frontier evaluation.
- **Independent Final Corpus (`routemind_final_v7`)**: `300` synthetic deterministic queries (`102` dev / `198` eval, `0` internal duplicates, `0` overlap with Phases 1–6). Under host CPU runtime bounds, final benchmark (`seed=7200`) evaluated a **stratified `99`-query subset** (`90` objectively evaluable + `9` unsupported open-ended items across `7` strategies = **`693` live observations**).

---

## 6. Key Measured Findings & Quality–Latency–Memory Trade-Offs

### Independent Live Benchmark (`routemind_final_v7`, `99` Paired Queries × `7` Policies = `693` Runs)

| Strategy | Pure-LLM E2E Acc (`n=90`, 95% CI) | Mean Latency | P95 Latency | Mean Priv RAM | Switches | Recovered / Damaged | 3D Pareto |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`always_0.5b`** | `10.0%` `[5.4%, 17.9%]` | **628.66 ms** | `1,720.1 ms` | **773.42 MB** | `0` | `0 / 0` | **Yes** |
| `resident_first` | `10.0%` `[5.4%, 17.9%]` | `633.91 ms` | `1,763.6 ms` | `773.89 MB` | `0` | `0 / 0` | No |
| **`small_first_same_retry`** | `15.6%` `[9.5%, 24.4%]` | `937.39 ms` | `3,205.7 ms` | **783.67 MB** | **`0`** | **`+8 / 0`** | **Yes** |
| `query_length_heuristic` | `15.6%` `[9.5%, 24.4%]` | `1,952.44 ms` | `4,777.3 ms` | `944.38 MB` | `18` | `0 / 0` | No |
| **`switching_aware_v2`** | `17.8%` `[11.3%, 26.9%]` | `1,516.95 ms` | `4,855.0 ms` | **794.54 MB** | `12` | **`+10 / 0`** | **Yes** |
| **`neural_residency_fallback`** | **`28.9%`** `[20.5%, 39.0%]` | `2,848.29 ms` | `7,835.5 ms` | `1,258.50 MB` | `17` | **`+6 / 0`** | **Yes** |
| **`always_1.5b`** | **`38.9%`** `[29.5%, 49.2%]` | `1,341.99 ms` | `3,680.0 ms` | `1,453.74 MB` | `0` | `0 / 0` | **Yes** |

- **Memory Savings**: `switching_aware_v2` (`794.54 MB`) reduced mean private RAM by **`45.3%` (`-659.2 MB`)** vs `always_1.5b` (`1,453.74 MB`); `neural_residency_fallback` gained **`+18.9 pp`** over `always_0.5b` (confirmative McNemar `p_holm = 0.000305` vs `0.5b`; `-209.4 MB` RAM vs `1.5b`).
- **Cache Scaling (`results/phase7_cache_workloads.json`)**: On the repeat-query workload (`0% → 75%` exact repeat rate), mean request latency dropped from **`272.20 ms` → `76.01 ms`** (**`-72.1%`**), with exact memory-cache hits around **`~1.0 ms`** (`0.905–0.987 ms`).
- **Serving & Frontend Bundle ([PERFORMANCE_REPORT.md](docs/PERFORMANCE_REPORT.md))**: FastAPI handled `50/50` sustained requests with `0` errors (`127.63 ms` mean, `+1.47 MB` RSS growth); Vite code-splitting cut initial JS entry from **`751.49 kB → 229.88 kB` (`-69.4%`)**.

### Post-Audit `v1.0.1` Verification & Corrected Benchmarks (`eval_v5`)

Historical Phase 7 baselines above used earlier evaluation rules (`eval_v3` prior to strict JSON-fence and numerical precision fixes). After resolving audit findings `RM-01`–`RM-57` and `V5-01`, the repository includes:

- **Immutable `v2` Read-Only Regrade ([regraded_eval_v4_summary.json](docs/audit_v101/post_audit_eval_v2/regraded_eval_v4_summary.json) & [regraded_eval_v5_summary.json](docs/audit_v101/post_audit_eval_v2/regraded_eval_v5_summary.json))**: Regrading the preserved 72-record `post_audit_eval_v2` dataset flipped **6/72** strict-JSON grades on `pa_json_00` (`always_1.5b`: `9/12 → 8/12`, `66.67%`; `always_0.5b`: `6/12 → 5/12`, `41.67%`; `neural_residency_fallback`: `7/12 → 6/12`, `50.0%`).
- **Clean-Digest `routemind_post_audit_v3` Interleaved Pilot (`12` items × `6` policies = `72` runs, [summary.json](docs/audit_v101/post_audit_eval_v3/summary.json), verified unchanged under `eval_v5` in [regraded_eval_v5_summary.json](docs/audit_v101/post_audit_eval_v3/regraded_eval_v5_summary.json))**:
  `always_1.5b` **`8/12` (`66.67%`)** @ `2,612.81 ms` (`6` switches) vs `neural_residency_fallback` **`6/12` (`50.0%`)** @ `1,021.18 ms` (`1` switch) vs `always_0.5b` **`5/12` (`41.67%`)** @ `1,239.91 ms` (`1` switch).
- **Separate Warm Contiguous `blocked` Steady-State Pilot (`6` items × `3` policies = `18` runs, [summary.json](docs/audit_v101/post_audit_eval_v3_warm_blocked/summary.json))**:
  `always_1.5b` **`4/6` (`66.67%`)** @ `2,115.84 ms` (`1` switch, `1,352.98 MB` RAM) vs `always_0.5b` **`3/6` (`50.0%`)** @ `1,140.81 ms` (`0` switches, `734.96 MB` RAM) vs `neural_residency_fallback` **`4/6` (`66.67%`)** @ `3,955.93 ms` (`2` switches, `1,253.51 MB` RAM), confirming interleaved switching penalties rather than universal warm-latency gains.

---

## 7. Honest Negative Experimental Findings

1. **H3 Accuracy Non-Inferiority Not Established (`always_1.5b` Won Overall)**: On harder multi-step `routemind_final_v7_eval` queries (`n=90`), static `1.5B` (`38.9%`) outperformed every adaptive/small-first configuration (`always_0.5b` `10.0%`, `small_first_same_retry` `15.6%`, `switching_aware_v2` `17.8%` with `CI_high <= -11.1 pp` proving loss beyond `-5.0 pp`; `neural_residency_fallback` `28.9%`, `CI = [-17.78, -2.22] pp` failing non-inferiority). Small models cannot match `1.5B` multi-step accuracy on hard prompts.
2. **`switching_aware_v2` Gain Over `0.5B` Did Not Survive Holm Adjustment**: While raw `p = 0.0391`, Holm-Bonferroni correction across comparisons yields `p_holm = 0.1172` (exploratory only).
3. **Simpler Feature Backends Outperformed Heavy MiniLM Offline (Exploratory Test-Split Ablation)**: Re-evaluating on the previously observed `150`-query Phase 3 test split showed `TfidfSvd (64-d)` (`11,203` params, `ROC-AUC = 0.8022`, `2.56 ms` encode) and `Lexical+Hardware-Only` (`7,107` params, `AUC = 0.8010`) outperformed `MiniLM` (`0.7851`) without carrying transformer weights.
4. **Semantic Response Cache Kept Disabled by Default**: Across `120` adversarial cases (`64` held-out traps), observed false reuse was **`0/64`** (`81.25%` equivalent hit rate), yet the binomial 95% confidence bound permits up to **`5.66%`** false reuse risk, so semantic caching remains opt-in only.

---

## 8. Technology Stack

- **AI / ML**: NumPy (`router_weights.npz` runtime), PyTorch, `tokenizers`, `safetensors`, `scikit-learn`, `Ollama` (`qwen2.5:0.5b`, `qwen2.5:1.5b`)
- **Backend**: Python `3.11+` (tested on `3.14.4`), FastAPI, Uvicorn (`workers=1`), Pydantic v2, HTTPX, psutil, SQLite
- **Frontend**: React `19`, TypeScript `5.8`, Vite `6` + `@rollup/wasm-node`, Tailwind CSS `v4`, Recharts, Lucide React
- **Verification**: Vitest, Testing Library, ESLint, Pytest, Playwright Core (`Chrome` / `Edge`)

---

## 9. Installation, Quick Start & Example Inference

### Prerequisites
- Python `3.11+` (verified `3.14.4`), Node.js `v20+` (verified `v26.14.0`) & npm `11+`, and local [Ollama](https://ollama.com/) (`0.40.21`)
```powershell
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:1.5b
```

### Lean Runtime Installation vs Full Reproducible Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# Option A: Pinned lean serving runtime (recommended reproducible serving install)
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime-lock.txt

# Option B: Exact pinned full environment (Python 3.14 Windows CPU stack: neural router + tests + plots)
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt

# Option C: Cross-platform unpinned ranges (when adapting Python/OS versions)
# .\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Frontend production & static demo builds:
Set-Location frontend; npm ci; npm run build; npm run build:demo; Set-Location ..
```
*(Under `runtime_mode="auto"` or `"lean"`, without `torch`/`huggingface_hub`, RouteMind serves `routing_backend="heuristic_fallback"` cleanly; `runtime_mode="neural"` fails closed rather than silently falling back.)*

### Quick Start & Example Inference
```powershell
# Policy-compliant cross-platform launcher (zero -ExecutionPolicy Bypass flags)
.\.venv\Scripts\python.exe scripts\launch.py check
.\.venv\Scripts\python.exe scripts\launch.py start
# Open http://127.0.0.1:8000 (API docs at http://127.0.0.1:8000/api/docs)

# Preview self-contained static Recorded Demo (zero backend/Ollama needed)
.\.venv\Scripts\python.exe scripts\launch.py demo    # http://127.0.0.1:4173

# Stop tracked local server cleanly
.\.venv\Scripts\python.exe scripts\launch.py stop
```

```powershell
# CLI example inference with verification trace
.\.venv\Scripts\python.exe -m backend.cli explain --query "What is 24 multiplied by 16?"
.\.venv\Scripts\python.exe -m backend.cli generate --policy switching_aware_v2 --query "What is 24 multiplied by 16?" --trace
```

---

## 10. Reproducing Benchmarks, Training & Tests

- **Benchmark Reproduction**:
```powershell
.\.venv\Scripts\python.exe -m benchmarks.final_workloads
.\.venv\Scripts\python.exe -m benchmarks.final_runner --stage final_eval --limit 99 --seed 7200
.\.venv\Scripts\python.exe -m benchmarks.final_runner --stage cache_mix
.\.venv\Scripts\python.exe -m benchmarks.final_runner --stage serving
.\.venv\Scripts\python.exe -m benchmarks.phase7_embedding_ablation
.\.venv\Scripts\python.exe -m benchmarks.phase7_plots
```
- **Training Reproduction (Phase 3 Router)**: See [training/train.py](training/train.py), [notebooks/](notebooks/), and [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).
- **API Documentation**: Interactive OpenAPI/Swagger UI at `http://127.0.0.1:8000/api/docs` when running locally, and full contracts in [docs/API_REFERENCE.md](docs/API_REFERENCE.md).
- **Automated Test Suite**:
```powershell
.\.venv\Scripts\python.exe -m pytest tests\unit tests\security tests\integration -q
Set-Location frontend; npm audit --json; npm run lint; npm test; npm run build; npm run build:demo; Set-Location ..
```

---

## 11. Security, Privacy, Limitations & Portfolio Materials

- **Security & Privacy ([SECURITY.md](SECURITY.md), [SECURITY_AND_PRIVACY.md](docs/SECURITY_AND_PRIVACY.md))**: Binds strictly to `127.0.0.1` (`workers=1`), enforces `Host` (`1..65535`, non-empty) and same-origin/allowlisted `Origin` checks (blocking DNS rebinding & `Origin: null` CSRF), ASCII-validated ephemeral local session tokens (`X-RouteMind-Token`) on state-changing admin routes, streaming ASGI `128 KB` body limits, sanitized `422` validation errors, `allow_pickle=False` on live NumPy weights, non-overridable `ResourceGuard`, `qwen3.5:4b` policy exclusion (`HTTP 403`), zero prompt/response persistence or non-allowlisted enum-only telemetry persistence unless opted in, explicit `allow_source_cache` guard on source-bearing exact cache writes, static `_headers` CSP/security headers, structural JSON-quoted source delimiters (passive framing only — not an OS security isolation boundary; model outputs never invoke privileged host actions), and zero host execution of LLM code. Point-in-time dependency scans (`2026-12-11`): `npm audit --json` reported `0` known advisories across `347` packages (`vitest@^5.1.2`) and OSV PyPI batch scan reported `0` known advisories across `73` installed packages (`setuptools 84.2.1`, `filelock 4.4.2`). See [docs/SECURITY_AUDIT_REMEDIATION_V3.md](docs/SECURITY_AUDIT_REMEDIATION_V3.md), [docs/FINAL_STABLE_RELEASE_AUDIT.md](docs/FINAL_STABLE_RELEASE_AUDIT.md), and [docs/audit_v101/](docs/audit_v101/).
- **Known Limitations ([LIMITATIONS.md](docs/LIMITATIONS.md))**: Single Windows 11 CPU workstation only, `99/198` stratified final benchmark subset, scoped deterministic verification (open-ended text returns `UNCERTAIN`/`UNSUPPORTED`), semantic caching disabled by default, single-user localhost posture (not hardened for public multi-tenant hosting).
- **Portfolio & Career Docs**: [PORTFOLIO_CASE_STUDY.md](docs/PORTFOLIO_CASE_STUDY.md) · [RESUME_BULLETS.md](docs/RESUME_BULLETS.md) · [INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md) · [LINKEDIN_PROJECT.md](docs/LINKEDIN_PROJECT.md) · [DEMO_VIDEO_SCRIPT.md](docs/DEMO_VIDEO_SCRIPT.md) · [FINAL_EVALUATION.md](docs/FINAL_EVALUATION.md)

---

## 12. Licensing & Attribution

- RouteMind original source code, synthetic benchmark corpora, and custom router weights (`models/router/v1/`): **[MIT License](LICENSE)**.
- Third-party libraries, `Qwen2.5` (`Apache-2.0`), and `all-MiniLM-L6-v2` (`Apache-2.0`): **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**.
- Upstream dataset attribution & `CC-BY-SA-4.0` share-alike obligations (`SQuAD`, `SNLI` subsets inside `datasets/processed/`): **[DATASET_LICENSES.md](DATASET_LICENSES.md)**.
