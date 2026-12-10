# RouteMind — LinkedIn Project & Launch Materials

## 1. LinkedIn Featured Project Entry

**Title**: RouteMind — Hardware-Aware Adaptive LLM Routing & Inference Optimization Engine

**Description**:  
Built a local-first AI inference orchestration platform designed to balance response quality, latency, and RAM consumption across small quantized LLMs (`qwen2.5:0.5b`, `qwen2.5:1.5b`) on CPU-only consumer hardware (`15.70 GB` RAM, ₹0 API/cloud spend).

Engineered a `31,683`-parameter multi-task MLP (`PyTorch` → `117 KB NumPy`) trained on `2,034` empirical model observations to predict candidate correctness (`0.7851` held-out ROC-AUC, `71.0%` candidate accuracy), latency, and private memory usage. Integrated residency switching hysteresis, single-worker FastAPI control plane (`127.0.0.1`), monotonic deadline scheduling, non-overridable `ResourceGuard` safety bounds, AST/JSON/entity deterministic verification, bounded same-model recovery, exact SHA-256 caching, adversarial semantic-cache guards (`0/64` false reuse), and an 11-view React + TypeScript observability UI.

Evaluated honestly across `693` live paired CPU benchmarks (`routemind_final_v7`, `99` stratified queries): `always_1.5b` achieved highest accuracy (`38.9%`), showing small models cannot match 1.5B reasoning capacity cleanly on multi-step prompts, while `switching_aware_v2` cut private RAM by `45.3%` (`794.54 MB` vs `1,453.74 MB`), `small_first_same_retry` achieved `+8/0` zero-switch recoveries, and `neural_residency_fallback` gained `+18.9 pp` over static `0.5B` (`p_holm = 0.0003`).

**Links**:
- Source Code: `https://github.com/sumanthreddyboyalla01/RouteMind`
- Interactive Recorded Demo: `[PUBLIC_DEMO_URL]`

---

## 2. Concise Launch Post (Engineering-Focused)

I've wrapped up **RouteMind v1.0.0**, an end-to-end local AI inference orchestration and benchmarking platform built completely from scratch with zero paid APIs or cloud GPUs.

Instead of assuming cloud latency models or cherry-picking benchmarks, RouteMind profiles real process-tree memory, CPU switching penalties (`2.7–3.7s` cold model loads), verification overhead, and caching across consumer hardware (`Intel i7`, `16 GB RAM`):

- **Custom Multi-Task Neural Router**: `31,683`-param PyTorch → NumPy MLP (`424` pre-inference features, `2,034` real observations, `0.7851` candidate ROC-AUC; exploratory ablation also showed `11.2K`-param `TfidfSvd` hits `0.8022` AUC without transformer RAM overhead).
- **Residency Hysteresis & Deterministic Verification**: Margin-gated `switching_aware_v2` reduced mean private RAM by **45.3%** vs static `1.5B`; AST math, JSON schema, and entity verifiers drove **`+8 / 0`** zero-switch recoveries in `small_first_same_retry` and **`28.9%`** accuracy in `neural_residency_fallback` (**+18.9 pp** over static `0.5B`, Holm-adjusted `p = 0.0003`).
- **Cache Optimization & Guardrails**: Exact SHA-256 caching cut repeat-workload mean latency by **72.1%** (`272.2 → 76.0 ms`, `~1 ms` hits). Across `120` adversarial semantic cache cases (`64` traps), equivalence guards hit **`0/64` false reuse** — yet semantic caching remains **off by default** due to its `5.66%` statistical upper risk bound.
- **Full-Stack Control Plane & Honest Reporting**: Single-worker FastAPI SSE backend + React 19 / TypeScript console (`-69.4%` JS entry reduction via route splitting), validated across `75` backend tests, `6` frontend tests, and `13` headless Chrome workflows. Notably, static `qwen2.5:1.5b` still achieved the highest accuracy (`38.9%`) on hard multi-step prompts, making Pareto trade-off visibility—not magic accuracy—the real engineering win.

Code & reproducible benchmarks: `https://github.com/sumanthreddyboyalla01/RouteMind`  
Static Recorded Demo (no backend required): `[PUBLIC_DEMO_URL]`

#AIEngineering #MLSystems #InferenceOptimization #MLOps #FastAPI #React #Ollama #OpenSource

---

## 3. Suggested LinkedIn Skills
`AI Infrastructure` · `Machine Learning Systems` · `LLM Inference Optimization` · `Multi-Task Learning` · `PyTorch` · `NumPy` · `FastAPI` · `TypeScript` · `React` · `MLOps` · `Performance Benchmarking`
