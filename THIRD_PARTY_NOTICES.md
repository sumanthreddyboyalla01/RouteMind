# Third-Party Notices & Open-Source Attribution

RouteMind original source code (`backend/`, `frontend/`, `benchmarks/`, `training/`, `scripts/`, `tests/`) and custom-trained Phase 3 neural router weights (`models/router/v1/router_weights.npz`, `router_weights.pt`, configuration JSONs) are licensed under the [MIT License](LICENSE).

All third-party libraries, models, and datasets remain governed by their respective upstream licenses listed below. **No commercial APIs, proprietary assets, or closed-source SDKs are included.**

---

## 1. Local Open-Weight Models & Embeddings (Executed Externally / Locally)

| Component | Upstream Project / Author | License | Usage in RouteMind |
|---|---|---|---|
| **Qwen2.5 (`0.5B`, `1.5B` Q4_K_M)** | Alibaba Cloud / Qwen Team (`ollama pull qwen2.5:0.5b`, `qwen2.5:1.5b`) | **Apache-2.0** (Qwen License for `<= 3B` tier verified Apache-2.0) | Downloaded & run locally via Ollama; binary model weights are **NOT** bundled in this repository. |
| **all-MiniLM-L6-v2** | `sentence-transformers/all-MiniLM-L6-v2` (Microsoft / UKP Lab) | **Apache-2.0** | Loaded locally for 384-d semantic embeddings via zero-`regex` `_DirectTorchMiniLM` (`torch` + `tokenizers` + `safetensors`); weights cached locally by Hugging Face Hub, **NOT** committed to Git. |

---

## 2. Python Runtime & Research Dependencies

- **FastAPI** (`MIT`) · **Uvicorn** (`BSD-3-Clause`) · **Starlette** (`BSD-3-Clause`) · **Pydantic** (`MIT`)
- **HTTPX** (`BSD-3-Clause`) · **psutil** (`BSD-3-Clause`) · **NumPy** (`BSD-3-Clause`)
- **PyTorch** (`BSD-style`, optional training / MiniLM) · **scikit-learn** (`BSD-3-Clause`, exploratory `TfidfSvd` & offline baselines) · **SciPy** (`BSD-3-Clause`)
- **tokenizers** (`Apache-2.0`) · **safetensors** (`Apache-2.0`) · **Matplotlib** (`PSF-based`, benchmark plots) · **pytest** (`MIT`)

Note: `models/router/v1/classical_baselines.pkl` is an offline Phase 3 comparison artifact hashed into `models/router/v1/` integrity checks for offline ablation reproduction (`training/train.py`) and is **never loaded** during live `backend/` runtime serving (`NumpyMultiTaskMLP.load()` enforces `np.load(..., allow_pickle=False)` strictly on `router_weights.npz`).

---

## 3. Frontend Dependencies (`frontend/package.json`)

- **React & React DOM** (`MIT`) · **TypeScript** (`Apache-2.0`) · **Vite** (`MIT`) · **@rollup/wasm-node** (`MIT`, official WebAssembly Rollup build)
- **Tailwind CSS** (`MIT`) · **Lucide React** (`ISC`) · **Recharts** (`MIT`) · **Vitest & Testing Library** (`MIT`) · **Playwright Core** (`Apache-2.0`, dev browser verification only)

---

## 4. Datasets Attribution

See [DATASET_LICENSES.md](DATASET_LICENSES.md) for per-corpus licenses (`MIT` synthetic benchmarks vs `CC-BY-SA-4.0` upstream SQuAD/SNLI extracts).
