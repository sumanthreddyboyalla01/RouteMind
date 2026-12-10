# RouteMind Hardware Profiling & Safety Safeguards

## 1. Process-Tree Memory Tracking (Phase 2 Upgrade)

During Phase 1 auditing, `HardwareProfiler` reported only `81.52 MB` for Ollama CLI/app RSS while system RAM reached `15,811.93 MB` (98.4%), because descendant runner processes spawned by Ollama were not captured in the process tree and `psutil.process_iter(['name', 'memory_info'])` incurred ~30.36s per scan on Windows 11.

Phase 2 resolves both issues in `backend/monitoring/hardware_profiler.py`:
1. **Single-Pass Tree Discovery with Caching**: `_discover_ollama_process_tree()` performs a single `psutil.process_iter(["pid", "ppid", "name"])` scan (~1.7s, cached for 15s and explicitly invalidated after `load_model()`/`unload_model()`), walking the full parent-child descendant tree (`server_pids` vs. `runner_pids`).
2. **Fast Per-Poll Sampling**: Inside `ResourceMonitorSession._poll_loop()` (200 ms interval), only known cached PIDs are queried via `psutil.Process(pid)` (<1 ms per snapshot), and `profiling_overhead_ms` is recorded directly on `HardwareProfileSummary`.
3. **Avoidance of Shared-Memory Double Counting**:
   - `process_tree_rss_mb`: sum of Working Set / RSS across server and runner processes (kept separate as `ollama_server_rss_mb` and `ollama_runner_rss_mb`, noting shared DLL pages may overlap in RSS).
   - `process_tree_private_mb`: sums `uss` (`memory_full_info().uss`) when supported, falling back to `private` (`memory_info().private`) or `None` when unsupported, avoiding double-counting shared pages across processes.
4. **Explicit Separation of Memory Semantics**:
   - System RAM (`ram_used_mb`, `ram_available_mb`, `ram_percent`).
   - Pre-inference baseline (`before`), post-inference (`after`), `memory_delta_after_mb`, and `sampled_peak_ram_delta_mb`.
   - `measurement_type: "sampled_peak"` and `energy_measured: false`.

## 2. Resource-Aware Inference Safeguards (`ResourceGuard`)

`backend/monitoring/resource_guard.py` enforces configurable memory safety policies (`ResourceSafetyPolicy`):

| Setting | Default | Purpose |
| --- | ---: | --- |
| `min_available_ram_mb` | `2048.0` MB | Minimum free RAM required before loading a model or starting a request |
| `max_ram_percent` | `90.0%` | High-memory warning threshold |
| `critical_ram_percent` | `95.0%` | Immediate halt threshold on pre- or post-inference checks |
| `sustained_pressure_samples` | `3` | Consecutive pressured requests before halting due to sustained memory pressure |
| `safety_margin_mb` | `512.0` MB | Headroom required above an unloaded model's file size before loading |
| `abort_on_critical_pressure` | `True` | When enabled, halts scheduling, safely unloads active model, and writes checkpoint/summary |

CLI controls in `benchmarks.run`:
- `--min-available-ram-mb`, `--max-ram-percent`, `--critical-ram-percent`, `--safety-margin-mb`, `--disable-memory-guard`
- `--max-requests`, `--max-runtime-seconds`
