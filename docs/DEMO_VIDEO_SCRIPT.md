# RouteMind — 90-Second Portfolio Video Demonstration Script

> **Status Disclosure**: This document provides the complete production script, shot list, and free local recording workflow. **No pre-rendered video file (`*.mp4`) is committed or fabricated in this repository**; record live locally or from the static Recorded Demo build (`docs/screenshots/` contains real captured PNG frames).

---

## Shot List & Voiceover Script (90 Seconds Total)

| Time | Visual / Screenshot Reference | On-Screen Callout Text | Voiceover Script |
|---|---|---|---|
| **0:00 – 0:10** | Slide / Overview banner highlighting `qwen3.5:4b` `98.4%` RAM vs `0.5B` `10%` accuracy (`01_overview_desktop.png`) | *"Same LLM for Every Query = 98.4% RAM or Poor Accuracy"* | "Running a 4B local LLM for every query saturates 16 GB laptop RAM at 98% and stalls at 34 seconds. Always picking a 0.5B model saves memory, but accuracy collapses on hard reasoning. RouteMind solves this with hardware-aware adaptive orchestration." |
| **0:10 – 0:25** | **About & Architecture** view (`ArchitecturePage` pipeline + Mermaid diagram) | *"424 Features → 31.7K Multi-Task MLP → ResourceGuard"* | "RouteMind scores every incoming prompt against live CPU, RAM, and model residency state using a 31,683-parameter multi-task neural router exported cleanly to 117 KB NumPy, enclosed inside monotonic deadlines and non-overridable ResourceGuard protection." |
| **0:25 – 0:40** | **Routing Inspector** & **Inference Playground** (`06_routing_inspector.png` → `02_playground_arithmetic_verified.png`) | *"Live Route Decision & Stream Trace (1.49 ms Cached Router)"* | "In the Routing Inspector and Playground—running against local Ollama with zero external APIs—the router predicts correctness probabilities, expected latency, and private RAM before picking a candidate and streaming SSE tokens." |
| **0:40 – 0:55** | **Playground Extraction & Adaptive Recovery** (`03_playground_extraction_verified.png` + `03b_playground_adaptive_trace.png`) | *"Deterministic AST / Entity Verifier + Zero-Switch Recovery (+8/0)"* | "Next, RouteMind checks outputs deterministically without trusting model confidence: AST math checks, prose-aware entity grounding (`INV-9042`), and static Python syntax parsing. When formatting fails, bounded recovery retries cleanly without expensive cross-model switches." |
| **0:55 – 1:05** | **Cache Management** 2-call demo (`07_cache_2call_speedup.png`) | *"Verified Exact Cache: 272 ms → 76 ms (-72.1% on 75% Repeat Mix)"* | "Verified answers enter a SHA-256 exact response cache, cutting latency by 72% across mixed repeat workloads down to ~1 millisecond memory hits, while semantic caching stays opt-in with zero observed false hits over 64 adversarial traps." |
| **1:05 – 1:20** | **Experiments & Benchmarks** Phase 7 Pareto plots (`09_experiments_phase7.png` + `02_pareto_tradeoffs.png`) | *"Honest Results: 1.5B Highest Acc (38.9%) · switching_aware_v2 (-45.3% RAM)"* | "Across 693 paired CPU benchmarks, I report the negative findings honestly: static 1.5B keeps top accuracy at 38.9%, refuting non-inferiority on hard tasks. RouteMind's win is the real Pareto frontier—saving 45% private RAM or adding +18.9 percentage points over 0.5B with bounded fallback." |
| **1:20 – 1:30** | **Overview / GitHub & Recorded Demo Banner** (`https://github.com/sumanthreddyboyalla01/RouteMind`) | *"100% Open-Source · 75 Backend + 6 UI Tests · MIT License"* | "Explore the full source code on GitHub or inspect every recorded benchmark chart in the static browser demo linked below." |

---

## Free Local Recording Instructions (₹0 Tools)

1. Launch **OBS Studio** (free, open-source) or **Windows Snipping Tool** (`Win + Shift + R`) at `1440×900` (`60 fps` or `30 fps`).
2. Start RouteMind locally (`python scripts/launch.py start`) OR open the recorded demo (`python scripts/launch.py demo`), clearly leaving the top banner visible if recording `RECORDED DEMO` mode.
3. Optional post-trimming via open-source `ffmpeg`:
   ```powershell
   ffmpeg -i raw_capture.mp4 -t 90 -vf "scale=1280:-2" -c:v libx264 -crf 22 -c:a aac routemind_demo_90s.mp4
   ```
