import { RECORDED_DEMO_BUNDLE } from "../data/recordedDemoFallback";
import type { HealthResponse } from "../types/api";
import { Card, MetricTile, StatusBadge } from "../components/UiPrimitives";

export interface ArchitecturePageProps {
  health: HealthResponse | null;
}

const PIPELINE_STAGES = [
  { step: "1. Input Validation & Budget", detail: "Enforce streaming 128 KB ASGI byte cap, typed constraints/JSON Schema validation, and monotonic RequestDeadline." },
  { step: "2. Hardware State & ResourceGuard", detail: "Check fresh system RAM headroom, Ollama tree RSS/private MB, and concurrent scheduler slots." },
  { step: "3. Feature & MiniLM Extraction", detail: "Compute 424-dim vector (384 zero-regex _DirectTorchMiniLM + query + hardware + model features) with hash cache." },
  { step: "4. Multi-Task Neural Router", detail: "31,683-parameter PyTorch-trained MLP exported to 117 KB NumPy (`neural` mode fails loudly if unavailable; explicit `lean` mode uses heuristics)." },
  { step: "5. Exact / Guarded Semantic Cache", detail: "SHA-256 request-contract key + live re-verification on hit before generation; semantic cache disabled by default." },
  { step: "6. Switching-Aware Policy & Residency", detail: "Penalize ~2.7–3.7s cold model switch cost unless net utility clears hysteresis; atomic active/unload transitions." },
  { step: "7. Bounded Scheduler & Ollama Engine", detail: "Local 127.0.0.1 HTTP streaming/blocking execution capped safely for CPU-only hardware." },
  { step: "8. Deterministic Response Verifiers", detail: "Task-specific AST math, strict RFC-8259 JSON Schema, entity-role extraction, code AST syntax & constraint checks." },
  { step: "9. Budget-Constrained Fallback", detail: "Bounded retry/escalation strictly within remaining tokens & deadline (never exceeding 1-token floor/rem)." },
  { step: "10. Cache Admission & Telemetry", detail: "Admits verified non-temporal non-private outputs only; writes recursively redacted telemetry by default." },
];

export function ArchitecturePage({ health }: ArchitecturePageProps) {
  const rm = RECORDED_DEMO_BUNDLE.router_metadata;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold">System Architecture & Honest Engineering Scope</h1>
          <p className="text-xs text-slate-400 light:text-slate-600">
            RouteMind execution architecture, neural router specifications, empirical constraints, and verifiable open-source stack.
          </p>
        </div>
        <StatusBadge tone="indigo">{`Router Artifact: ${health?.router_artifact_version || "models/router/v1"}`}</StatusBadge>
      </div>

      <Card title="10-Stage Local Inference Optimization Pipeline" subtitle="End-to-end deterministic control plane + local LLM execution">
        <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2 lg:grid-cols-5">
          {PIPELINE_STAGES.map((st) => (
            <div key={st.step} className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs light:border-slate-200 light:bg-slate-50">
              <div className="font-semibold text-indigo-400 light:text-indigo-600">{st.step}</div>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-400 light:text-slate-600">{st.detail}</p>
            </div>
          ))}
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Neural Router Specifications (v1 Frozen)" subtitle={`Selected architecture: ${rm.selected_architecture}`}>
          <div className="grid grid-cols-2 gap-3">
            <MetricTile label="Trainable Parameters" value={rm.total_parameters.toLocaleString()} hint="Multi-task MLP (64-64 hidden)" />
            <MetricTile label="Input Feature Dim" value={String(rm.input_dim)} hint={`${rm.embedding_dim} MiniLM + engineered`} />
            <MetricTile label="Training Corpus" value="1,017 queries" hint="2,034 paired CPU observations" />
            <MetricTile label="Runtime Bundle" value="NumPy (117 KB)" hint="Zero PyTorch required in serving" />
          </div>
        </Card>

        <Card title="Explicit Scope & Known Engineering Limitations" subtitle="Strict non-exaggeration disclosures">
          <ul className="space-y-2 text-xs text-slate-400 light:text-slate-600">
            <li>• <strong className="text-slate-200 light:text-slate-900">Honest negative &amp; Pareto findings:</strong> On the 99-query Phase 7 subset (<code>90</code> objective), <code>always_1.5b</code> remained strongest (<code>38.9%</code> vs <code>28.9%</code> neural fallback) and <code>−5.0 pp</code> non-inferiority was not established; value comes from saving <code>45.3%</code> RAM via <code>switching_aware_v2</code>, zero-switch verification recovery, and exact caching.</li>
            <li>• <strong className="text-slate-200 light:text-slate-900">Verification is not general truth:</strong> Arithmetic AST, JSON schema, code AST syntax, and entity source-grounding check objective rules; open-ended factual prose returns UNSUPPORTED.</li>
            <li>• <strong className="text-slate-200 light:text-slate-900">CPU-Only 16 GB Host:</strong> No NVIDIA CUDA GPU is present; qwen3.5:4b is policy-excluded by default due to 98.4% RAM saturation in Phase 1.</li>
            <li>• <strong className="text-slate-200 light:text-slate-900">Local-Only Privacy Posture:</strong> FastAPI binds strictly to 127.0.0.1 (workers=1). Zero paid APIs, external telemetry, or arbitrary code execution.</li>
          </ul>
        </Card>
      </div>

      <Card
        title="Captured Live Control-Plane Screenshots"
        subtitle="Real desktop browser captures recorded directly from localhost 127.0.0.1:8000"
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
          {[
            { src: "./screenshots/01_overview_desktop.png", label: "Overview Dashboard (Live Telemetry)" },
            { src: "./screenshots/02_playground_arithmetic_verified.png", label: "Arithmetic Verification & Routing Trace" },
            { src: "./screenshots/03_playground_extraction_verified.png", label: "Entity Grounding Verification (INV-9042)" },
            { src: "./screenshots/06_routing_inspector.png", label: "Pre-Inference Neural Routing Inspector" },
            { src: "./screenshots/07_cache_2call_speedup.png", label: "2-Call Exact Response Cache Speedup" },
            { src: "./screenshots/09_experiments_phase7.png", label: "Phase 7 Experiments & Pareto Plots" },
          ].map((shot) => (
            <div key={shot.src} className="rounded-lg border border-slate-800 bg-slate-950/60 p-2 light:border-slate-200 light:bg-slate-50">
              <div className="mb-1.5 text-[11px] font-medium text-slate-300 light:text-slate-800">{shot.label}</div>
              <img src={shot.src} alt={shot.label} className="w-full rounded border border-slate-700/40 object-contain" loading="lazy" />
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
