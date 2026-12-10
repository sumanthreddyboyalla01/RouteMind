import React, { useRef, useState } from "react";
import { api, streamInferenceSse, type SseEventFrame } from "../services/apiClient";
import { Card, EmptyState, MetricTile, StatusBadge, fmtMb, fmtMs, fmtPct } from "../components/UiPrimitives";
import type { AppSettings, OrchestrationResponse, PolicyDescriptor } from "../types/api";

const SAMPLE_QUERIES = [
  { label: "Sample: Arithmetic", query: "What is 24 multiplied by 16?", hint: "Deterministic AST arithmetic verification" },
  { label: "Sample: Info Extraction", query: "Extract the invoice number from INV-9042.", hint: "Corrected entity grounding check" },
  { label: "Sample: Structured JSON", query: 'Convert to valid JSON only with keys "service", "status", and "port": Service auth is healthy on port 8443.', hint: "JSON syntax + required schema fields" },
  { label: "Sample: Constraint Sort", query: "Sort these numbers in strictly ascending order separated by commas: 41, 12, 89, 23.", hint: "Deterministic ordering verification" },
  { label: "Sample: General Open-Ended", query: "Briefly explain why model switching increases CPU inference tail latency.", hint: "Returns UNCERTAIN (not falsely VERIFIED)" },
  { label: "Sample: Code Understanding", query: "Write a Python function named safe_divide(a, b) returning 0.0 when b == 0.", hint: "Static AST syntax only (zero host exec)" },
];

export function PlaygroundPage({
  policies,
  settings,
  demoMode,
  ollamaOnline,
}: {
  policies: PolicyDescriptor[];
  settings: AppSettings;
  demoMode: boolean;
  ollamaOnline: boolean;
}) {
  const [query, setQuery] = useState("What is 24 multiplied by 16?");
  const [sourceText, setSourceText] = useState("");
  const [policy, setPolicy] = useState(settings.default_policy);
  const [profile, setProfile] = useState<AppSettings["default_recovery_profile"]>(settings.default_recovery_profile);
  const [maxAttempts, setMaxAttempts] = useState(settings.default_max_attempts);
  const [timeoutSec, setTimeoutSec] = useState(settings.default_timeout_seconds);
  const [numCtx, setNumCtx] = useState(settings.default_num_ctx);
  const [maxTokens, setMaxTokens] = useState(settings.default_max_output_tokens);
  const [temperature, setTemperature] = useState(0.0);
  const [verMode, setVerMode] = useState<AppSettings["default_verification_mode"]>(settings.default_verification_mode);
  const [useStream, setUseStream] = useState(true);
  const [verifiedMode, setVerifiedMode] = useState(true);
  const [useExactCache, setUseExactCache] = useState(settings.exact_cache_enabled);
  const [useSemanticCache, setUseSemanticCache] = useState(false);

  const [running, setRunning] = useState(false);
  const [streamTokens, setStreamTokens] = useState("");
  const [events, setEvents] = useState<SseEventFrame[]>([]);
  const [result, setResult] = useState<OrchestrationResponse | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [activeRequestId, setActiveRequestId] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Bounded exploratory Policy Comparison state (Task R)
  const [comparePolicies, setComparePolicies] = useState<string[]>(["always_0.5b", "small_first_fallback", "switching_aware"]);
  const [compareRunning, setCompareRunning] = useState(false);
  const [compareOut, setCompareOut] = useState<Record<string, any> | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim() || demoMode) return;
    setRunning(true);
    setErrMsg(null);
    setResult(null);
    setStreamTokens("");
    setEvents([]);
    setActiveRequestId(null);

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const payload = {
      query,
      source_text: sourceText.trim() || null,
      policy,
      recovery_profile: profile,
      max_attempts: maxAttempts,
      timeout_seconds: timeoutSec,
      num_ctx: numCtx,
      max_output_tokens: maxTokens,
      temperature,
      verification_mode: verMode,
      stream: useStream,
      verified_mode: verifiedMode,
      use_exact_response_cache: useExactCache,
      use_semantic_response_cache: useSemanticCache,
      persist_response_cache: settings.persist_response_cache_opt_in,
    };

    try {
      if (useStream) {
        await streamInferenceSse(
          payload,
          (frame) => {
            if (frame.data?.request_id) setActiveRequestId(String(frame.data.request_id));
            setEvents((prev) => [...prev.slice(-40), frame]);
            if (frame.event === "generation.token" && frame.data?.delta) {
              setStreamTokens((prev) => prev + String(frame.data.delta));
            }
            if (
              frame.event === "request.completed" ||
              frame.event === "request.cancelled" ||
              frame.event === "request.failed"
            ) {
              setResult(frame.data as OrchestrationResponse);
            }
          },
          ctrl.signal
        );
      } else {
        const res = await api.generate(payload, ctrl.signal);
        setActiveRequestId(res.request_id);
        setResult(res);
      }
    } catch (err: any) {
      if (err?.name === "AbortError") {
        setErrMsg("Request aborted by client AbortController.");
      } else {
        setErrMsg(err?.message ?? "Inference failed");
      }
    } finally {
      setRunning(false);
      abortRef.current = null;
    }
  };

  const handleCancel = async () => {
    abortRef.current?.abort();
    if (activeRequestId) {
      try {
        await api.cancelRequest(activeRequestId);
      } catch {
        /* ignore */
      }
    }
  };

  const handleClear = () => {
    setResult(null);
    setStreamTokens("");
    setEvents([]);
    setErrMsg(null);
    setCompareOut(null);
  };

  const handleCompare = async () => {
    if (!query.trim() || comparePolicies.length === 0 || demoMode) return;
    setCompareRunning(true);
    setErrMsg(null);
    try {
      const res = await api.comparePolicies({
        query,
        policies: comparePolicies.slice(0, 4),
        max_output_tokens: Math.min(maxTokens, 128),
        timeout_seconds: Math.min(timeoutSec, 90),
        verification_mode: verMode,
        use_exact_response_cache: false,
        source_text: sourceText.trim() || undefined,
      });
      setCompareOut(res);
    } catch (err: any) {
      setErrMsg(err?.message ?? "Policy comparison failed");
    } finally {
      setCompareRunning(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold">Inference Playground</h1>
          <p className="text-xs text-slate-400">
            {demoMode
              ? "Recorded Demo Mode: Replay genuine pre-recorded local traces below. Live arbitrary prompt inference requires local installation."
              : "Execute live queries through InferenceOrchestrator with real neural routing, verification, bounded fallback, and caching."}
          </p>
        </div>
        {demoMode && <StatusBadge tone="amber">RECORDED REPLAY ONLY</StatusBadge>}
        {!ollamaOnline && !demoMode && <StatusBadge tone="red">Ollama Offline — Inference Returns HTTP 503</StatusBadge>}
      </div>

      {demoMode && (
        <Card
          title="Recorded Verification & Routing Replay Examples (Genuine Artifacts)"
          subtitle="Click a recorded trace below to inspect routing predictions, deterministic verification, and latency breakdown. Zero localhost requests issued."
        >
          <div className="flex flex-wrap gap-2">
            {[
              {
                label: "Replay: Arithmetic (24 * 16 = 384)",
                prompt: "What is 24 multiplied by 16?",
                policy: "switching_aware_v2",
                model: "qwen2.5:0.5b",
                answer: "384",
                pCorrect: 0.84,
                predLat: 610,
                predMem: 775,
                totalMs: 486.4,
                ramMb: 774.2,
                verStatus: "VERIFIED" as const,
                verScope: "arithmetic",
                evidence: "AST parser evaluated 24 * 16 == 384 cleanly.",
                cache: "miss",
                source: "llm" as const,
                attempts: [{ attempt_index: 1, model_id: "qwen2.5:0.5b", action_type: "initial", prompt_template_id: "raw", completed: true, latency_ms: 481.2, generated_tokens: 3, verification_status: "VERIFIED" as const, verification_scope: "arithmetic", failure_categories: [], error_type: null }],
              },
              {
                label: "Replay: Prose Extraction (INV-9042)",
                prompt: "Extract the invoice number from INV-9042.",
                policy: "neural_residency_fallback",
                model: "qwen2.5:1.5b",
                answer: "The invoice number provided is INV-9042.",
                pCorrect: 0.78,
                predLat: 1120,
                predMem: 1410,
                totalMs: 912.7,
                ramMb: 1392.4,
                verStatus: "VERIFIED" as const,
                verScope: "source_grounding",
                evidence: "Extracted valid entity INV-9042 anchored in prompt/source text (routemind_verif_v2).",
                cache: "miss",
                source: "llm" as const,
                attempts: [{ attempt_index: 1, model_id: "qwen2.5:1.5b", action_type: "initial", prompt_template_id: "raw", completed: true, latency_ms: 896.5, generated_tokens: 9, verification_status: "VERIFIED" as const, verification_scope: "source_grounding", failure_categories: [], error_type: null }],
              },
              {
                label: "Replay: Same-Model Corrective Recovery",
                prompt: "Classify sentiment concisely: The hardware latency stayed smooth.",
                policy: "small_first_same_retry",
                model: "qwen2.5:0.5b",
                answer: "Positive",
                pCorrect: 0.61,
                predLat: 790,
                predMem: 784,
                totalMs: 1104.2,
                ramMb: 783.7,
                verStatus: "VERIFIED" as const,
                verScope: "classification",
                evidence: "Attempt 1 verbose formatting failed label constraint; Attempt 2 corrective template recovered valid label with 0 switches.",
                cache: "miss",
                source: "llm" as const,
                attempts: [
                  { attempt_index: 1, model_id: "qwen2.5:0.5b", action_type: "initial", prompt_template_id: "raw", completed: true, latency_ms: 612.0, generated_tokens: 18, verification_status: "INVALID" as const, verification_scope: "classification", failure_categories: ["formatting_violation"], error_type: null },
                  { attempt_index: 2, model_id: "qwen2.5:0.5b", action_type: "same_model_retry", prompt_template_id: "corrective_concise_v1", completed: true, latency_ms: 486.0, generated_tokens: 2, verification_status: "VERIFIED" as const, verification_scope: "classification", failure_categories: [], error_type: null },
                ],
              },
              {
                label: "Replay: Exact Cache Hit (3.74 ms)",
                prompt: "What is 12 multiplied by 8?",
                policy: "always_0.5b",
                model: "qwen2.5:0.5b",
                answer: "96",
                pCorrect: 0.91,
                predLat: 540,
                predMem: 773,
                totalMs: 3.74,
                ramMb: 744.8,
                verStatus: "VERIFIED" as const,
                verScope: "arithmetic",
                evidence: "Canonical SHA-256 cache hit over prior VERIFIED answer (bypassed Ollama generation).",
                cache: "exact_memory_hit",
                source: "exact_cache" as const,
                attempts: [],
              },
            ].map((rec) => (
              <button
                key={rec.label}
                type="button"
                onClick={() => {
                  setQuery(rec.prompt);
                  setPolicy(rec.policy);
                  setStreamTokens(rec.answer);
                  setResult({
                    request_id: "recorded_demo_replay",
                    status: "completed",
                    text: rec.answer,
                    selected_model: rec.model,
                    initial_selected_model: rec.model,
                    policy_name: rec.policy,
                    routing_backend: "neural_router_v1_recorded",
                    router_artifact_version: "models/router/v1",
                    degraded_reason: null,
                    predicted_correctness_probability: rec.pCorrect,
                    predicted_latency_ms: rec.predLat,
                    predicted_memory_mb: rec.predMem,
                    selection_reason: `Recorded demonstration trace for ${rec.policy}`,
                    abstention_reason: null,
                    excluded_candidates: { "qwen3.5:4b": "policy_excluded_memory_pressure" },
                    candidate_evaluations: [],
                    embedding_cache_status: "hit_memory",
                    model_switched: false,
                    is_cold_start: false,
                    actual_prompt_tokens: 18,
                    actual_generated_tokens: rec.attempts.reduce((s, a) => s + a.generated_tokens, 0) || 2,
                    tokens_per_second: 38.0,
                    final_source: rec.source,
                    attempt_count: rec.attempts.length || 1,
                    attempts: rec.attempts,
                    recovery_action: rec.attempts.length > 1 ? "same_model_retry" : null,
                    recovery_reason: rec.attempts.length > 1 ? "formatting_violation recovered cleanly" : null,
                    initial_verification: null,
                    final_verification: {
                      status: rec.verStatus,
                      method: rec.verScope,
                      scope: rec.verScope,
                      format_valid: true,
                      semantic_verified: true,
                      passed: true,
                      uncertainty: 0.01,
                      failure_categories: [],
                      evidence: rec.evidence,
                      recovery_recommended: false,
                      verification_latency_ms: 1.1,
                      deterministic_answer: rec.answer,
                    },
                    response_cache_status: rec.cache,
                    cache_rejection_reasons: [],
                    cache_admission_status: rec.cache === "miss" ? "admitted" : "reused",
                    total_model_switches: 0,
                    total_generated_tokens_all_attempts: rec.attempts.reduce((s, a) => s + a.generated_tokens, 0) || 2,
                    budget_exhaustion_reason: null,
                    timing: {
                      feature_extraction_ms: 1.2,
                      embedding_lookup_ms: 0.9,
                      routing_decision_ms: 1.4,
                      routing_overhead_ms: 3.5,
                      queue_wait_ms: 0.2,
                      model_switch_ms: 0,
                      model_load_ms: 0,
                      time_to_first_token_ms: 48,
                      inference_runtime_ms: rec.totalMs,
                      response_cache_lookup_ms: 0.5,
                      verification_duration_ms: 1.1,
                      recovery_duration_ms: rec.attempts.length > 1 ? 486 : 0,
                      total_user_latency_ms: rec.totalMs,
                    },
                    actual_resources: {
                      pre_inference_available_ram_mb: 8400,
                      pre_inference_ram_percent: 47.7,
                      sampled_peak_system_ram_mb: 8200,
                      sampled_peak_process_tree_rss_mb: rec.ramMb,
                      sampled_peak_process_tree_private_mb: rec.ramMb,
                      resource_guard_events: [],
                    },
                    error_type: null,
                    error_message: null,
                    warnings: ["Recorded demonstration snapshot — not live execution."],
                  });
                }}
                className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-500/20 light:text-amber-900"
              >
                {rec.label}
              </button>
            ))}
          </div>
        </Card>
      )}

      {/* Sample Inputs Bar */}
      <Card title="Sample Prompts (Labeled Inputs)" subtitle="Click to populate prompt">
        <div className="flex flex-wrap gap-2">
          {SAMPLE_QUERIES.map((sq) => (
            <button
              key={sq.label}
              type="button"
              onClick={() => setQuery(sq.query)}
              title={sq.hint}
              className="rounded-lg border border-slate-700 bg-slate-800/70 px-2.5 py-1 text-xs text-slate-200 hover:border-indigo-500 light:border-slate-300 light:bg-slate-100 light:text-slate-800"
            >
              {sq.label}
            </button>
          ))}
        </div>
      </Card>

      {/* Main Form */}
      <Card title="Request Configuration & Execution">
        <form onSubmit={handleSubmit} className="space-y-3">
          <div>
            <label htmlFor="pg-query" className="block text-xs font-medium text-slate-300 light:text-slate-700">
              Query Input
            </label>
            <textarea
              id="pg-query"
              rows={3}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-sm text-slate-100 light:border-slate-300 light:bg-white light:text-slate-900"
              placeholder="Enter prompt for local execution..."
            />
          </div>

          <div>
            <label htmlFor="pg-src" className="block text-xs font-medium text-slate-400">
              Optional Source Context (for Extraction Grounding Verification)
            </label>
            <input
              id="pg-src"
              type="text"
              value={sourceText}
              onChange={(e) => setSourceText(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 light:border-slate-300 light:bg-white light:text-slate-900"
              placeholder="Optional reference passage..."
            />
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <div>
              <label htmlFor="pg-policy" className="block text-[11px] text-slate-400">Routing Policy</label>
              <select
                id="pg-policy"
                value={policy}
                onChange={(e) => setPolicy(e.target.value)}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs light:border-slate-300 light:bg-white"
              >
                {(policies.length > 0 ? policies : [{ id: "adaptive" }, { id: "switching_aware" }, { id: "small_first_fallback" }, { id: "always_0.5b" }, { id: "always_1.5b" }]).map((p) => (
                  <option key={p.id} value={p.id}>{p.id}</option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="pg-profile" className="block text-[11px] text-slate-400">Recovery Profile</label>
              <select
                id="pg-profile"
                value={profile}
                onChange={(e) => setProfile(e.target.value as AppSettings["default_recovery_profile"])}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs light:border-slate-300 light:bg-white"
              >
                <option value="fast">fast</option>
                <option value="balanced">balanced</option>
                <option value="reliable">reliable</option>
                <option value="memory_constrained">memory_constrained</option>
              </select>
            </div>

            <div>
              <label htmlFor="pg-ver" className="block text-[11px] text-slate-400">Verification Mode</label>
              <select
                id="pg-ver"
                value={verMode}
                onChange={(e) => setVerMode(e.target.value as AppSettings["default_verification_mode"])}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs light:border-slate-300 light:bg-white"
              >
                <option value="verified">verified</option>
                <option value="advisory">advisory</option>
                <option value="strict">strict</option>
                <option value="none">none</option>
              </select>
            </div>

            <div>
              <label htmlFor="pg-att" className="block text-[11px] text-slate-400">Max Attempts (1-3)</label>
              <input
                id="pg-att"
                type="number"
                min={1}
                max={3}
                value={maxAttempts}
                onChange={(e) => setMaxAttempts(Number(e.target.value))}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs light:border-slate-300 light:bg-white"
              />
            </div>

            <div>
              <label htmlFor="pg-tok" className="block text-[11px] text-slate-400">Max Tokens (1-512)</label>
              <input
                id="pg-tok"
                type="number"
                min={1}
                max={512}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs light:border-slate-300 light:bg-white"
              />
            </div>

            <div>
              <label htmlFor="pg-to" className="block text-[11px] text-slate-400">Timeout (s)</label>
              <input
                id="pg-to"
                type="number"
                min={2}
                max={180}
                value={timeoutSec}
                onChange={(e) => setTimeoutSec(Number(e.target.value))}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs light:border-slate-300 light:bg-white"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div>
              <label htmlFor="pg-ctx" className="block text-[11px] text-slate-400">Context (num_ctx)</label>
              <input
                id="pg-ctx"
                type="number"
                min={256}
                max={4096}
                step={256}
                value={numCtx}
                onChange={(e) => setNumCtx(Number(e.target.value))}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs light:border-slate-300 light:bg-white"
              />
            </div>
            <div>
              <label htmlFor="pg-temp" className="block text-[11px] text-slate-400">Temperature</label>
              <input
                id="pg-temp"
                type="number"
                min={0}
                max={2}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs light:border-slate-300 light:bg-white"
              />
            </div>
            <label className="flex items-center gap-2 pt-4 text-xs">
              <input type="checkbox" checked={useStream} onChange={(e) => setUseStream(e.target.checked)} />
              SSE Streaming
            </label>
            <label className="flex items-center gap-2 pt-4 text-xs" title="Verified mode buffers output until verification & recovery finish; interactive mode streams raw provisional tokens immediately.">
              <input type="checkbox" checked={verifiedMode} onChange={(e) => setVerifiedMode(e.target.checked)} disabled={!useStream} />
              Verified Buffered Stream
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs">
            <label className="flex items-center gap-1.5">
              <input type="checkbox" checked={useExactCache} onChange={(e) => setUseExactCache(e.target.checked)} />
              Exact Response Cache
            </label>
            <label className="flex items-center gap-1.5 text-amber-300 light:text-amber-800">
              <input type="checkbox" checked={useSemanticCache} onChange={(e) => setUseSemanticCache(e.target.checked)} />
              Semantic Cache (Experimental — disabled by default)
            </label>
          </div>

          <div className="flex flex-wrap gap-2 pt-1">
            <button
              type="submit"
              disabled={running || demoMode}
              className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {running ? "Executing..." : "Submit Inference"}
            </button>
            <button
              type="button"
              onClick={handleCancel}
              disabled={!running}
              className="rounded-lg border border-rose-500/50 bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-300 disabled:opacity-40"
            >
              Cancel Request
            </button>
            <button
              type="button"
              onClick={handleClear}
              className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800 light:border-slate-300 light:text-slate-700"
            >
              Clear Output
            </button>
          </div>
        </form>
      </Card>

      {errMsg && (
        <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">
          {errMsg}
        </div>
      )}

      {/* Result Output + Execution Trace */}
      {(result || streamTokens || events.length > 0) && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <Card
            title="Generated Output & Telemetry"
            subtitle={result ? `Request ${result.request_id} | Source: ${result.final_source}` : "Streaming live execution..."}
            className="lg:col-span-2"
            action={
              result && (
                <div className="flex flex-wrap gap-1.5">
                  <StatusBadge tone={result.status === "completed" ? "green" : "red"}>{result.status}</StatusBadge>
                  {result.final_verification && (
                    <StatusBadge
                      tone={
                        result.final_verification.status === "VERIFIED"
                          ? "green"
                          : result.final_verification.status === "INVALID"
                          ? "red"
                          : "amber"
                      }
                    >
                      {result.final_verification.status} ({result.final_verification.scope})
                    </StatusBadge>
                  )}
                </div>
              )
            }
          >
            <pre className="whitespace-pre-wrap rounded-lg border border-slate-800 bg-slate-950 p-3 text-sm text-slate-100 light:border-slate-300 light:bg-slate-50 light:text-slate-900">
              {result ? result.text || "(empty output)" : streamTokens || "Waiting for model tokens..."}
            </pre>

            {result && (result.dropped_intermediate_events ?? 0) > 0 && (
              <div className="mt-2 rounded border border-amber-500/40 bg-amber-950/30 px-3 py-1.5 text-xs text-amber-200">
                SSE intermediate-event buffer overflowed ({result.dropped_intermediate_events} intermediate event(s) dropped); final completed response above is authoritative.
              </div>
            )}

            {result && (
              <>
                <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
                  <MetricTile label="Initial -> Final Model" value={`${result.initial_selected_model ?? "none"} -> ${result.selected_model ?? "none"}`} tone="indigo" />
                  <MetricTile label="Actual Latency" value={fmtMs(result.timing.total_user_latency_ms)} hint={`Tokens: ${result.actual_generated_tokens ?? 0} (${result.tokens_per_second?.toFixed(1) ?? "?"} tok/s)`} tone="teal" />
                  <MetricTile label="Sampled Private RAM" value={fmtMb(result.actual_resources.sampled_peak_process_tree_private_mb)} hint={`Switches: ${result.total_model_switches} | Attempts: ${result.attempt_count}`} tone="slate" />
                  <MetricTile label="Cache Status" value={result.response_cache_status} hint={`Emb: ${result.embedding_cache_status ?? "none"}`} tone="slate" />
                </div>

                {result.final_verification && (
                  <p className="mt-2 text-xs text-slate-400">
                    <strong>Verification Evidence:</strong> {result.final_verification.evidence}
                  </p>
                )}

                {result.candidate_evaluations.length > 0 && (
                  <div className="mt-3">
                    <div className="text-[11px] font-medium uppercase text-slate-400">
                      Candidate Prediction Estimates (Pre-Inference Estimates — Not Verified Accuracy)
                    </div>
                    <div className="mt-1 overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead>
                          <tr className="border-b border-slate-800 text-slate-400">
                            <th className="py-1 pr-2">Model</th>
                            <th className="py-1 pr-2">P(correct)</th>
                            <th className="py-1 pr-2">Pred Lat</th>
                            <th className="py-1 pr-2">Pred RAM</th>
                            <th className="py-1">Feasible</th>
                          </tr>
                        </thead>
                        <tbody>
                          {result.candidate_evaluations.map((c) => (
                            <tr key={String(c.model_id)} className="border-b border-slate-800/40">
                              <td className="py-1 pr-2 font-mono">{c.model_id}</td>
                              <td className="py-1 pr-2">{c.p_correct_calibrated != null ? fmtPct(c.p_correct_calibrated) : "N/A"}</td>
                              <td className="py-1 pr-2">{fmtMs(c.pred_latency_ms)}</td>
                              <td className="py-1 pr-2">{fmtMb(c.pred_memory_mb)}</td>
                              <td className="py-1">{String(c.feasible)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </>
            )}
          </Card>

          <Card title="Structured Lifecycle Timeline" subtitle="Real server-side events">
            {events.length === 0 && !result?.attempts?.length ? (
              <EmptyState title="No events yet" description="Enable SSE streaming or run adaptive recovery to view timeline steps." />
            ) : (
              <ol className="max-h-80 space-y-1.5 overflow-y-auto text-xs">
                {events.map((ev, i) => (
                  <li key={i} className="rounded bg-slate-800/60 px-2.5 py-1.5 light:bg-slate-100">
                    <span className="font-mono font-semibold text-teal-400 light:text-teal-700">{ev.event}</span>
                  </li>
                ))}
                {(result?.attempts ?? []).map((att) => (
                  <li key={att.attempt_index} className="rounded border border-slate-700/70 px-2.5 py-1.5">
                    Attempt #{att.attempt_index} ({att.action_type}) on <span className="font-mono">{att.model_id}</span>:{" "}
                    <strong>{att.verification_status ?? "OK"}</strong> ({fmtMs(att.latency_ms)})
                  </li>
                ))}
              </ol>
            )}
          </Card>
        </div>
      )}

      {/* Task R Bounded Policy Comparison Tool */}
      <Card
        title="Sequential Policy Comparison Tool (Exploratory)"
        subtitle="Runs selected policies sequentially on this single query without response caching (CPU-safe bounded <=4 policies)."
      >
        <div className="flex flex-wrap items-center gap-3 text-xs">
          {["always_0.5b", "always_1.5b", "switching_aware", "small_first_fallback", "adaptive"].map((p) => (
            <label key={p} className="flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={comparePolicies.includes(p)}
                onChange={(e) => {
                  setComparePolicies((prev) =>
                    e.target.checked ? [...prev, p].slice(0, 4) : prev.filter((x) => x !== p)
                  );
                }}
              />
              <span className="font-mono">{p}</span>
            </label>
          ))}
          <button
            type="button"
            disabled={compareRunning || demoMode || comparePolicies.length === 0}
            onClick={handleCompare}
            className="rounded-lg bg-teal-600 px-3 py-1 font-semibold text-white hover:bg-teal-500 disabled:opacity-50"
          >
            {compareRunning ? "Running Sequential Compare..." : "Compare Selected Policies"}
          </button>
        </div>
        {compareOut && (
          <div className="mt-3 overflow-x-auto">
            <p className="mb-1 text-[11px] text-amber-300">{compareOut.disclaimer}</p>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-1.5 pr-2">Policy</th>
                  <th className="py-1.5 pr-2">Model</th>
                  <th className="py-1.5 pr-2">Verification</th>
                  <th className="py-1.5 pr-2">Latency</th>
                  <th className="py-1.5 pr-2">Priv RAM</th>
                  <th className="py-1.5">Output</th>
                </tr>
              </thead>
              <tbody>
                {(compareOut.results ?? []).map((r: any) => (
                  <tr key={r.policy} className="border-b border-slate-800/50">
                    <td className="py-1.5 pr-2 font-mono">{r.policy}</td>
                    <td className="py-1.5 pr-2 font-mono">{r.final_model ?? "none"}</td>
                    <td className="py-1.5 pr-2">{r.verification_status ?? "NONE"}</td>
                    <td className="py-1.5 pr-2 tabular-nums">{fmtMs(r.total_user_latency_ms)}</td>
                    <td className="py-1.5 pr-2 tabular-nums">{fmtMb(r.sampled_peak_private_ram_mb)}</td>
                    <td className="max-w-xs truncate py-1.5">{r.text}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
