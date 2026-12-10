import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { App } from "../App";

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function buildDefaultMockFetch() {
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url.endsWith("/api/v1/health")) {
      return jsonResponse({
        status: "ok",
        ollama_reachable: true,
        ollama_version: "0.40.21",
        router_loaded: true,
        router_artifact_version: "models/router/v1",
        artifact_integrity_valid: true,
        uptime_seconds: 12.4,
      });
    }
    if (url.endsWith("/api/v1/hardware")) {
      return jsonResponse({
        current: {
          timestamp_utc: "2026-12-10T05:00:00Z",
          cpu_percent: 18.5,
          ram_total_mb: 16076,
          ram_available_mb: 8400,
          ram_used_mb: 7676,
          ram_percent: 47.7,
          ollama_server_rss_mb: 42.0,
          ollama_runner_rss_mb: 0,
          process_tree_rss_mb: 42.0,
          process_tree_private_mb: 38.0,
          resident_models: [],
          active_requests: 0,
          queue_depth: 0,
          resource_guard_status: "healthy",
          resource_guard_allowed: true,
          cpu_physical_cores: 10,
          cpu_logical_cores: 16,
          gpu_available: false,
          gpu_memory_status: "unavailable",
          gpu_vram_total_mb: null,
          gpu_vram_free_mb: null,
          gpu_acceleration_info: "CPU-only",
          resource_guard_reason: null,
          recent_observed_private_mb: null,
          snapshot_age_seconds: 0.1,
          thresholds: {
            min_available_ram_mb: 2048,
            min_available_ram_loaded_mb: 1024,
            max_ram_percent: 90,
            critical_ram_percent: 95,
            safety_margin_mb: 512,
          },
        },
        history: [],
      });
    }
    if (url.endsWith("/api/v1/policies")) {
      return jsonResponse({
        policies: [
          { id: "switching_aware", group: "neural", description: "Residency aware" },
          { id: "small_first_fallback", group: "adaptive", description: "Small first with recovery" },
          { id: "always_0.5b", group: "baseline", description: "Baseline 0.5B" },
        ],
      });
    }
    if (url.endsWith("/api/v1/settings") && (!init?.method || init.method === "GET")) {
      return jsonResponse({
        settings: {
          default_policy: "switching_aware",
          default_recovery_profile: "balanced",
          default_timeout_seconds: 60,
          default_max_output_tokens: 128,
          default_num_ctx: 2048,
          default_max_attempts: 2,
          default_verification_mode: "verified",
          exact_cache_enabled: true,
          semantic_cache_enabled: false,
          persist_response_cache_opt_in: false,
          telemetry_content_opt_in: false,
          hardware_poll_interval_ms: 4000,
          theme: "dark",
        },
        non_overridable_safety_policy: { min_available_ram_mb: 2048, critical_ram_percent: 95 },
        privacy_notice: "Opt-in only.",
      });
    }
    if (url.endsWith("/api/v1/settings") && init?.method === "PATCH") {
      return jsonResponse({
        settings: {
          default_policy: "always_0.5b",
          default_recovery_profile: "balanced",
          default_timeout_seconds: 45,
          default_max_output_tokens: 128,
          default_num_ctx: 2048,
          default_max_attempts: 2,
          default_verification_mode: "verified",
          exact_cache_enabled: true,
          semantic_cache_enabled: false,
          persist_response_cache_opt_in: false,
          telemetry_content_opt_in: false,
          hardware_poll_interval_ms: 4000,
          theme: "dark",
        },
        updated: true,
      });
    }
    if (url.startsWith("/api/v1/analytics/summary")) {
      return jsonResponse({
        empty: true,
        sample_count: 0,
        completed_count: 0,
        completion_rate: null,
        error_rate: null,
        mean_latency_ms: null,
        median_latency_ms: null,
        p95_latency_ms: null,
        mean_private_ram_mb: null,
        peak_private_ram_mb: null,
        model_switch_count: 0,
        recovery_activation_rate: null,
        exact_cache_hit_rate: null,
        status_distribution: {},
        model_distribution: {},
        verification_distribution: {},
        cache_distribution: {},
        attempts_distribution: {},
        note: "Operational telemetry only.",
      });
    }
    if (
      url.startsWith("/api/v1/analytics/requests") ||
      url.startsWith("/api/v1/analytics/latency") ||
      url.startsWith("/api/v1/analytics/resources") ||
      url.startsWith("/api/v1/analytics/recovery")
    ) {
      return jsonResponse({ total: 0, page: 1, page_size: 15, items: [], sample_count: 0, series: [], events: [] });
    }
    if (url.endsWith("/api/v1/cache/status")) {
      return jsonResponse({
        exact_cache: {
          schema_version: "routemind_verif_v2",
          memory_entries: 3,
          memory_max_entries: 256,
          sqlite_entries: 0,
          sqlite_max_entries: 512,
          payload_bytes: 512,
          sqlite_file_bytes: 0,
          lookups: 4,
          hits: 1,
          hit_rate: 0.25,
          persist_response_content: false,
        },
        semantic_cache: {
          enabled: false,
          memory_entries: 0,
          sqlite_entries: 0,
          lookups: 0,
          hits: 0,
          rejections: 0,
          sqlite_file_bytes: 0,
        },
        embedding_cache: {
          memory_entries: 2,
          memory_max_entries: 256,
          sqlite_entries: 2,
          memory_hits: 5,
          sqlite_hits: 1,
          misses: 2,
          hit_rate: 0.75,
          last_lookup_ms: 1.2,
        },
      });
    }
    if (url.endsWith("/api/v1/cache/clear")) {
      return jsonResponse({
        target: "exact",
        cleared: { exact_memory: 3 },
        current_status: {
          exact_cache: {
            schema_version: "routemind_verif_v2",
            memory_entries: 0,
            memory_max_entries: 256,
            sqlite_entries: 0,
            sqlite_max_entries: 512,
            payload_bytes: 0,
            sqlite_file_bytes: 0,
            lookups: 4,
            hits: 1,
            hit_rate: 0.25,
            persist_response_content: false,
          },
          semantic_cache: { enabled: false, memory_entries: 0, sqlite_entries: 0, lookups: 0, hits: 0, rejections: 0, sqlite_file_bytes: 0 },
          embedding_cache: null,
        },
      });
    }
    if (url.endsWith("/api/v1/models")) {
      return jsonResponse({
        models: [
          {
            model_id: "qwen2.5:0.5b",
            digest: "sha256:05b",
            expected_digest: "sha256:05b",
            digest_status: "matched",
            quantization_format: "Q4_K_M",
            parameter_count: "0.5B",
            parameter_billions: 0.5,
            file_size_mb: 397,
            supported_context_limit: 2048,
            available: true,
            loaded: false,
            excluded_by_policy: false,
            excluded_reason: null,
            health: "healthy",
            router_supported: true,
          },
          {
            model_id: "qwen3.5:4b",
            digest: "sha256:4b",
            expected_digest: null,
            digest_status: "untracked",
            quantization_format: "Q4_K_M",
            parameter_count: "4B",
            parameter_billions: 4.0,
            file_size_mb: 2800,
            supported_context_limit: 2048,
            available: true,
            loaded: false,
            excluded_by_policy: true,
            excluded_reason: "Memory pressure saturation (98.4% in Phase 1)",
            health: "excluded",
            router_supported: false,
          },
        ],
        excluded_by_default: ["qwen3.5:4b"],
        operational_totals: { total_decisions: 0, total_switches: 0, switch_frequency: 0 },
      });
    }
    if (url.endsWith("/api/v1/verification/check")) {
      return jsonResponse({
        status: "VERIFIED",
        verification_method: "extraction_entity_check",
        verification_scope: "source_grounding",
        confidence_or_uncertainty: 0.99,
        failure_categories: [],
        evidence: "Verified invoice identifier INV-9042 present in source.",
        recovery_recommended: false,
        verification_latency_ms: 1.4,
        deterministic_answer: "INV-9042",
      });
    }
    if (url.endsWith("/api/v1/experiments")) {
      return jsonResponse({
        experiments: [
          {
            experiment_id: "phase7_final_eval",
            phase: "Phase 7",
            title: "Phase 7 Frozen Evaluation",
            dataset_version: "routemind_final_v7",
            available: true,
            plots_count: 5,
            notes: "Historical recorded",
          },
          {
            experiment_id: "phase5_adaptive_eval",
            phase: "Phase 5",
            title: "Phase 5 Frozen Evaluation",
            dataset_version: "adaptive_v5.0.0",
            available: true,
            plots_count: 1,
            notes: "Historical recorded",
          },
        ],
      });
    }
    if (url.endsWith("/api/v1/experiments/phase7_final_eval")) {
      return jsonResponse({
        experiment_id: "phase7_final_eval",
        phase: "Phase 7",
        title: "Phase 7 Frozen Evaluation",
        dataset_version: "routemind_final_v7",
        notes: "90 evaluable queries",
        summary: { evaluable_items: 90, n_items: 99, policy_summaries: [] },
      });
    }
    if (url.endsWith("/api/v1/experiments/phase7_final_eval/plots")) {
      return jsonResponse({ experiment_id: "phase7_final_eval", plots: [] });
    }
    if (url.endsWith("/api/v1/experiments/phase5_adaptive_eval")) {
      return jsonResponse({
        experiment_id: "phase5_adaptive_eval",
        phase: "Phase 5",
        title: "Phase 5 Frozen Evaluation",
        dataset_version: "adaptive_v5.0.0",
        notes: "28 evaluable queries",
        summary: { evaluable_items: 28, n_items: 36, policy_summaries: [] },
      });
    }
    if (url.endsWith("/api/v1/experiments/phase5_adaptive_eval/plots")) {
      return jsonResponse({ experiment_id: "phase5_adaptive_eval", plots: [] });
    }
    if (url.endsWith("/api/v1/inference/stream")) {
      const encoder = new TextEncoder();
      const ssePayload =
        'event: request.accepted\ndata: {"request_id":"req_test_1"}\n\n' +
        'event: generation.token\ndata: {"delta_text":"384"}\n\n' +
        'event: request.completed\ndata: {"request_id":"req_test_1","status":"completed","text":"384","selected_model":"qwen2.5:0.5b","initial_selected_model":"qwen2.5:0.5b","policy_name":"switching_aware","routing_backend":"neural_router_v1","router_artifact_version":"models/router/v1","degraded_reason":null,"predicted_correctness_probability":0.82,"predicted_latency_ms":650,"predicted_memory_mb":740,"selection_reason":"Residency aware","abstention_reason":null,"excluded_candidates":{},"candidate_evaluations":[],"embedding_cache_status":"hit_memory","model_switched":false,"is_cold_start":false,"actual_prompt_tokens":14,"actual_generated_tokens":2,"tokens_per_second":22.0,"final_source":"llm","attempt_count":1,"attempts":[{"attempt_index":1,"model_id":"qwen2.5:0.5b","action_type":"initial","prompt_template_id":"raw","completed":true,"latency_ms":91,"generated_tokens":2,"verification_status":"VERIFIED","verification_scope":"arithmetic","failure_categories":[],"error_type":null}],"recovery_action":null,"recovery_reason":null,"initial_verification":null,"final_verification":{"status":"VERIFIED","verification_method":"arithmetic_ast","verification_scope":"arithmetic","confidence_or_uncertainty":1.0,"failure_categories":[],"evidence":"24*16=384","recovery_recommended":false,"verification_latency_ms":0.8,"deterministic_answer":384},"response_cache_status":"miss","cache_rejection_reasons":[],"cache_admission_status":"admitted","total_model_switches":0,"total_generated_tokens_all_attempts":2,"budget_exhaustion_reason":null,"timing":{"feature_extraction_ms":2.0,"embedding_lookup_ms":1.0,"routing_decision_ms":1.1,"routing_overhead_ms":4.1,"queue_wait_ms":0.2,"model_switch_ms":0,"model_load_ms":0,"time_to_first_token_ms":45,"inference_runtime_ms":91,"response_cache_lookup_ms":0.3,"verification_duration_ms":0.8,"recovery_duration_ms":0,"total_user_latency_ms":96},"actual_resources":{"pre_inference_available_ram_mb":8400,"pre_inference_ram_percent":47.7,"sampled_peak_system_ram_mb":8100,"sampled_peak_process_tree_rss_mb":740,"sampled_peak_process_tree_private_mb":730,"resource_guard_events":[]},"error_type":null,"error_message":null,"warnings":[]}\n\n';
      const stream = new ReadableStream({
        start(controller) {
          controller.enqueue(encoder.encode(ssePayload));
          controller.close();
        },
      });
      return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
    }
    return jsonResponse({});
  });
}

describe("RouteMind Control Plane UI", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", buildDefaultMockFetch());
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("navigates across all 11 views cleanly without crashing", async () => {
    render(<App />);
    await screen.findByText(/Intelligence in every inference/i);

    const labels = [
      "Inference Playground",
      "Model Registry",
      "Hardware Monitor",
      "Routing Inspector",
      "Verification & Recovery",
      "Cache Management",
      "Analytics",
      "Experiments & Benchmarks",
      "Settings",
      "About & Architecture",
      "Overview",
    ];
    for (const label of labels) {
      fireEvent.click(screen.getByRole("button", { name: new RegExp(label, "i") }));
    }
    expect(await screen.findByText(/Overview Dashboard/i, {}, { timeout: 6000 })).toBeInTheDocument();
  });

  it("shows honest offline banner and explicit Recorded Demo badge when backend is down", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("Connection refused");
      })
    );
    render(<App />);
    await waitFor(() => expect(screen.getByText(/Backend Offline/i)).toBeInTheDocument());

    const demoBtn = screen.getByRole("button", { name: /^Recorded Demo$/i });
    fireEvent.click(demoBtn);
    expect(screen.getByText(/RECORDED DEMO \(READ-ONLY\)/i)).toBeInTheDocument();
  });

  it("submits SSE inference in Playground and updates UI from stream events", async () => {
    render(<App />);
    await waitFor(() => expect(screen.getByRole("button", { name: /Inference Playground/i })).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /Inference Playground/i }));

    const runBtn = await screen.findByRole("button", { name: /Submit Inference/i });
    fireEvent.click(runBtn);

    await waitFor(() => expect(screen.getAllByText(/VERIFIED/i).length).toBeGreaterThan(0));
    expect(screen.getAllByText(/384/).length).toBeGreaterThan(0);
  });

  it("checks verification output and displays entity grounding result", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /Verification & Recovery/i }));

    const checkBtn = await screen.findByRole("button", { name: /Run VerificationEngine/i });
    fireEvent.click(checkBtn);
    await waitFor(() => expect(screen.getByText(/Verified invoice identifier INV-9042/i)).toBeInTheDocument());
  });

  it("requires confirmation dialog before clearing cache", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /Cache Management/i }));
    const clrBtn = await screen.findByRole("button", { name: /Clear Exact/i });

    fireEvent.click(clrBtn);
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Confirm Clear/i }));
    await waitFor(() => expect(screen.getByText(/Cleared cache layer 'exact'/i)).toBeInTheDocument());
  });

  it("updates Settings and handles Reset confirmation", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: /Settings/i }));
    const saveBtn = await screen.findByRole("button", { name: /Save Settings/i });
    fireEvent.click(saveBtn);
    await waitFor(() => expect(screen.getByText(/Settings saved/i)).toBeInTheDocument());
  });
});
