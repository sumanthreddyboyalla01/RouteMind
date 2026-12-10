// Verified static snapshot strictly sourced from Phase 3–5 frozen artifacts
// (`results/router_phase3`, `results/live_benchmark_v4`, `results/adaptive_eval_v5`, `models/router/v1/metadata.json`).
// Shown ONLY in explicit read-only Recorded Demo mode when local Ollama/FastAPI is offline or toggled.

export const RECORDED_DEMO_BUNDLE = {
  is_recorded_demo: true,
  demo_label: "RECORDED DEMO — Historical Experiment Snapshot (Not Live Hardware or Inference)",
  router_metadata: {
    exported_at_utc: "2026-12-09",
    total_parameters: 31683,
    input_dim: 424,
    embedding_model: "sentence-transformers/all-MiniLM-L6-v2",
    embedding_dim: 384,
    supported_candidates: ["qwen2.5:0.5b", "qwen2.5:1.5b"],
    selected_architecture: "shallow_64_lr1e3",
  },
  phase5_adaptive_eval: {
    n_items: 36,
    evaluable_items: 28,
    policy_summaries: [
      { policy: "always_0.5b", initial_accuracy: 0.679, final_e2e_accuracy: 0.679, mean_total_latency_ms: 700.4, mean_private_ram_mb: 744.8, total_switches: 0, recovered_incorrect_count: 0 },
      { policy: "small_first_verified", initial_accuracy: 0.679, final_e2e_accuracy: 0.679, mean_total_latency_ms: 738.9, mean_private_ram_mb: 747.1, total_switches: 0, recovered_incorrect_count: 0 },
      { policy: "small_first_fallback", initial_accuracy: 0.5, final_e2e_accuracy: 0.714, mean_total_latency_ms: 1280.6, mean_private_ram_mb: 763.1, total_switches: 0, recovered_incorrect_count: 6 },
      { policy: "always_1.5b", initial_accuracy: 0.75, final_e2e_accuracy: 0.75, mean_total_latency_ms: 1238.3, mean_private_ram_mb: 1395.0, total_switches: 0, recovered_incorrect_count: 0 },
      { policy: "switching_aware", initial_accuracy: 0.714, final_e2e_accuracy: 0.714, mean_total_latency_ms: 1413.9, mean_private_ram_mb: 1323.5, total_switches: 1, recovered_incorrect_count: 0 },
      { policy: "adaptive", initial_accuracy: 0.5, final_e2e_accuracy: 0.75, mean_total_latency_ms: 2681.4, mean_private_ram_mb: 1234.8, total_switches: 5, recovered_incorrect_count: 7 },
      { policy: "neural_residency_fallback", initial_accuracy: 0.571, final_e2e_accuracy: 0.786, mean_total_latency_ms: 2671.5, mean_private_ram_mb: 1290.4, total_switches: 4, recovered_incorrect_count: 6 },
    ],
    cache_validation: {
      exact_miss_ms: 364.69,
      exact_hit_ms: 3.74,
      heldout_semantic_precision: 1.0,
      heldout_false_reuse_rate: 0.0,
      heldout_equivalent_hit_rate: 1.0,
    },
  },
  phase4_live_benchmark: {
    n_items: 30,
    policy_summaries: [
      { policy: "always_0.5b", accuracy: 0.767, mean_total_latency_ms: 377.2, mean_private_ram_mb: 741.5, switches: 0 },
      { policy: "always_1.5b", accuracy: 0.767, mean_total_latency_ms: 785.5, mean_private_ram_mb: 1389.9, switches: 0 },
      { policy: "switching_aware", accuracy: 0.767, mean_total_latency_ms: 823.1, mean_private_ram_mb: 1389.3, switches: 0 },
      { policy: "balanced", accuracy: 0.767, mean_total_latency_ms: 868.1, mean_private_ram_mb: 1389.7, switches: 0 },
      { policy: "memory_first", accuracy: 0.767, mean_total_latency_ms: 1322.7, mean_private_ram_mb: 826.9, switches: 7 },
      { policy: "latency_first", accuracy: 0.8, mean_total_latency_ms: 2835.2, mean_private_ram_mb: 1113.4, switches: 17 },
      { policy: "confidence_abstention", accuracy: 0.467, answered_accuracy: 0.933, coverage: 0.5, mean_total_latency_ms: 1531.8, mean_private_ram_mb: 1374.1, switches: 0 },
    ],
  },
  phase7_final_eval: {
    n_items: 99,
    evaluable_items: 90,
    policy_summaries: [
      { policy: "always_0.5b", pure_llm_e2e_accuracy: 0.1, final_e2e_accuracy: 0.1, mean_total_latency_ms: 628.66, mean_private_ram_mb: 773.42, total_switches: 0, recovered_count: 0 },
      { policy: "resident_first", pure_llm_e2e_accuracy: 0.1, final_e2e_accuracy: 0.1, mean_total_latency_ms: 633.91, mean_private_ram_mb: 773.89, total_switches: 0, recovered_count: 0 },
      { policy: "small_first_same_retry", pure_llm_e2e_accuracy: 0.1556, final_e2e_accuracy: 0.1556, mean_total_latency_ms: 937.39, mean_private_ram_mb: 783.67, total_switches: 0, recovered_count: 8 },
      { policy: "query_length_heuristic", pure_llm_e2e_accuracy: 0.1556, final_e2e_accuracy: 0.1556, mean_total_latency_ms: 1952.44, mean_private_ram_mb: 944.38, total_switches: 18, recovered_count: 0 },
      { policy: "switching_aware_v2", pure_llm_e2e_accuracy: 0.1778, final_e2e_accuracy: 0.1778, mean_total_latency_ms: 1516.95, mean_private_ram_mb: 794.54, total_switches: 12, recovered_count: 10 },
      { policy: "neural_residency_fallback", pure_llm_e2e_accuracy: 0.2889, final_e2e_accuracy: 0.2889, mean_total_latency_ms: 2848.29, mean_private_ram_mb: 1258.5, total_switches: 17, recovered_count: 6 },
      { policy: "always_1.5b", pure_llm_e2e_accuracy: 0.3889, final_e2e_accuracy: 0.3889, mean_total_latency_ms: 1341.99, mean_private_ram_mb: 1453.74, total_switches: 0, recovered_count: 0 },
    ],
    cache_validation_eval_80: {
      n_cases: 80,
      threshold: 0.78,
      equivalent_hit_rate: 0.8125,
      false_reuse_rate: 0.0,
      precision: 1.0,
      mean_lookup_ms: 3.568,
    },
  },
} as const;
