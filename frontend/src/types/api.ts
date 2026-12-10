export type NavPageId =
  | "overview"
  | "playground"
  | "models"
  | "hardware"
  | "routing"
  | "verification"
  | "cache"
  | "analytics"
  | "experiments"
  | "settings"
  | "architecture";

export interface HealthResponse {
  status: string;
  ollama_reachable: boolean;
  ollama_version: string | null;
  router_loaded: boolean;
  router_artifact_version: string | null;
  artifact_integrity_valid: boolean | null;
  uptime_seconds: number;
}

export interface HardwarePoint {
  timestamp_utc: string;
  cpu_percent: number | null;
  ram_total_mb: number;
  ram_available_mb: number;
  ram_used_mb: number;
  ram_percent: number;
  ollama_server_rss_mb: number | null;
  ollama_runner_rss_mb: number | null;
  process_tree_rss_mb: number | null;
  process_tree_private_mb: number | null;
  resident_models: string[];
  active_requests: number;
  queue_depth: number;
  resource_guard_status: string;
  resource_guard_allowed: boolean;
}

export interface HardwareResponse {
  current: HardwarePoint & {
    cpu_physical_cores: number | null;
    cpu_logical_cores: number | null;
    gpu_available: boolean;
    gpu_memory_status: string;
    gpu_vram_total_mb: number | null;
    gpu_vram_free_mb: number | null;
    gpu_acceleration_info: string;
    resource_guard_reason: string | null;
    recent_observed_private_mb: number | null;
    snapshot_age_seconds: number;
    thresholds: {
      min_available_ram_mb: number;
      min_available_ram_loaded_mb: number;
      max_ram_percent: number;
      critical_ram_percent: number;
      safety_margin_mb: number;
    };
  };
  history: HardwarePoint[];
}

export interface PolicyDescriptor {
  id: string;
  group: string;
  description: string;
}

export interface CandidateModelEntry {
  model_id: string;
  digest: string | null;
  expected_digest: string | null;
  digest_status: string;
  quantization_format: string | null;
  parameter_count: string | null;
  parameter_billions: number | null;
  file_size_mb: number | null;
  supported_context_limit: number | null;
  available: boolean;
  loaded: boolean;
  excluded_by_policy: boolean;
  excluded_reason: string | null;
  health: string;
  router_supported: boolean;
  last_successful_execution_utc?: string | null;
  recent_failure_info?: string | null;
  operational_stats?: {
    total_requests: number;
    completed_requests: number;
    operational_success_rate: number;
    mean_observed_latency_ms: number | null;
    recent_latency_p95_ms: number | null;
    mean_load_duration_ms: number | null;
    mean_private_memory_mb: number | null;
    peak_private_memory_mb: number | null;
    last_successful_inference_utc: string | null;
    last_failure_category: string | null;
  } | null;
}

export interface VerificationResult {
  status: "VERIFIED" | "INVALID" | "UNCERTAIN" | "UNSUPPORTED" | "ERROR";
  method: string;
  scope: string;
  format_valid: boolean | null;
  semantic_verified: boolean;
  passed: boolean | null;
  evidence: string;
  failure_categories: string[];
  verification_latency_ms: number;
  uncertainty: number | null;
  recovery_recommended: boolean;
  deterministic_answer: unknown;
}

export interface OrchestrationResponse {
  request_id: string;
  status: string;
  text: string;
  selected_model: string | null;
  initial_selected_model: string | null;
  policy_name: string;
  routing_backend: string;
  router_artifact_version: string | null;
  degraded_reason: string | null;
  predicted_correctness_probability: number | null;
  predicted_latency_ms: number | null;
  predicted_memory_mb: number | null;
  selection_reason: string;
  abstention_reason: string | null;
  excluded_candidates: Record<string, string>;
  candidate_evaluations: Array<Record<string, any>>;
  embedding_cache_status: string | null;
  model_switched: boolean;
  is_cold_start: boolean | null;
  actual_prompt_tokens: number | null;
  actual_generated_tokens: number | null;
  tokens_per_second: number | null;
  final_source: string;
  attempt_count: number;
  attempts: Array<{
    attempt_index: number;
    model_id: string;
    action_type: string;
    prompt_template_id: string;
    completed: boolean;
    latency_ms: number;
    generated_tokens: number | null;
    verification_status: string | null;
    verification_scope: string | null;
    failure_categories: string[];
    error_type: string | null;
  }>;
  recovery_action: string | null;
  recovery_reason: string | null;
  initial_verification: VerificationResult | null;
  final_verification: VerificationResult | null;
  response_cache_status: string;
  cache_rejection_reasons: string[];
  cache_admission_status: string | null;
  total_model_switches: number;
  total_generated_tokens_all_attempts: number;
  budget_exhaustion_reason: string | null;
  dropped_intermediate_events?: number;
  timing: {
    feature_extraction_ms: number | null;
    embedding_lookup_ms: number | null;
    routing_decision_ms: number | null;
    routing_overhead_ms: number | null;
    queue_wait_ms: number | null;
    model_switch_ms: number | null;
    model_load_ms: number | null;
    time_to_first_token_ms: number | null;
    inference_runtime_ms: number | null;
    response_cache_lookup_ms: number | null;
    verification_duration_ms: number | null;
    recovery_duration_ms: number | null;
    total_user_latency_ms: number;
  };
  actual_resources: {
    pre_inference_available_ram_mb: number | null;
    pre_inference_ram_percent: number | null;
    sampled_peak_system_ram_mb: number | null;
    sampled_peak_process_tree_rss_mb: number | null;
    sampled_peak_process_tree_private_mb: number | null;
    resource_guard_events: string[];
  };
  error_type: string | null;
  error_message: string | null;
  warnings: string[];
}

export interface CacheStatusResponse {
  exact_cache: {
    schema_version: string;
    memory_entries: number;
    memory_max_entries: number;
    sqlite_entries: number;
    sqlite_max_entries: number;
    payload_bytes: number;
    sqlite_file_bytes: number;
    lookups: number;
    hits: number;
    hit_rate: number;
    persist_response_content: boolean;
  };
  semantic_cache: {
    enabled: boolean;
    memory_entries: number;
    sqlite_entries: number;
    lookups: number;
    hits: number;
    rejections: number;
    sqlite_file_bytes: number;
  };
  embedding_cache: {
    memory_entries: number;
    memory_max_entries: number;
    sqlite_entries: number;
    memory_hits: number;
    sqlite_hits: number;
    misses: number;
    hit_rate: number | null;
    last_lookup_ms: number | null;
  } | null;
}

export interface AppSettings {
  default_policy: string;
  default_recovery_profile: "fast" | "balanced" | "reliable" | "memory_constrained";
  default_timeout_seconds: number;
  default_max_output_tokens: number;
  default_num_ctx: number;
  default_max_attempts: number;
  default_verification_mode: "none" | "advisory" | "verified" | "strict";
  exact_cache_enabled: boolean;
  semantic_cache_enabled: boolean;
  persist_response_cache_opt_in: boolean;
  telemetry_content_opt_in: boolean;
  hardware_poll_interval_ms: number;
  theme: "dark" | "light";
}

export interface AnalyticsSummary {
  empty: boolean;
  sample_count: number;
  completed_count: number;
  completion_rate: number | null;
  error_rate: number | null;
  mean_latency_ms: number | null;
  median_latency_ms: number | null;
  p95_latency_ms: number | null;
  mean_feature_overhead_ms?: number | null;
  mean_model_load_ms?: number | null;
  mean_queue_wait_ms?: number | null;
  mean_private_ram_mb: number | null;
  peak_private_ram_mb: number | null;
  model_switch_count: number;
  recovery_activation_rate: number | null;
  exact_cache_hit_rate: number | null;
  status_distribution: Record<string, number>;
  model_distribution: Record<string, number>;
  verification_distribution: Record<string, number>;
  cache_distribution: Record<string, number>;
  attempts_distribution: Record<string, number>;
  note: string;
}
