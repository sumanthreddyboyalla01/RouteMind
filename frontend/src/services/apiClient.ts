import type {
  AnalyticsSummary,
  AppSettings,
  CacheStatusResponse,
  CandidateModelEntry,
  HardwareResponse,
  HealthResponse,
  OrchestrationResponse,
  PolicyDescriptor,
  VerificationResult,
} from "../types/api";

const API_BASE = "/api/v1";
let _cachedSessionToken: string | null = null;

async function ensureLocalSessionToken(): Promise<string | null> {
  if (_cachedSessionToken) return _cachedSessionToken;
  try {
    const r = await fetch(`${API_BASE}/auth/session`, { method: "GET" });
    if (r.ok) {
      const data = await r.json();
      if (typeof data?.token === "string" && data.token) {
        _cachedSessionToken = data.token;
        return _cachedSessionToken;
      }
    }
  } catch {
    /* local token optional in recorded demo */
  }
  return null;
}

export class ApiError extends Error {
  status: number;
  detail: string;
  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const method = (init?.method ?? "GET").toUpperCase();
  const extraHeaders: Record<string, string> = {};
  if (method !== "GET" && method !== "HEAD" && method !== "OPTIONS") {
    const tok = await ensureLocalSessionToken();
    if (tok) {
      extraHeaders["X-RouteMind-Token"] = tok;
    }
  }
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...extraHeaders,
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const parsed = await res.json();
      msg = parsed.detail || msg;
    } catch {
      msg = (await res.text()) || msg;
    }
    throw new ApiError(res.status, msg);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => requestJson<HealthResponse>("/health"),
  status: () => requestJson<Record<string, any>>("/status"),
  hardware: () => requestJson<HardwareResponse>("/hardware"),
  policies: () => requestJson<{ policies: PolicyDescriptor[] }>("/policies"),

  models: () =>
    requestJson<{
      models: CandidateModelEntry[];
      excluded_by_default: string[];
      operational_totals: { total_decisions: number; total_switches: number; switch_frequency: number };
    }>("/models"),
  loadModel: (modelId: string) =>
    requestJson<Record<string, any>>(`/models/${encodeURIComponent(modelId)}/load`, { method: "POST" }),
  unloadModel: (modelId: string) =>
    requestJson<Record<string, any>>(`/models/${encodeURIComponent(modelId)}/unload`, { method: "POST" }),

  explain: (payload: { query: string; policy: string; max_output_tokens?: number; num_ctx?: number }) =>
    requestJson<Record<string, any>>("/inference/explain", { method: "POST", body: JSON.stringify(payload) }),
  generate: (payload: Record<string, any>, signal?: AbortSignal) =>
    requestJson<OrchestrationResponse>("/inference/generate", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }),
  cancelRequest: (requestId: string) =>
    requestJson<{ request_id: string; cancellation_signaled: boolean; note: string }>(
      `/inference/cancel/${encodeURIComponent(requestId)}`,
      { method: "POST" }
    ),
  comparePolicies: (payload: {
    query: string;
    policies: string[];
    max_output_tokens?: number;
    timeout_seconds?: number;
    verification_mode?: string;
    use_exact_response_cache?: boolean;
    source_text?: string;
  }) => requestJson<Record<string, any>>("/inference/compare", { method: "POST", body: JSON.stringify(payload) }),

  verifyCheck: (payload: {
    query: string;
    response_text: string;
    source_text?: string;
    mode?: string;
    required_fields?: string[];
  }) => requestJson<VerificationResult>("/verification/check", { method: "POST", body: JSON.stringify(payload) }),

  cacheStatus: () => requestJson<CacheStatusResponse>("/cache/status"),
  cacheClear: (target: "exact" | "semantic" | "embedding" | "all") =>
    requestJson<{ target: string; cleared: Record<string, number>; current_status: CacheStatusResponse }>("/cache/clear", {
      method: "POST",
      body: JSON.stringify({ target }),
    }),

  analyticsSummary: (query = "") => requestJson<AnalyticsSummary>(`/analytics/summary${query ? `?${query}` : ""}`),
  analyticsRequests: (query = "") =>
    requestJson<{ total: number; page: number; page_size: number; items: Array<Record<string, any>> }>(
      `/analytics/requests${query ? `?${query}` : ""}`
    ),
  analyticsLatency: () => requestJson<{ sample_count: number; series: Array<Record<string, any>> }>("/analytics/latency"),
  analyticsResources: () => requestJson<{ sample_count: number; series: Array<Record<string, any>> }>("/analytics/resources"),
  analyticsRecovery: () => requestJson<{ sample_count: number; events: Array<Record<string, any>> }>("/analytics/recovery"),

  experimentsList: () => requestJson<{ experiments: Array<Record<string, any>> }>("/experiments"),
  experimentDetail: (id: string) => requestJson<Record<string, any>>(`/experiments/${encodeURIComponent(id)}`),
  experimentPlots: (id: string) =>
    requestJson<{ experiment_id: string; plots: Array<Record<string, any>> }>(`/experiments/${encodeURIComponent(id)}/plots`),
  demoBundle: () => requestJson<Record<string, any>>("/experiments/demo-bundle"),

  getSettings: () =>
    requestJson<{ settings: AppSettings; non_overridable_safety_policy: Record<string, number>; privacy_notice: string }>(
      "/settings"
    ),
  patchSettings: (patch: Partial<AppSettings>) =>
    requestJson<{ settings: AppSettings; updated: boolean }>("/settings", {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  resetSettings: () => requestJson<{ settings: AppSettings; reset: boolean }>("/settings/reset", { method: "POST" }),
};

export interface SseEventFrame {
  event: string;
  data: Record<string, any>;
}

export async function streamInferenceSse(
  payload: Record<string, any>,
  onEvent: (frame: SseEventFrame) => void,
  signal: AbortSignal
): Promise<void> {
  const res = await fetch(`${API_BASE}/inference/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok || !res.body) {
    let detail = `HTTP ${res.status}`;
    try {
      const j = await res.json();
      detail = j.detail || detail;
    } catch {
      /* ignore */
    }
    throw new ApiError(res.status, detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";

    for (const block of parts) {
      const lines = block.split("\n");
      let evt = "message";
      let dataStr = "";
      for (const line of lines) {
        if (line.startsWith("event:")) {
          evt = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataStr += line.slice(5).trim();
        }
      }
      if (dataStr) {
        try {
          onEvent({ event: evt, data: JSON.parse(dataStr) });
        } catch {
          onEvent({ event: evt, data: { raw: dataStr } });
        }
      }
    }
  }
}
