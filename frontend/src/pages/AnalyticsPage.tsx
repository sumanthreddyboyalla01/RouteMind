import { useCallback, useEffect, useState } from "react";
import { Download, RefreshCw } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../services/apiClient";
import type { AnalyticsSummary } from "../types/api";
import { Card, EmptyState, MetricTile, StatusBadge, fmtMb, fmtMs, fmtPct } from "../components/UiPrimitives";

export interface AnalyticsPageProps {
  demoMode: boolean;
}

export function AnalyticsPage({ demoMode }: AnalyticsPageProps) {
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [requests, setRequests] = useState<Array<Record<string, any>>>([]);
  const [totalRequests, setTotalRequests] = useState(0);
  const [page, setPage] = useState(1);
  const [latencySeries, setLatencySeries] = useState<Array<Record<string, any>>>([]);
  const [resourceSeries, setResourceSeries] = useState<Array<Record<string, any>>>([]);
  const [recoveryEvents, setRecoveryEvents] = useState<Array<Record<string, any>>>([]);
  const [filters, setFilters] = useState({ model: "", policy: "", status: "", verification_status: "", cache_status: "" });
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    if (demoMode) return;
    try {
      const qs = new URLSearchParams();
      if (filters.model) qs.set("model", filters.model);
      if (filters.policy) qs.set("policy", filters.policy);
      if (filters.status) qs.set("status", filters.status);
      if (filters.verification_status) qs.set("verification_status", filters.verification_status);
      if (filters.cache_status) qs.set("cache_status", filters.cache_status);
      const qStr = qs.toString();

      const reqQs = new URLSearchParams(qs);
      reqQs.set("page", String(page));
      reqQs.set("page_size", "15");

      const [sumRes, reqRes, latRes, resRes, recRes] = await Promise.all([
        api.analyticsSummary(qStr),
        api.analyticsRequests(reqQs.toString()),
        api.analyticsLatency(),
        api.analyticsResources(),
        api.analyticsRecovery(),
      ]);
      setSummary(sumRes);
      setRequests(reqRes.items || []);
      setTotalRequests(reqRes.total || 0);
      setLatencySeries(latRes.series || []);
      setResourceSeries(resRes.series || []);
      setRecoveryEvents(recRes.events || []);
      setError(null);
    } catch (e: any) {
      setError(e?.message || "Failed to load live request analytics.");
    }
  }, [demoMode, filters, page]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  if (demoMode) {
    return (
      <Card
        title="Live Request Analytics (Unavailable in Recorded Demo Mode)"
        subtitle="Analytics track real local requests sent during interactive server sessions. Switch to Experiments Explorer for Phase 1–5 historical data."
      >
        <EmptyState
          title="No live session analytics in Demo Mode"
          description="Live analytics strictly read sanitized local request telemetry (data/telemetry.jsonl). Historical benchmarks remain available on the Experiments Explorer page."
        />
      </Card>
    );
  }

  const modelDistData = Object.entries(summary?.model_distribution || {}).map(([name, count]) => ({ name, count }));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold">Live Request Analytics & Telemetry</h1>
          <p className="text-xs text-slate-400 light:text-slate-600">
            Operational telemetry sanitized of raw prompt and answer content by default. Request completion rate is NOT semantic accuracy.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void loadAll()}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-800 light:border-slate-300 light:bg-white"
          >
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </button>
          <a
            href="/api/v1/analytics/export?format=csv"
            download="routemind_sanitized_telemetry.csv"
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-800 light:border-slate-300 light:bg-white"
          >
            <Download className="h-3.5 w-3.5" /> Export CSV
          </a>
          <a
            href="/api/v1/analytics/export?format=json"
            download="routemind_sanitized_telemetry.json"
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-800 light:border-slate-300 light:bg-white"
          >
            <Download className="h-3.5 w-3.5" /> Export JSON
          </a>
        </div>
      </div>

      {error && <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">{error}</div>}

      <Card title="Filter Telemetry">
        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5 text-xs">
          <select
            value={filters.model}
            onChange={(e) => { setPage(1); setFilters((f) => ({ ...f, model: e.target.value })); }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 light:border-slate-300 light:bg-white"
          >
            <option value="">All Models</option>
            <option value="qwen2.5:0.5b">qwen2.5:0.5b</option>
            <option value="qwen2.5:1.5b">qwen2.5:1.5b</option>
          </select>
          <select
            value={filters.policy}
            onChange={(e) => { setPage(1); setFilters((f) => ({ ...f, policy: e.target.value })); }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 light:border-slate-300 light:bg-white"
          >
            <option value="">All Policies</option>
            <option value="switching_aware">switching_aware</option>
            <option value="balanced">balanced</option>
            <option value="small_first_fallback">small_first_fallback</option>
            <option value="neural_residency_fallback">neural_residency_fallback</option>
            <option value="always_0.5b">always_0.5b</option>
            <option value="always_1.5b">always_1.5b</option>
          </select>
          <select
            value={filters.status}
            onChange={(e) => { setPage(1); setFilters((f) => ({ ...f, status: e.target.value })); }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 light:border-slate-300 light:bg-white"
          >
            <option value="">All Outcomes</option>
            <option value="completed">completed</option>
            <option value="abstained">abstained</option>
            <option value="timed_out">timed_out</option>
            <option value="cancelled">cancelled</option>
            <option value="error">error</option>
          </select>
          <select
            value={filters.verification_status}
            onChange={(e) => { setPage(1); setFilters((f) => ({ ...f, verification_status: e.target.value })); }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 light:border-slate-300 light:bg-white"
          >
            <option value="">All Verification</option>
            <option value="VERIFIED">VERIFIED</option>
            <option value="INVALID">INVALID</option>
            <option value="UNCERTAIN">UNCERTAIN</option>
            <option value="UNSUPPORTED">UNSUPPORTED</option>
          </select>
          <select
            value={filters.cache_status}
            onChange={(e) => { setPage(1); setFilters((f) => ({ ...f, cache_status: e.target.value })); }}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 light:border-slate-300 light:bg-white"
          >
            <option value="">All Cache States</option>
            <option value="exact_hit_memory">exact_hit_memory</option>
            <option value="exact_hit_sqlite">exact_hit_sqlite</option>
            <option value="miss">miss</option>
          </select>
        </div>
      </Card>

      {summary?.empty ? (
        <EmptyState
          title="No recorded live requests matching current filters"
          description="Submit queries in the Inference Playground or clear filters to populate sanitized request telemetry."
        />
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <MetricTile label="Filtered Requests" value={String(summary?.sample_count ?? 0)} />
            <MetricTile
              label="Operational Completion"
              value={summary?.completion_rate != null ? fmtPct(summary.completion_rate) : "N/A"}
              hint="Operational only, not accuracy"
              tone="green"
            />
            <MetricTile label="Mean / P95 Latency" value={fmtMs(summary?.mean_latency_ms)} hint={`P95: ${fmtMs(summary?.p95_latency_ms)}`} />
            <MetricTile label="Mean Private RAM" value={fmtMb(summary?.mean_private_ram_mb)} hint={`Peak: ${fmtMb(summary?.peak_private_ram_mb)}`} />
            <MetricTile label="Model Switches" value={String(summary?.model_switch_count ?? 0)} tone="indigo" />
            <MetricTile
              label="Recovery / Exact Hit"
              value={summary?.recovery_activation_rate != null ? fmtPct(summary.recovery_activation_rate) : "0%"}
              hint={`Exact hit: ${summary?.exact_cache_hit_rate != null ? fmtPct(summary.exact_cache_hit_rate) : "0%"}`}
            />
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <Card title="End-to-End Request Latency (ms)" subtitle="Total user time vs runtime & overhead">
              <div className="h-52 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={latencySeries.slice(-40)}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis dataKey="request_id" tick={{ fontSize: 9 }} tickFormatter={(v) => String(v).slice(-6)} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip contentStyle={{ background: "#111827", borderColor: "#334155", fontSize: 11 }} />
                    <Line type="monotone" dataKey="total_user_latency_ms" name="Total (ms)" stroke="#6366f1" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="inference_runtime_ms" name="LLM Runtime (ms)" stroke="#14b8a6" strokeWidth={1.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card title="Peak Private RAM & Available Headroom" subtitle="Process-tree private MB & available RAM">
              <div className="h-52 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={resourceSeries.slice(-40)}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis dataKey="request_id" tick={{ fontSize: 9 }} tickFormatter={(v) => String(v).slice(-6)} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip contentStyle={{ background: "#111827", borderColor: "#334155", fontSize: 11 }} />
                    <Line type="monotone" dataKey="sampled_peak_process_tree_private_mb" name="Private Peak (MB)" stroke="#f59e0b" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="pre_inference_available_ram_mb" name="Avail RAM (MB)" stroke="#10b981" strokeWidth={1.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card title="Model Selection Counts" subtitle="Distribution across filtered records">
              <div className="h-52 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={modelDistData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 10 }} />
                    <Tooltip contentStyle={{ background: "#111827", borderColor: "#334155", fontSize: 11 }} />
                    <Bar dataKey="count" fill="#6366f1" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          </div>

          <Card
            title={`Sanitized Request History (${totalRequests} total)`}
            subtitle="Raw prompts and answers are excluded from analytics logs unless explicitly enabled in Settings"
            action={
              <div className="flex items-center gap-2 text-xs">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="rounded border border-slate-700 px-2 py-1 disabled:opacity-40 light:border-slate-300"
                >
                  Prev
                </button>
                <span>Page {page}</span>
                <button
                  type="button"
                  disabled={page * 15 >= totalRequests}
                  onClick={() => setPage((p) => p + 1)}
                  className="rounded border border-slate-700 px-2 py-1 disabled:opacity-40 light:border-slate-300"
                >
                  Next
                </button>
              </div>
            }
          >
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-[11px] text-slate-400">
                  <tr>
                    <th className="py-2 pr-3">Request ID</th>
                    <th className="py-2 pr-3">Policy</th>
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Outcome</th>
                    <th className="py-2 pr-3">Verification</th>
                    <th className="py-2 pr-3">Cache</th>
                    <th className="py-2 pr-3">Latency</th>
                    <th className="py-2 pr-3">Priv RAM</th>
                    <th className="py-2">Chars / SHA</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {requests.map((r) => (
                    <tr key={r.request_id}>
                      <td className="py-2 pr-3 font-mono text-[11px]">{String(r.request_id).slice(0, 12)}</td>
                      <td className="py-2 pr-3 font-mono">{r.policy_name}</td>
                      <td className="py-2 pr-3 font-mono">{r.final_selected_model || r.selected_candidate || "—"}</td>
                      <td className="py-2 pr-3">
                        <StatusBadge tone={r.outcome_status === "completed" ? "green" : r.outcome_status === "abstained" ? "amber" : "red"}>
                          {r.outcome_status}
                        </StatusBadge>
                      </td>
                      <td className="py-2 pr-3">{r.final_verification?.status || "NONE"}</td>
                      <td className="py-2 pr-3 font-mono text-[11px]">{r.response_cache_status || r.embedding_cache_status || "—"}</td>
                      <td className="py-2 pr-3 font-mono">{fmtMs(r.total_user_latency_ms)}</td>
                      <td className="py-2 pr-3 font-mono">{fmtMb(r.sampled_peak_process_tree_private_mb)}</td>
                      <td className="py-2 font-mono text-[11px] text-slate-400">
                        {r.query_chars ?? "?"}ch · {String(r.query_sha256 || "").slice(0, 8)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          {recoveryEvents.length > 0 && (
            <Card title="Recent Verification & Recovery Events" subtitle={`${recoveryEvents.length} multi-attempt or verified requests recorded`}>
              <div className="space-y-1.5 text-xs">
                {recoveryEvents.slice(0, 8).map((ev) => (
                  <div key={ev.request_id} className="flex flex-wrap items-center justify-between gap-2 rounded border border-slate-800 bg-slate-950/50 px-3 py-1.5 light:border-slate-200 light:bg-slate-50">
                    <span className="font-mono">{String(ev.request_id).slice(0, 12)} · {ev.policy_name}</span>
                    <span>
                      {ev.initial_model || "—"} → {ev.final_model || "—"} ({ev.attempt_count} attempts, {ev.recovery_action || "none"})
                    </span>
                    <StatusBadge tone={ev.final_verification?.status === "VERIFIED" ? "green" : "slate"}>
                      {ev.final_verification?.status || ev.final_source}
                    </StatusBadge>
                  </div>
                ))}
              </div>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
