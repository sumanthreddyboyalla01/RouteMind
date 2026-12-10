import React, { useEffect, useState } from "react";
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
import { Card, EmptyState, MetricTile, StatusBadge, fmtMb, fmtMs, fmtPct } from "../components/UiPrimitives";
import type { AnalyticsSummary, CacheStatusResponse, HardwareResponse, HealthResponse } from "../types/api";
import { RECORDED_DEMO_BUNDLE } from "../data/recordedDemoFallback";

export function OverviewPage({
  health,
  hardware,
  demoMode,
  pollIntervalMs,
}: {
  health: HealthResponse | null;
  hardware: HardwareResponse | null;
  demoMode: boolean;
  pollIntervalMs: number;
}) {
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [recent, setRecent] = useState<Array<Record<string, any>>>([]);
  const [latSeries, setLatSeries] = useState<Array<Record<string, any>>>([]);
  const [cacheSt, setCacheSt] = useState<CacheStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (demoMode) return;
    let active = true;
    const load = async () => {
      if (document.visibilityState === "hidden") return;
      try {
        const [s, r, l, c] = await Promise.all([
          api.analyticsSummary(),
          api.analyticsRequests("page=1&page_size=8"),
          api.analyticsLatency(),
          api.cacheStatus(),
        ]);
        if (!active) return;
        setSummary(s);
        setRecent(r.items);
        setLatSeries(l.series.slice(-25));
        setCacheSt(c);
        setError(null);
      } catch (err: any) {
        if (active) setError(err?.message ?? "Failed to fetch live overview metrics");
      }
    };
    load();
    const timer = setInterval(load, Math.max(3000, pollIntervalMs));
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [demoMode, pollIntervalMs]);

  if (demoMode) {
    const p7 = RECORDED_DEMO_BUNDLE.phase7_final_eval;
    return (
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h1 className="text-lg font-bold">RouteMind — Recorded Portfolio Overview</h1>
            <p className="text-xs text-slate-400 light:text-slate-600">
              RouteMind is a local AI inference orchestration platform that predicts language-model performance and balances response quality, latency, memory consumption, and execution reliability under hardware constraints.
            </p>
          </div>
          <StatusBadge tone="amber">RECORDED DEMO — NOT LIVE TELEMETRY</StatusBadge>
        </div>
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
          <MetricTile label="Inference Mode" value="Recorded Demo" tone="amber" hint="Live inference requires local setup" />
          <MetricTile label="Router Model" value="31,683 params" tone="indigo" hint="424-d input, v1 frozen (0.7851 AUC)" />
          <MetricTile label="Phase 7 Final Runs" value="693 paired" tone="teal" hint="99 stratified queries × 7 strategies" />
          <MetricTile label="Exact Cache Scaling" value="272 → 76 ms" tone="green" hint="-72.1% at 75% exact repeat rate" />
        </div>
        <Card
          title="Phase 7 Independent Evaluation — Latency vs Private RAM (Recorded Subset, n=99 / 90 Objective)"
          subtitle="Always 1.5B achieved highest accuracy (38.9%); switching_aware_v2 saved -45.3% private RAM (794.5 MB vs 1,453.7 MB); neural_residency_fallback scored 28.9% (+18.9 pp over 0.5B)"
        >
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={[...p7.policy_summaries]}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="policy" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }} />
                <Bar dataKey="mean_total_latency_ms" name="Mean Latency (ms)" fill="#6366f1" />
                <Bar dataKey="mean_private_ram_mb" name="Mean Private RAM (MB)" fill="#14b8a6" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Card title="Run RouteMind Locally (Zero Paid APIs)">
            <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3 text-[11px] font-mono text-slate-200">
{`git clone https://github.com/sumanthreddyboyalla01/RouteMind.git
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:1.5b
python -m pip install -r requirements-runtime.txt
python scripts/launch.py start`}
            </pre>
          </Card>
          <Card title="Key Portfolio Takeaways (Verified & Honest)">
            <ul className="space-y-1.5 text-xs text-slate-300 light:text-slate-700">
              <li>• <strong>No synthetic superiority claims:</strong> Static <code>qwen2.5:1.5b</code> remained strongest on hard Phase 7 tasks (<code>38.9%</code> vs <code>28.9%</code> neural fallback); non-inferiority within <code>−5.0 pp</code> was not established.</li>
              <li>• <strong>Pareto memory &amp; recovery wins:</strong> Deterministic verification + zero-switch retry recovered <code>+8 / 0</code> failures; <code>switching_aware_v2</code> cut private RAM by <code>45.3%</code>.</li>
              <li>• <strong>Conservative safety by default:</strong> <code>qwen3.5:4b</code> excluded, <code>0/64</code> semantic trap false hits (disabled by default due to statistical CI bound), <code>127.0.0.1</code> only.</li>
            </ul>
          </Card>
        </div>
      </div>
    );
  }

  const hw = hardware?.current;
  const hist = hardware?.history ?? [];
  const modelChartData = Object.entries(summary?.model_distribution ?? {}).map(([k, v]) => ({ name: k, count: v }));
  const statusChartData = Object.entries(summary?.status_distribution ?? {}).map(([k, v]) => ({ name: k, count: v }));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold">Overview Dashboard</h1>
          <p className="text-xs text-slate-400">Live runtime telemetry only — separate from recorded benchmark summaries.</p>
        </div>
        {error && <StatusBadge tone="red">{error}</StatusBadge>}
      </div>

      {/* Primary KPI Grid */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <MetricTile
          label="Inference Engine"
          value={health?.ollama_reachable ? "Online" : "Offline"}
          tone={health?.ollama_reachable ? "green" : "red"}
          hint={health?.ollama_version ? `Ollama ${health.ollama_version}` : "127.0.0.1:11434 unreachable"}
        />
        <MetricTile
          label="Loaded Model(s)"
          value={hw?.resident_models?.length ? hw.resident_models.join(", ") : "None"}
          tone="indigo"
          hint={`Router: ${health?.router_artifact_version ? "v1 active" : "unavailable"}`}
        />
        <MetricTile
          label="Scheduler Load"
          value={`${hw?.active_requests ?? 0} active / ${hw?.queue_depth ?? 0} queued`}
          tone="slate"
          hint="max_concurrent=1 (CPU safe)"
        />
        <MetricTile
          label="ResourceGuard"
          value={(hw?.resource_guard_status ?? "unknown").toUpperCase()}
          tone={hw?.resource_guard_allowed ? "green" : "red"}
          hint={`${fmtMb(hw?.ram_available_mb)} free (${hw?.ram_percent?.toFixed(1) ?? "?"}% used)`}
        />
        <MetricTile
          label="Completion Rate"
          value={fmtPct(summary?.completion_rate)}
          tone="green"
          hint={`N=${summary?.sample_count ?? 0} live requests`}
        />
        <MetricTile
          label="Mean / P95 Latency"
          value={`${fmtMs(summary?.mean_latency_ms)} / ${fmtMs(summary?.p95_latency_ms)}`}
          tone="teal"
          hint="Live user-perceived latency"
        />
        <MetricTile
          label="CPU Utilization"
          value={hw?.cpu_percent != null ? `${hw.cpu_percent.toFixed(1)}%` : "N/A"}
          tone="slate"
          hint={`${hw?.cpu_physical_cores ?? "?"}P / ${hw?.cpu_logical_cores ?? "?"}L cores`}
        />
        <MetricTile
          label="Exact Cache Hit Rate"
          value={cacheSt ? fmtPct(cacheSt.exact_cache.hit_rate) : "N/A"}
          tone="indigo"
          hint={`${cacheSt?.exact_cache.hits ?? 0} hits / ${cacheSt?.exact_cache.lookups ?? 0} lookups`}
        />
      </div>

      {/* Live Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Live Memory Utilization Trend" subtitle="Sampled host RAM % (excludes fabricated history)">
          {hist.length === 0 ? (
            <EmptyState title="Waiting for hardware samples" description="Hardware snapshots append as polling runs." />
          ) : (
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={hist}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="timestamp_utc" hide />
                  <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }} />
                  <Line type="monotone" dataKey="ram_percent" name="System RAM %" stroke="#14b8a6" dot={false} strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>

        <Card title="Recent Request Latency Trend" subtitle="End-to-end latency over executed live requests">
          {latSeries.length === 0 ? (
            <EmptyState
              title="No Live Requests Executed Yet"
              description="Submit a prompt in Inference Playground to populate live latency charts (never fabricated)."
            />
          ) : (
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={latSeries}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="model" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }} />
                  <Bar dataKey="total_user_latency_ms" name="Total Latency (ms)" fill="#6366f1" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>
      </div>

      {/* Distributions + Recent Activity */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Card title="Model Selection Distribution">
          {modelChartData.length === 0 ? (
            <EmptyState title="No selections logged" description="Run live requests to observe model routing counts." />
          ) : (
            <div className="space-y-1.5 text-xs">
              {modelChartData.map((d) => (
                <div key={d.name} className="flex items-center justify-between rounded bg-slate-800/60 px-2.5 py-1.5 light:bg-slate-100">
                  <span className="font-mono">{d.name}</span>
                  <span className="font-semibold">{d.count}</span>
                </div>
              ))}
            </div>
          )}
        </Card>

        <Card title="Status & Verification Outcomes">
          {statusChartData.length === 0 ? (
            <EmptyState title="No verification records" description="Run live verified requests to populate outcomes." />
          ) : (
            <div className="space-y-1.5 text-xs">
              {statusChartData.map((d) => (
                <div key={d.name} className="flex items-center justify-between rounded bg-slate-800/60 px-2.5 py-1.5 light:bg-slate-100">
                  <span>{d.name}</span>
                  <span className="font-semibold">{d.count}</span>
                </div>
              ))}
            </div>
          )}
        </Card>

        <Card title="Recent Telemetry Activity" subtitle="Prompts hashed for privacy">
          {recent.length === 0 ? (
            <EmptyState title="Empty Request Log" description="Zero live telemetry rows found in JSONL store." />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-1 pr-2">Model</th>
                    <th className="py-1 pr-2">Status</th>
                    <th className="py-1">Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {recent.map((r) => (
                    <tr key={r.request_id} className="border-b border-slate-800/50">
                      <td className="py-1.5 pr-2 font-mono">{r.final_selected_model ?? r.selected_candidate ?? "none"}</td>
                      <td className="py-1.5 pr-2">{r.outcome_status}</td>
                      <td className="py-1.5 tabular-nums">{fmtMs(r.total_user_latency_ms)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
