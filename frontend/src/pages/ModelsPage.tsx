import React, { useEffect, useState } from "react";
import { api } from "../services/apiClient";
import { Card, EmptyState, StatusBadge, fmtMb, fmtMs, fmtPct } from "../components/UiPrimitives";
import type { CandidateModelEntry } from "../types/api";

export function ModelsPage({ demoMode }: { demoMode: boolean }) {
  const [models, setModels] = useState<CandidateModelEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [msg, setMsg] = useState<string | null>(null);

  const refresh = async () => {
    if (demoMode) return;
    setLoading(true);
    try {
      const res = await api.models();
      setModels(res.models);
      setMsg(null);
    } catch (err: any) {
      setMsg(err?.message ?? "Failed to inspect model registry");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    refresh();
  }, [demoMode]);

  const handleLoad = async (id: string) => {
    setBusyId(id);
    try {
      const res = await api.loadModel(id);
      setMsg(`Loaded ${id}: ${res.reason}`);
      await refresh();
    } catch (err: any) {
      setMsg(`Load refused for ${id}: ${err?.message}`);
    } finally {
      setBusyId(null);
    }
  };

  const handleUnload = async (id: string) => {
    setBusyId(id);
    try {
      const res = await api.unloadModel(id);
      setMsg(`Unload ${id}: ${res.unloaded ? "unloaded cleanly" : "refused (active or already unloaded)"}`);
      await refresh();
    } catch (err: any) {
      setMsg(`Unload refused for ${id}: ${err?.message}`);
    } finally {
      setBusyId(null);
    }
  };

  if (demoMode) {
    return (
      <div className="space-y-4">
        <h1 className="text-lg font-bold">Model Registry (Recorded Demo Reference)</h1>
        <Card subtitle="Recorded candidate catalog configured in frozen Phase 3 bundle">
          <div className="space-y-2 text-xs">
            <div className="rounded border border-slate-800 p-3">
              <strong>qwen2.5:0.5b</strong> — 494.03M, Q4_K_M, ~397.8 MB — Router Supported (Active Candidate)
            </div>
            <div className="rounded border border-slate-800 p-3">
              <strong>qwen2.5:1.5b</strong> — 1.5B, Q4_K_M, ~986.1 MB — Router Supported (Active Candidate)
            </div>
            <div className="rounded border border-amber-500/40 bg-amber-500/10 p-3 text-amber-200">
              <strong>qwen3.5:4b</strong> — Excluded from default routing due to CPU/RAM memory pressure.
            </div>
          </div>
        </Card>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold">Model Registry & Operational Metrics</h1>
          <p className="text-xs text-slate-400">
            Live discovery from Ollama with SHA-256 router catalog verification. Visiting this page never triggers automatic loads.
          </p>
        </div>
        <button
          type="button"
          onClick={refresh}
          disabled={loading}
          className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs hover:bg-slate-800 light:border-slate-300"
        >
          {loading ? "Refreshing..." : "Refresh Discovery"}
        </button>
      </div>

      {msg && (
        <div role="status" className="rounded-lg border border-slate-700 bg-slate-900 p-2.5 text-xs text-slate-200">
          {msg}
        </div>
      )}

      {models.length === 0 ? (
        <EmptyState title="No Models Discovered" description="Ensure Ollama is running locally and FastAPI backend is reachable." />
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {models.map((m) => (
            <Card
              key={m.model_id}
              title={m.model_id}
              subtitle={`${m.parameter_count ?? "?"} | ${m.quantization_format ?? "?"} | Size: ${fmtMb(m.file_size_mb)}`}
              action={
                <div className="flex flex-wrap gap-1.5">
                  <StatusBadge tone={m.loaded ? "green" : "slate"}>{m.loaded ? "Loaded" : "Unloaded"}</StatusBadge>
                  <StatusBadge tone={m.router_supported && !m.excluded_by_policy ? "indigo" : "amber"}>
                    {m.excluded_by_policy ? "Excluded (4B Policy)" : m.router_supported ? "Router Supported" : "Unsupported"}
                  </StatusBadge>
                </div>
              }
            >
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div>Digest Status: <strong className={m.digest_status === "verified" ? "text-emerald-400" : "text-amber-300"}>{m.digest_status}</strong></div>
                <div>Digest Prefix: <code className="font-mono">{m.digest ? m.digest.slice(0, 12) : "N/A"}</code></div>
                <div>Operational Calls: <strong>{m.operational_stats?.total_requests ?? 0}</strong></div>
                <div>Op Success Rate: <strong>{fmtPct(m.operational_stats?.operational_success_rate)}</strong></div>
                <div>Mean Latency: <strong>{fmtMs(m.operational_stats?.mean_observed_latency_ms)}</strong></div>
                <div>Peak Priv RAM: <strong>{fmtMb(m.operational_stats?.peak_private_memory_mb)}</strong></div>
                <div className="col-span-2 text-slate-400">
                  Last Success: {m.operational_stats?.last_successful_inference_utc ?? m.last_successful_execution_utc ?? "None yet"}
                </div>
                {(m.operational_stats?.last_failure_category || m.recent_failure_info) && (
                  <div className="col-span-2 text-rose-400">
                    Last Failure: {m.operational_stats?.last_failure_category ?? m.recent_failure_info}
                  </div>
                )}
              </div>

              {m.excluded_by_policy ? (
                <p className="mt-3 rounded bg-amber-500/10 p-2 text-xs text-amber-300">
                  {m.excluded_reason ?? "Excluded from default loading & routing to prevent host OOM thrashing."}
                </p>
              ) : (
                <div className="mt-3 flex gap-2">
                  <button
                    type="button"
                    disabled={busyId === m.model_id || m.loaded || !m.available}
                    onClick={() => handleLoad(m.model_id)}
                    className="rounded-lg bg-indigo-600 px-3 py-1 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-40"
                  >
                    Guarded Load
                  </button>
                  <button
                    type="button"
                    disabled={busyId === m.model_id || !m.loaded}
                    onClick={() => handleUnload(m.model_id)}
                    className="rounded-lg border border-slate-700 px-3 py-1 text-xs text-slate-300 hover:bg-slate-800 disabled:opacity-40 light:border-slate-300 light:text-slate-700"
                  >
                    Safe Unload
                  </button>
                </div>
              )}
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
