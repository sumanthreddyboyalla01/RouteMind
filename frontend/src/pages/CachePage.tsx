import { useCallback, useEffect, useState } from "react";
import { Database, Play, Trash2 } from "lucide-react";
import { api } from "../services/apiClient";
import type { CacheStatusResponse, OrchestrationResponse } from "../types/api";
import { Card, ConfirmDialog, MetricTile, StatusBadge, fmtMs, fmtPct } from "../components/UiPrimitives";

export interface CachePageProps {
  demoMode: boolean;
}

function fmtBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function CachePage({ demoMode }: CachePageProps) {
  const [status, setStatus] = useState<CacheStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirmTarget, setConfirmTarget] = useState<"exact" | "semantic" | "embedding" | "all" | null>(null);
  const [clearNote, setClearNote] = useState<string | null>(null);

  const [demoPrompt, setDemoPrompt] = useState("Compute 18 * 14 and give only the final integer.");
  const [demoPolicy, setDemoPolicy] = useState("always_0.5b");
  const [demoRunning, setDemoRunning] = useState(false);
  const [demoPair, setDemoPair] = useState<{ first: OrchestrationResponse; second: OrchestrationResponse } | null>(null);

  const refresh = useCallback(async () => {
    if (demoMode) return;
    try {
      const res = await api.cacheStatus();
      setStatus(res);
      setError(null);
    } catch (e: any) {
      setError(e?.message || "Failed to load cache telemetry.");
    }
  }, [demoMode]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  async function handleClear(target: "exact" | "semantic" | "embedding" | "all") {
    setConfirmTarget(null);
    try {
      const res = await api.cacheClear(target);
      setStatus(res.current_status);
      setClearNote(`Cleared cache layer '${target}': ${JSON.stringify(res.cleared)}`);
    } catch (e: any) {
      setError(e?.message || "Failed to clear cache.");
    }
  }

  async function runRepeatDemo() {
    setDemoRunning(true);
    setError(null);
    setDemoPair(null);
    try {
      const basePayload = {
        query: demoPrompt,
        policy: demoPolicy,
        max_output_tokens: 64,
        timeout_seconds: 60,
        verification_mode: "verified",
        use_exact_response_cache: true,
        use_semantic_cache: false,
      };
      const first = await api.generate(basePayload);
      const second = await api.generate(basePayload);
      setDemoPair({ first, second });
      await refresh();
    } catch (e: any) {
      setError(e?.message || "2-call exact-cache speedup test failed.");
    } finally {
      setDemoRunning(false);
    }
  }

  const emb = status?.embedding_cache;
  const exact = status?.exact_cache;
  const sem = status?.semantic_cache;

  const speedup =
    demoPair && demoPair.second.timing.total_user_latency_ms > 0
      ? demoPair.first.timing.total_user_latency_ms / demoPair.second.timing.total_user_latency_ms
      : null;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold">Cache Telemetry & Controls</h1>
          <p className="text-xs text-slate-400 light:text-slate-600">
            Inspect Embedding, Exact Response, and gated Semantic Cache health, hit rates, storage footprints, and run live repeat speedup checks.
          </p>
        </div>
        {!demoMode && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void refresh()}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-800 light:border-slate-300 light:bg-white"
            >
              Refresh
            </button>
            <button
              type="button"
              onClick={() => setConfirmTarget("all")}
              className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/10 px-2.5 py-1.5 text-xs font-medium text-rose-400 hover:bg-rose-500/20"
            >
              <Trash2 className="h-3.5 w-3.5" /> Clear All Caches
            </button>
          </div>
        )}
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">{error}</div>
      )}
      {clearNote && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">{clearNote}</div>
      )}

      {demoMode && (
        <Card title="Recorded Cache Benchmark Reference" subtitle="Phase 7 cache workload scaling (results/phase7_cache_workloads.json) & 120-case adversarial audit">
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <MetricTile label="0% → 75% Repeat Latency" value="272 → 76 ms" tone="green" hint="-72.1% mean latency in repeat workload" />
            <MetricTile label="Exact Mem Cache Hit" value="~1.0 ms" tone="green" hint="0.905–0.987 ms across Phase 7 mixes" />
            <MetricTile label="Adversarial Traps (n=64)" value="0 / 64 reuse" tone="indigo" hint="81.25% equiv hits (13/16) on held-out eval" />
            <MetricTile label="Semantic Default State" value="Disabled" tone="amber" hint="Kept OFF (95% CI upper risk bound 5.66%)" />
          </div>
        </Card>
      )}

      {!demoMode && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          <Card
            title="Exact Response Cache"
            subtitle={exact ? `Schema ${exact.schema_version}` : "Loading..."}
            action={
              <button
                type="button"
                onClick={() => setConfirmTarget("exact")}
                className="rounded border border-slate-700 px-2 py-1 text-[11px] hover:bg-slate-800 light:border-slate-300"
              >
                Clear Exact
              </button>
            }
          >
            <div className="grid grid-cols-2 gap-2.5">
              <MetricTile label="Hit Rate" value={exact ? fmtPct(exact.hit_rate) : "N/A"} tone="green" />
              <MetricTile label="Hits / Lookups" value={exact ? `${exact.hits} / ${exact.lookups}` : "0 / 0"} />
              <MetricTile label="Entries (Mem / DB)" value={exact ? `${exact.memory_entries} / ${exact.sqlite_entries}` : "—"} />
              <MetricTile label="Disk + Payload" value={exact ? fmtBytes(exact.sqlite_file_bytes + exact.payload_bytes) : "—"} />
            </div>
            <div className="mt-3 flex flex-wrap gap-2 text-[11px]">
              <StatusBadge tone={exact?.persist_response_content ? "amber" : "green"}>
                {exact?.persist_response_content ? "Disk persistence: OPT-IN ON" : "Disk persistence: OFF (privacy default)"}
              </StatusBadge>
            </div>
          </Card>

          <Card
            title="Embedding Cache"
            subtitle="Content-hash query embedding store"
            action={
              <button
                type="button"
                onClick={() => setConfirmTarget("embedding")}
                className="rounded border border-slate-700 px-2 py-1 text-[11px] hover:bg-slate-800 light:border-slate-300"
              >
                Clear Emb
              </button>
            }
          >
            {emb ? (
              <div className="grid grid-cols-2 gap-2.5">
                <MetricTile label="Hit Rate" value={emb.hit_rate != null ? fmtPct(emb.hit_rate) : "N/A"} tone="teal" />
                <MetricTile label="Mem / DB Hits" value={`${emb.memory_hits} / ${emb.sqlite_hits}`} hint={`${emb.misses} misses`} />
                <MetricTile label="Entries (Mem / DB)" value={`${emb.memory_entries} / ${emb.sqlite_entries}`} />
                <MetricTile label="Last Lookup" value={fmtMs(emb.last_lookup_ms)} />
              </div>
            ) : (
              <p className="text-xs text-slate-400">Embedding cache telemetry unavailable (heuristic-only fallback active).</p>
            )}
          </Card>

          <Card
            title="Semantic Cache (Experimental Guarded)"
            subtitle="Similarity + constraint equivalence guard"
            action={
              <button
                type="button"
                onClick={() => setConfirmTarget("semantic")}
                className="rounded border border-slate-700 px-2 py-1 text-[11px] hover:bg-slate-800 light:border-slate-300"
              >
                Clear Semantic
              </button>
            }
          >
            <div className="mb-2">
              <StatusBadge tone={sem?.enabled ? "amber" : "slate"}>
                {sem?.enabled ? "Semantic Cache: ENABLED (Opt-In)" : "Semantic Cache: DISABLED (Default Safe Mode)"}
              </StatusBadge>
            </div>
            <div className="grid grid-cols-2 gap-2.5">
              <MetricTile label="Hits / Lookups" value={sem ? `${sem.hits} / ${sem.lookups}` : "0 / 0"} />
              <MetricTile label="Guard Rejections" value={sem ? String(sem.rejections) : "0"} tone="amber" hint="Blocked non-equivalent reuse" />
              <MetricTile label="Entries (Mem / DB)" value={sem ? `${sem.memory_entries} / ${sem.sqlite_entries}` : "—"} />
              <MetricTile label="SQLite Storage" value={sem ? fmtBytes(sem.sqlite_file_bytes) : "—"} />
            </div>
          </Card>
        </div>
      )}

      {!demoMode && (
        <Card
          title="Live 2-Call Exact-Repeat Speedup Demo"
          subtitle="Issues the same query twice sequentially to demonstrate real cold/cache-miss vs verified exact-cache hit timing"
        >
          <div className="flex flex-col gap-3 sm:flex-row">
            <input
              value={demoPrompt}
              onChange={(e) => setDemoPrompt(e.target.value)}
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-mono light:border-slate-300 light:bg-white"
              aria-label="Exact cache demo query"
            />
            <select
              value={demoPolicy}
              onChange={(e) => setDemoPolicy(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs light:border-slate-300 light:bg-white"
            >
              <option value="always_0.5b">always_0.5b</option>
              <option value="switching_aware">switching_aware</option>
              <option value="small_first_fallback">small_first_fallback</option>
            </select>
            <button
              type="button"
              onClick={() => void runRepeatDemo()}
              disabled={demoRunning || !demoPrompt.trim()}
              className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" /> {demoRunning ? "Running 2 Calls..." : "Run 2-Call Demo"}
            </button>
          </div>

          {demoPair && (
            <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs light:border-slate-200 light:bg-slate-50">
                <div className="flex items-center justify-between">
                  <span className="font-semibold">Call #1 (Initial)</span>
                  <StatusBadge tone={demoPair.first.response_cache_status === "miss" ? "amber" : "teal"}>
                    {demoPair.first.response_cache_status}
                  </StatusBadge>
                </div>
                <div className="mt-1 font-mono text-base font-semibold">{fmtMs(demoPair.first.timing.total_user_latency_ms)}</div>
                <div className="mt-1 text-[11px] text-slate-400">
                  Model: {demoPair.first.selected_model || "—"} | Answer: {demoPair.first.text.slice(0, 60)}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs light:border-slate-200 light:bg-slate-50">
                <div className="flex items-center justify-between">
                  <span className="font-semibold">Call #2 (Repeat)</span>
                  <StatusBadge tone={demoPair.second.response_cache_status.includes("hit") ? "green" : "amber"}>
                    {demoPair.second.response_cache_status}
                  </StatusBadge>
                </div>
                <div className="mt-1 font-mono text-base font-semibold text-emerald-400">{fmtMs(demoPair.second.timing.total_user_latency_ms)}</div>
                <div className="mt-1 text-[11px] text-slate-400">
                  Cache Lookup: {fmtMs(demoPair.second.timing.response_cache_lookup_ms)} | Source: {demoPair.second.final_source}
                </div>
              </div>
              <MetricTile
                label="Measured Run Speedup"
                value={speedup ? `${speedup.toFixed(1)}x` : "N/A"}
                tone={speedup && speedup > 2 ? "green" : "slate"}
                hint="Specific to this identical repeat query"
              />
            </div>
          )}
        </Card>
      )}

      <Card title="Cache Safety & Privacy Invariants">
        <ul className="grid grid-cols-1 gap-2 text-xs text-slate-400 light:text-slate-600 md:grid-cols-2">
          <li className="flex items-start gap-2">
            <Database className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-400" />
            <span>Exact cache keys partition cleanly by policy mode, system prompt, prompt text hash, token limit, and verification version.</span>
          </li>
          <li className="flex items-start gap-2">
            <Database className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-400" />
            <span>Only responses that pass verification (`VERIFIED` or strict non-rejected states) are admitted into cache storage.</span>
          </li>
        </ul>
      </Card>

      <ConfirmDialog
        open={confirmTarget !== null}
        title={confirmTarget ? `Clear '${confirmTarget}' cache?` : ""}
        message={confirmTarget ? `This clears stored local entries for '${confirmTarget}'. Frozen Phase 3 router artifacts and historical benchmark records are never affected.` : ""}
        confirmLabel="Confirm Clear"
        onCancel={() => setConfirmTarget(null)}
        onConfirm={() => confirmTarget && void handleClear(confirmTarget)}
      />
    </div>
  );
}
