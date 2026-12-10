import { useCallback, useEffect, useState } from "react";
import { Archive, BarChart2 } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../services/apiClient";
import { RECORDED_DEMO_BUNDLE } from "../data/recordedDemoFallback";
import { Card, MetricTile, StatusBadge, fmtMb, fmtMs, fmtPct } from "../components/UiPrimitives";

export interface ExperimentsPageProps {
  demoMode: boolean;
}

export function ExperimentsPage({ demoMode }: ExperimentsPageProps) {
  const [experiments, setExperiments] = useState<Array<Record<string, any>>>([]);
  const [selectedId, setSelectedId] = useState<string>("phase7_final_eval");
  const [detail, setDetail] = useState<Record<string, any> | null>(null);
  const [plots, setPlots] = useState<Array<Record<string, any>>>([]);
  const [error, setError] = useState<string | null>(null);

  const loadList = useCallback(async () => {
    if (demoMode) {
      setExperiments([
        { experiment_id: "phase7_final_eval", phase: "Phase 7", title: "Phase 7 Frozen Independent Evaluation & Pareto Study (99 queries × 7 policies)", dataset_version: "routemind_final_v7", available: true, plots_count: 5, notes: "Recorded demo summary" },
        { experiment_id: "phase5_adaptive_eval", phase: "Phase 5", title: "Phase 5 Frozen Evaluation & Ablation Study (36 queries × 7 policies)", dataset_version: "adaptive_v5.0.0", available: true, plots_count: 3, notes: "Recorded demo summary" },
        { experiment_id: "phase4_live_pilot", phase: "Phase 4", title: "Phase 4 Controlled Live Orchestration Benchmark (30 queries × 9 policies)", dataset_version: "live_eval_v4", available: true, plots_count: 3, notes: "Recorded demo summary" },
        { experiment_id: "phase3_router_test", phase: "Phase 3", title: "Phase 3 Frozen Held-Out Test Evaluation (150 unseen queries)", dataset_version: "routemind_v2.0.0", available: true, plots_count: 3, notes: "Recorded demo summary" },
      ]);
      return;
    }
    try {
      const res = await api.experimentsList();
      setExperiments(res.experiments || []);
      setError(null);
    } catch (e: any) {
      setError(e?.message || "Failed to load experiments catalog.");
    }
  }, [demoMode]);

  useEffect(() => {
    void loadList();
  }, [loadList]);

  useEffect(() => {
    if (demoMode) {
      if (selectedId === "phase7_final_eval") {
        setDetail({
          experiment_id: "phase7_final_eval",
          phase: "Phase 7",
          title: "Phase 7 Frozen Independent Evaluation & Pareto Study (99 stratified queries × 7 policies)",
          dataset_version: "routemind_final_v7",
          notes: "90 objectively evaluable + 9 open-ended queries (693 paired live CPU observations).",
          summary: RECORDED_DEMO_BUNDLE.phase7_final_eval,
        });
      } else if (selectedId === "phase5_adaptive_eval") {
        setDetail({
          experiment_id: "phase5_adaptive_eval",
          phase: "Phase 5",
          title: "Phase 5 Frozen Evaluation & Ablation Study (36 queries × 7 policies)",
          dataset_version: "adaptive_v5.0.0",
          notes: "Historical recorded evaluation (28 evaluable queries per policy).",
          summary: RECORDED_DEMO_BUNDLE.phase5_adaptive_eval,
        });
      } else if (selectedId === "phase4_live_pilot") {
        setDetail({
          experiment_id: "phase4_live_pilot",
          phase: "Phase 4",
          title: "Phase 4 Controlled Live Orchestration Benchmark (30 queries × 9 policies)",
          dataset_version: "live_eval_v4",
          notes: "Historical recorded evaluation.",
          summary: RECORDED_DEMO_BUNDLE.phase4_live_benchmark,
        });
      } else {
        setDetail({
          experiment_id: "phase3_router_test",
          phase: "Phase 3",
          title: "Phase 3 Frozen Held-Out Test Evaluation (150 unseen queries)",
          dataset_version: "routemind_v2.0.0",
          notes: "Recorded router bundle metadata snapshot.",
          summary: RECORDED_DEMO_BUNDLE.router_metadata,
        });
      }
      if (selectedId === "phase7_final_eval") {
        setPlots([
          { name: "01_final_accuracy_comparison.png", format: "png", url: "./plots/01_final_accuracy_comparison.png" },
          { name: "02_pareto_tradeoffs.png", format: "png", url: "./plots/02_pareto_tradeoffs.png" },
          { name: "03_switches_and_recovery.png", format: "png", url: "./plots/03_switches_and_recovery.png" },
          { name: "04_cache_scaling_and_adversarial.png", format: "png", url: "./plots/04_cache_scaling_and_adversarial.png" },
          { name: "05_embedding_ablation_and_bundle.png", format: "png", url: "./plots/05_embedding_ablation_and_bundle.png" },
        ]);
      } else {
        setPlots([]);
      }
      return;
    }

    let active = true;
    (async () => {
      try {
        const [d, p] = await Promise.all([api.experimentDetail(selectedId), api.experimentPlots(selectedId)]);
        if (!active) return;
        setDetail(d);
        setPlots(p.plots || []);
        setError(null);
      } catch (e: any) {
        if (active) setError(e?.message || "Failed to load experiment details.");
      }
    })();
    return () => {
      active = false;
    };
  }, [selectedId, demoMode]);

  const summary = detail?.summary || {};
  const policyRows: Array<Record<string, any>> = Array.isArray(summary.policy_summaries)
    ? summary.policy_summaries
    : Array.isArray(summary.policies)
      ? summary.policies
      : [];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold">Historical Experiments & Benchmarks Explorer</h1>
          <p className="text-xs text-slate-400 light:text-slate-600">
            Allowlisted historical Phase 1–5 runs, methodology comparisons, statistical notes, and pre-rendered training/ablation plots.
          </p>
        </div>
        <StatusBadge tone="indigo">HISTORICAL RECORDED ARTIFACTS (NOT LIVE RUNS)</StatusBadge>
      </div>

      {error && <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">{error}</div>}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-4">
        <Card title="Experiment Catalog" className="lg:col-span-1">
          <div className="space-y-1.5">
            {experiments.map((exp) => {
              const active = exp.experiment_id === selectedId;
              return (
                <button
                  key={exp.experiment_id}
                  type="button"
                  onClick={() => setSelectedId(exp.experiment_id)}
                  className={`w-full rounded-lg border px-2.5 py-2 text-left text-xs transition-colors ${
                    active
                      ? "border-indigo-500 bg-indigo-600/15"
                      : "border-slate-800 bg-slate-950/40 hover:bg-slate-800/60 light:border-slate-200 light:bg-slate-50"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold">{exp.phase}</span>
                    <span className="font-mono text-[10px] text-slate-400">{exp.dataset_version}</span>
                  </div>
                  <div className="mt-0.5 line-clamp-2 text-[11px]">{exp.title}</div>
                </button>
              );
            })}
          </div>
        </Card>

        <div className="space-y-4 lg:col-span-3">
          {detail && (
            <Card
              title={detail.title}
              subtitle={`ID: ${detail.experiment_id} · Dataset: ${detail.dataset_version}`}
              action={<Archive className="h-4 w-4 text-slate-400" />}
            >
              <p className="mb-3 text-xs text-slate-400 light:text-slate-600">{detail.notes}</p>
              {summary.evaluable_items != null && (
                <div className="mb-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <MetricTile label="Total Queries" value={String(summary.n_items ?? "—")} />
                  <MetricTile label="Evaluable Subset" value={String(summary.evaluable_items)} />
                  <MetricTile label="Exact Cache Speedup" value={summary.cache_validation ? "364.7 → 3.7 ms" : "See summary"} tone="green" />
                  <MetricTile label="Semantic False Reuse" value={summary.cache_validation ? fmtPct(summary.cache_validation.heldout_false_reuse_rate) : "—"} />
                </div>
              )}

              {policyRows.length > 0 && (
                <div className="space-y-4">
                  <div className="h-56 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={policyRows}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                        <XAxis dataKey="policy" tick={{ fontSize: 10 }} />
                        <YAxis tick={{ fontSize: 10 }} />
                        <Tooltip contentStyle={{ background: "#111827", borderColor: "#334155", fontSize: 11 }} />
                        <Bar
                          dataKey={policyRows[0]?.final_e2e_accuracy != null ? "final_e2e_accuracy" : "accuracy"}
                          name="Accuracy"
                          fill="#10b981"
                          radius={[4, 4, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-slate-800 text-[11px] text-slate-400">
                        <tr>
                          <th className="py-2 pr-3">Policy</th>
                          <th className="py-2 pr-3">Accuracy</th>
                          <th className="py-2 pr-3">Mean Latency</th>
                          <th className="py-2 pr-3">Mean Private RAM</th>
                          <th className="py-2 pr-3">Switches</th>
                          <th className="py-2">Recoveries</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/60 font-mono">
                        {policyRows.map((row) => (
                          <tr key={row.policy}>
                            <td className="py-2 pr-3 font-semibold">{row.policy}</td>
                            <td className="py-2 pr-3">{fmtPct(row.final_e2e_accuracy ?? row.accuracy)}</td>
                            <td className="py-2 pr-3">{fmtMs(row.mean_total_latency_ms)}</td>
                            <td className="py-2 pr-3">{fmtMb(row.mean_private_ram_mb)}</td>
                            <td className="py-2 pr-3">{row.total_switches ?? row.switches ?? "—"}</td>
                            <td className="py-2">{row.recovered_incorrect_count ?? row.recovered_count ?? "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {policyRows.length === 0 && (
                <pre className="max-h-72 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3 text-[11px] font-mono">
                  {JSON.stringify(summary, null, 2)}
                </pre>
              )}
            </Card>
          )}

          {plots.length > 0 && (
            <Card
              title="Experiment Diagnostic Plots"
              subtitle="Served securely from allowlisted experiment output directories"
              action={<BarChart2 className="h-4 w-4 text-indigo-400" />}
            >
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                {plots.map((p) => (
                  <div key={p.name} className="rounded-lg border border-slate-800 bg-slate-950/50 p-2.5 light:border-slate-200 light:bg-slate-50">
                    <div className="mb-2 flex items-center justify-between text-xs font-mono">
                      <span>{p.name}</span>
                      <StatusBadge tone="slate">{String(p.format).toUpperCase()}</StatusBadge>
                    </div>
                    <img
                      src={p.url}
                      alt={p.name}
                      className="w-full rounded border border-slate-700/40 bg-white/95 object-contain"
                      loading="lazy"
                    />
                  </div>
                ))}
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
