import React, { useState } from "react";
import { api } from "../services/apiClient";
import { Card, MetricTile, StatusBadge, fmtMb, fmtMs, fmtPct } from "../components/UiPrimitives";
import type { PolicyDescriptor } from "../types/api";

export function RoutingInspectorPage({
  policies,
  demoMode,
}: {
  policies: PolicyDescriptor[];
  demoMode: boolean;
}) {
  const [query, setQuery] = useState("Extract all entity codes and amounts from passage INV-9042 dated May 2026.");
  const [policy, setPolicy] = useState("switching_aware");
  const [exp, setExp] = useState<Record<string, any> | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [showArch, setShowArch] = useState(false);

  const runExplain = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim() || demoMode) return;
    setLoading(true);
    setErr(null);
    try {
      const res = await api.explain({ query, policy });
      setExp(res);
    } catch (error: any) {
      setErr(error?.message ?? "Explain call failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-lg font-bold">Routing Inspector & Pre-Inference Predictor</h1>
        <p className="text-xs text-slate-400">
          Inspects neural predictions, feasibility filters, and switching penalties without invoking expensive Ollama generation.
        </p>
      </div>

      <Card title="Pre-Inference Dry Run (/api/v1/inference/explain)">
        <form onSubmit={runExplain} className="space-y-3">
          <textarea
            rows={2}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-sm text-slate-100 light:border-slate-300 light:bg-white light:text-slate-900"
          />
          <div className="flex flex-wrap items-center gap-3">
            <select
              value={policy}
              onChange={(e) => setPolicy(e.target.value)}
              className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs light:border-slate-300 light:bg-white"
            >
              {(policies.length ? policies : [{ id: "switching_aware" }, { id: "balanced" }, { id: "memory_first" }]).map((p) => (
                <option key={p.id} value={p.id}>{p.id}</option>
              ))}
            </select>
            <button
              type="submit"
              disabled={loading || demoMode}
              className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              {loading ? "Scoring..." : "Explain Routing Decision"}
            </button>
          </div>
        </form>
      </Card>

      {err && <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">{err}</div>}

      {exp && (
        <Card
          title="Selection Decision (Pre-Inference Estimates Only)"
          subtitle={exp.estimates_only_disclaimer}
          action={<StatusBadge tone={exp.abstained ? "amber" : "indigo"}>{exp.selected_model ?? "ABSTAINED"}</StatusBadge>}
        >
          <div className="mb-3 grid grid-cols-2 gap-3 md:grid-cols-3">
            <MetricTile label="Routing Backend" value={String(exp.routing_backend)} />
            <MetricTile label="Selected Model" value={String(exp.selected_model ?? "None")} tone="indigo" />
            <MetricTile label="Decision Overhead" value={fmtMs(exp.routing_decision_ms)} tone="teal" />
          </div>
          <p className="mb-3 text-xs text-slate-300 light:text-slate-700">{exp.selection_reason}</p>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-1.5 pr-2">Candidate</th>
                  <th className="py-1.5 pr-2">Params / Quant</th>
                  <th className="py-1.5 pr-2">Avail / Loaded</th>
                  <th className="py-1.5 pr-2">Est P(correct)</th>
                  <th className="py-1.5 pr-2">Est Gen Lat</th>
                  <th className="py-1.5 pr-2">Est Switch</th>
                  <th className="py-1.5 pr-2">Est Priv RAM</th>
                  <th className="py-1.5 pr-2">Utility</th>
                  <th className="py-1.5">Feasibility</th>
                </tr>
              </thead>
              <tbody>
                {(exp.candidate_evaluations ?? []).map((ev: any) => (
                  <tr key={ev.model_id} className="border-b border-slate-800/40">
                    <td className="py-1.5 pr-2 font-mono">{ev.model_id}</td>
                    <td className="py-1.5 pr-2">{ev.parameter_count ?? "?"} / {ev.quantization_format ?? "?"}</td>
                    <td className="py-1.5 pr-2">{String(ev.available ?? "?")} / {String(ev.loaded ?? "?")}</td>
                    <td className="py-1.5 pr-2">{ev.p_correct_calibrated != null ? fmtPct(ev.p_correct_calibrated) : "N/A"}</td>
                    <td className="py-1.5 pr-2">{fmtMs(ev.pred_latency_ms)}</td>
                    <td className="py-1.5 pr-2">{ev.model_transition_ms != null ? fmtMs(ev.model_transition_ms) : "0.0 ms"}</td>
                    <td className="py-1.5 pr-2">{fmtMb(ev.pred_memory_mb)}</td>
                    <td className="py-1.5 pr-2 font-mono">{ev.utility_score != null ? Number(ev.utility_score).toFixed(4) : "N/A"}</td>
                    <td className="py-1.5">{ev.feasible ? "OK" : ev.feasibility_reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      <Card
        title="Neural Router Technical Architecture (424-d Feature Vector, 31,683 Parameters)"
        action={
          <button
            type="button"
            onClick={() => setShowArch((s) => !s)}
            className="rounded border border-slate-700 px-2.5 py-1 text-xs hover:bg-slate-800 light:border-slate-300"
          >
            {showArch ? "Collapse Details" : "Expand Architecture"}
          </button>
        }
      >
        {showArch && (
          <div className="space-y-3 text-xs text-slate-300 light:text-slate-700">
            <div className="grid grid-cols-2 gap-2 md:grid-cols-4">
              <div className="rounded border border-slate-800 p-2.5 light:border-slate-300">
                <strong>Semantic (384-d)</strong>
                <p className="mt-1 text-[11px] text-slate-400">Local all-MiniLM-L6-v2 L2-normalized CPU vector + 2-tier LRU/SQLite cache.</p>
              </div>
              <div className="rounded border border-slate-800 p-2.5 light:border-slate-300">
                <strong>Lexical (19-d)</strong>
                <p className="mt-1 text-[11px] text-slate-400">Length, word/sentence counts, digit density, JSON/code/question cues.</p>
              </div>
              <div className="rounded border border-slate-800 p-2.5 light:border-slate-300">
                <strong>Hardware (10-d)</strong>
                <p className="mt-1 text-[11px] text-slate-400">Pre-inference RAM/CPU/core/GPU flags, num_ctx, max_output_tokens.</p>
              </div>
              <div className="rounded border border-slate-800 p-2.5 light:border-slate-300">
                <strong>Candidate (11-d)</strong>
                <p className="mt-1 text-[11px] text-slate-400">Param count, file footprint, training-split priors & residency status.</p>
              </div>
            </div>
            <div className="rounded border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] light:border-slate-300 light:bg-slate-50">
              [424 features] → Linear(424→64) + LayerNorm + GELU + Dropout(0.1) → Linear(64→64) + GELU → 3 Heads: Quality Logit | Log-Latency | Private Memory (MB)
            </div>
          </div>
        )}
      </Card>
    </div>
  );
}
