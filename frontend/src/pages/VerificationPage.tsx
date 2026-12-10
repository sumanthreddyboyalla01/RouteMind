import React, { useEffect, useState } from "react";
import { api } from "../services/apiClient";
import { Card, EmptyState, StatusBadge, fmtMs } from "../components/UiPrimitives";
import type { VerificationResult } from "../types/api";

const VERIF_DEMOS = [
  { label: "Correct Arithmetic", q: "What is 24 multiplied by 16?", r: "384", src: "" },
  { label: "Incorrect Arithmetic (480)", q: "What is 24 multiplied by 16?", r: "480", src: "" },
  { label: "Valid JSON (Unverified Fact)", q: 'Return JSON with keys "name", "role".', r: '{"name": "Ada", "role": "engineer"}', src: "" },
  { label: "Invalid JSON", q: 'Return JSON with keys "name", "role".', r: '{"name": "Ada",', src: "" },
  { label: "Extraction in Wrapped Prose", q: "Extract the invoice number from INV-9042.", r: "The invoice number provided is INV-9042.", src: "" },
  { label: "Conflicting Identifiers", q: "Extract the invoice number from INV-9042.", r: "The invoice is INV-9042 or INV-9999.", src: "" },
  { label: "Open-Ended Unverified Claim", q: "Why did CPU cache miss take 220ms?", r: "MiniLM weights loaded on CPU for the first query.", src: "" },
];

export function VerificationPage({ demoMode }: { demoMode: boolean }) {
  const [query, setQuery] = useState(VERIF_DEMOS[4].q);
  const [respText, setRespText] = useState(VERIF_DEMOS[4].r);
  const [srcText, setSrcText] = useState("");
  const [res, setRes] = useState<VerificationResult | null>(null);
  const [history, setHistory] = useState<Array<Record<string, any>>>([]);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (demoMode) return;
    api.analyticsRecovery().then((d) => setHistory(d.events)).catch(() => {});
  }, [demoMode]);

  const runCheck = async (e: React.FormEvent) => {
    e.preventDefault();
    if (demoMode) return;
    setErr(null);
    try {
      const r = await api.verifyCheck({
        query,
        response_text: respText,
        source_text: srcText.trim() || undefined,
      });
      setRes(r);
    } catch (error: any) {
      setErr(error?.message ?? "Verification check failed");
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-lg font-bold">Verification & Recovery Laboratory</h1>
        <p className="text-xs text-slate-400">
          Executes the standalone deterministic VerificationEngine directly. Passing syntax checks never guarantees factual truth.
        </p>
      </div>

      <Card title="7 Verification Demonstrations">
        <div className="flex flex-wrap gap-2">
          {VERIF_DEMOS.map((d) => (
            <button
              key={d.label}
              type="button"
              onClick={() => {
                setQuery(d.q);
                setRespText(d.r);
                setSrcText(d.src);
              }}
              className="rounded-lg border border-slate-700 bg-slate-800/70 px-2.5 py-1 text-xs hover:border-indigo-500 light:border-slate-300 light:bg-slate-100"
            >
              {d.label}
            </button>
          ))}
        </div>
      </Card>

      <Card title="Test Input & Candidate Response">
        <form onSubmit={runCheck} className="space-y-3">
          <div>
            <label htmlFor="vf-q" className="block text-xs text-slate-400">Original Query</label>
            <input
              id="vf-q"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm light:border-slate-300 light:bg-white"
            />
          </div>
          <div>
            <label htmlFor="vf-r" className="block text-xs text-slate-400">Candidate Model Response</label>
            <textarea
              id="vf-r"
              rows={2}
              value={respText}
              onChange={(e) => setRespText(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-sm light:border-slate-300 light:bg-white"
            />
          </div>
          <div>
            <label htmlFor="vf-s" className="block text-xs text-slate-400">Optional Source Text</label>
            <input
              id="vf-s"
              value={srcText}
              onChange={(e) => setSrcText(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs light:border-slate-300 light:bg-white"
              placeholder="Optional explicit source passage..."
            />
          </div>
          <button
            type="submit"
            disabled={demoMode}
            className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            Run VerificationEngine
          </button>
        </form>
      </Card>

      {err && <div className="rounded border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-300">{err}</div>}

      {res && (
        <Card
          title="Verification Result"
          action={
            <StatusBadge tone={res.status === "VERIFIED" ? "green" : res.status === "INVALID" ? "red" : "amber"}>
              {res.status}
            </StatusBadge>
          }
        >
          <div className="grid grid-cols-2 gap-2 text-xs md:grid-cols-4">
            <div>Method: <strong className="font-mono">{res.method}</strong></div>
            <div>Scope: <strong className="font-mono">{res.scope}</strong></div>
            <div>Format Valid: <strong>{String(res.format_valid)}</strong></div>
            <div>Semantic Verified: <strong>{String(res.semantic_verified)}</strong></div>
            <div>Latency: <strong>{fmtMs(res.verification_latency_ms)}</strong></div>
            <div>Recovery Recommended: <strong>{String(res.recovery_recommended)}</strong></div>
            <div>Failures: <strong>{res.failure_categories.join(", ") || "none"}</strong></div>
            <div>Det. Solver Value: <strong>{res.deterministic_answer != null ? String(res.deterministic_answer) : "None"}</strong></div>
          </div>
          <p className="mt-2 text-xs text-slate-300 light:text-slate-700">
            <strong>Evidence:</strong> {res.evidence}
          </p>
        </Card>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Verification Status Glossary">
          <ul className="space-y-1.5 text-xs text-slate-300 light:text-slate-700">
            <li><strong className="text-emerald-400">VERIFIED:</strong> Supported deterministic check passed (e.g., exact AST arithmetic, constraint check, grounded source ID).</li>
            <li><strong className="text-rose-400">INVALID:</strong> Explicit constraint, format, syntax, numeric, or contradictory entity failure detected.</li>
            <li><strong className="text-amber-300">UNCERTAIN:</strong> Format/syntax valid (JSON/code/label/prose), but semantic truth unverified without oracle.</li>
            <li><strong className="text-slate-300">UNSUPPORTED:</strong> No deterministic verifier applies cleanly to the task.</li>
            <li><strong className="text-rose-300">ERROR:</strong> Internal verifier execution exception.</li>
          </ul>
        </Card>

        <Card title="Recent Live Recovery Histories">
          {history.length === 0 ? (
            <EmptyState title="No Recovery Traces Yet" description="Run verified/adaptive requests in Playground to inspect real recovery history." />
          ) : (
            <div className="max-h-56 space-y-2 overflow-y-auto text-xs">
              {history.map((h) => (
                <div key={h.request_id} className="rounded border border-slate-800 p-2 light:border-slate-300">
                  <div className="flex justify-between font-mono text-[11px]">
                    <span>{h.request_id} ({h.policy_name})</span>
                    <span>{h.final_source} | attempts={h.attempt_count}</span>
                  </div>
                  <div className="mt-0.5 text-slate-400">{h.recovery_reason ?? "Initial accepted"}</div>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
