import React from "react";

export function StatusBadge({
  tone,
  children,
}: {
  tone: "green" | "amber" | "red" | "indigo" | "teal" | "slate";
  children: React.ReactNode;
}) {
  const styles: Record<string, string> = {
    green: "bg-emerald-500/15 text-emerald-400 border-emerald-500/30",
    amber: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    red: "bg-rose-500/15 text-rose-400 border-rose-500/30",
    indigo: "bg-indigo-500/15 text-indigo-300 border-indigo-500/30",
    teal: "bg-teal-500/15 text-teal-300 border-teal-500/30",
    slate: "bg-slate-700/40 text-slate-300 border-slate-600/50",
  };
  return (
    <span className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 text-xs font-medium ${styles[tone]}`}>
      {children}
    </span>
  );
}

export function Card({
  title,
  subtitle,
  action,
  children,
  className = "",
}: {
  title?: string;
  subtitle?: string;
  action?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`rounded-xl border border-slate-800 bg-slate-900/90 p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900/90 light:border-slate-200 light:bg-white ${className}`}
    >
      {(title || action) && (
        <header className="mb-3 flex flex-wrap items-start justify-between gap-2">
          <div>
            {title && <h2 className="text-sm font-semibold tracking-tight text-slate-100 light:text-slate-900">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-slate-400 light:text-slate-600">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

export function MetricTile({
  label,
  value,
  hint,
  tone = "slate",
}: {
  label: string;
  value: string;
  hint?: string;
  tone?: "slate" | "green" | "amber" | "red" | "indigo" | "teal";
}) {
  const accent: Record<string, string> = {
    slate: "border-l-slate-600",
    green: "border-l-emerald-500",
    amber: "border-l-amber-500",
    red: "border-l-rose-500",
    indigo: "border-l-indigo-500",
    teal: "border-l-teal-500",
  };
  return (
    <div
      className={`rounded-lg border border-slate-800 border-l-4 ${accent[tone]} bg-slate-900/80 px-3.5 py-2.5 light:border-slate-200 light:bg-white`}
    >
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400 light:text-slate-500">{label}</div>
      <div className="mt-1 text-lg font-semibold tabular-nums text-slate-100 light:text-slate-900">{value}</div>
      {hint && <div className="mt-0.5 text-[11px] text-slate-400 light:text-slate-600">{hint}</div>}
    </div>
  );
}

export function EmptyState({ title, description }: { title: string; description: string }) {
  return (
    <div className="rounded-lg border border-dashed border-slate-700 bg-slate-900/40 p-6 text-center light:border-slate-300 light:bg-slate-50">
      <p className="text-sm font-medium text-slate-200 light:text-slate-800">{title}</p>
      <p className="mt-1 text-xs text-slate-400 light:text-slate-600">{description}</p>
    </div>
  );
}

export function ConfirmDialog({
  open,
  title,
  message,
  confirmLabel = "Confirm",
  onCancel,
  onConfirm,
}: {
  open: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  if (!open) return null;
  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="dialog-title"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
    >
      <div className="w-full max-w-md rounded-xl border border-slate-700 bg-slate-900 p-5 shadow-xl light:border-slate-300 light:bg-white">
        <h3 id="dialog-title" className="text-base font-semibold text-slate-100 light:text-slate-900">
          {title}
        </h3>
        <p className="mt-2 text-sm text-slate-300 light:text-slate-600">{message}</p>
        <div className="mt-4 flex justify-end gap-2">
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-800 light:border-slate-300 light:text-slate-700"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={onConfirm}
            className="rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-500"
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}

export function fmtMs(val: number | null | undefined): string {
  return val == null || Number.isNaN(val) ? "N/A" : `${val.toFixed(1)} ms`;
}

export function fmtPct(val: number | null | undefined): string {
  return val == null || Number.isNaN(val) ? "N/A" : `${(val * 100).toFixed(1)}%`;
}

export function fmtMb(val: number | null | undefined): string {
  return val == null || Number.isNaN(val) ? "N/A" : `${val.toFixed(1)} MB`;
}
