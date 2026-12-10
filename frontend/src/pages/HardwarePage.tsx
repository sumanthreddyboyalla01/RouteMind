import React from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, EmptyState, MetricTile, StatusBadge, fmtMb } from "../components/UiPrimitives";
import type { HardwareResponse } from "../types/api";

export function HardwarePage({ hardware, demoMode }: { hardware: HardwareResponse | null; demoMode: boolean }) {
  if (demoMode) {
    return (
      <div className="space-y-4">
        <h1 className="text-lg font-bold">Hardware Monitor (Unavailable in Recorded Demo)</h1>
        <EmptyState
          title="Recorded Demo Mode Active"
          description="Live psutil RAM, CPU, and Ollama process-tree telemetry require running the local FastAPI backend; recorded demos do not fake live host readings."
        />
      </div>
    );
  }

  const cur = hardware?.current;
  const hist = hardware?.history ?? [];

  if (!cur) {
    return <EmptyState title="Hardware Telemetry Loading" description="Waiting for first /api/v1/hardware snapshot." />;
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold">Live Hardware & ResourceGuard Monitor</h1>
          <p className="text-xs text-slate-400">
            Distinguishes system host memory, Ollama process-tree RSS, private bytes, and sampled peaks. Snapshot age: {cur.snapshot_age_seconds.toFixed(2)}s
          </p>
        </div>
        <StatusBadge tone={cur.resource_guard_allowed ? "green" : "red"}>
          Guard: {cur.resource_guard_status.toUpperCase()}
        </StatusBadge>
      </div>

      {!cur.resource_guard_allowed && (
        <div role="alert" className="rounded-lg border border-rose-500/40 bg-rose-500/15 p-3 text-xs text-rose-200">
          <strong>ResourceGuard Active Alert:</strong> {cur.resource_guard_reason}
        </div>
      )}

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <MetricTile label="CPU Utilization" value={cur.cpu_percent != null ? `${cur.cpu_percent.toFixed(1)}%` : "N/A"} hint={`${cur.cpu_physical_cores}P / ${cur.cpu_logical_cores}L cores`} />
        <MetricTile label="Host RAM Utilization" value={`${cur.ram_percent.toFixed(1)}%`} hint={`${fmtMb(cur.ram_used_mb)} / ${fmtMb(cur.ram_total_mb)}`} tone={cur.ram_percent >= 88 ? "amber" : "teal"} />
        <MetricTile label="Available RAM" value={fmtMb(cur.ram_available_mb)} hint={`Min Unloaded Margin: ${cur.thresholds.min_available_ram_mb} MB`} tone={cur.ram_available_mb < cur.thresholds.min_available_ram_mb ? "red" : "green"} />
        <MetricTile label="GPU VRAM" value={cur.gpu_memory_status} hint={cur.gpu_acceleration_info} />
        <MetricTile label="Ollama Process Private" value={fmtMb(cur.process_tree_private_mb)} hint={`Tree RSS: ${fmtMb(cur.process_tree_rss_mb)}`} tone="indigo" />
        <MetricTile label="Server / Runner RSS" value={`${fmtMb(cur.ollama_server_rss_mb)} / ${fmtMb(cur.ollama_runner_rss_mb)}`} hint="Non-overlapping process split" />
        <MetricTile label="Resident Models" value={cur.resident_models.length ? cur.resident_models.join(", ") : "None"} />
        <MetricTile label="Concurrency Queue" value={`${cur.active_requests} active / ${cur.queue_depth} queued`} hint="Enforced server-side" />
      </div>

      <Card title="Sampled Memory & CPU Timeline (Bounded Last 60 Snapshots)">
        {hist.length === 0 ? (
          <EmptyState title="Collecting samples..." description="Time-series points appear on subsequent polls." />
        ) : (
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={hist}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="timestamp_utc" hide />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: 12 }} />
                <Line type="monotone" dataKey="ram_percent" name="System RAM %" stroke="#14b8a6" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="cpu_percent" name="CPU %" stroke="#6366f1" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </Card>
    </div>
  );
}
