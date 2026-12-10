import React, { useState } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  FlaskConical,
  GitBranch,
  Layers,
  LayoutDashboard,
  Menu,
  Moon,
  Play,
  Settings,
  ShieldCheck,
  Sun,
  X,
} from "lucide-react";
import type { HealthResponse, NavPageId } from "../types/api";
import { StatusBadge } from "../components/UiPrimitives";

export const NAV_ITEMS: Array<{ id: NavPageId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "playground", label: "Inference Playground", icon: Play },
  { id: "models", label: "Model Registry", icon: Layers },
  { id: "hardware", label: "Hardware Monitor", icon: Cpu },
  { id: "routing", label: "Routing Inspector", icon: GitBranch },
  { id: "verification", label: "Verification & Recovery", icon: ShieldCheck },
  { id: "cache", label: "Cache Management", icon: Database },
  { id: "analytics", label: "Analytics", icon: Activity },
  { id: "experiments", label: "Experiments & Benchmarks", icon: FlaskConical },
  { id: "settings", label: "Settings", icon: Settings },
  { id: "architecture", label: "About & Architecture", icon: BarChart3 },
];

export function DashboardLayout({
  activePage,
  onNavigate,
  health,
  backendError,
  demoMode,
  staticDemoOnly = false,
  onToggleDemo,
  theme,
  onToggleTheme,
  children,
}: {
  activePage: NavPageId;
  onNavigate: (id: NavPageId) => void;
  health: HealthResponse | null;
  backendError: string | null;
  demoMode: boolean;
  staticDemoOnly?: boolean;
  onToggleDemo: () => void;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  children: React.ReactNode;
}) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  const navContent = (
    <nav aria-label="Main navigation" className="flex flex-1 flex-col gap-1 p-2">
      {NAV_ITEMS.map((item) => {
        const Icon = item.icon;
        const active = item.id === activePage;
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => {
              onNavigate(item.id);
              setMobileOpen(false);
            }}
            aria-current={active ? "page" : undefined}
            className={`flex items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs font-medium transition-colors ${
              active
                ? "bg-indigo-600/20 text-indigo-300 border border-indigo-500/40 light:bg-indigo-50 light:text-indigo-700"
                : "text-slate-300 hover:bg-slate-800/80 light:text-slate-700 light:hover:bg-slate-100"
            }`}
          >
            <Icon className="h-4 w-4 shrink-0" />
            {!collapsed && <span className="truncate">{item.label}</span>}
          </button>
        );
      })}
    </nav>
  );

  return (
    <div className={theme === "light" ? "light min-h-screen bg-slate-50 text-slate-900" : "dark min-h-screen bg-slate-950 text-slate-100"}>
      <div className="flex min-h-screen">
        {/* Desktop collapsible sidebar */}
        <aside
          className={`hidden md:flex flex-col border-r border-slate-800 bg-slate-900/95 light:border-slate-200 light:bg-white transition-all ${
            collapsed ? "w-16" : "w-60"
          }`}
        >
          <div className="flex h-14 items-center justify-between border-b border-slate-800 px-3 light:border-slate-200">
            {!collapsed && (
              <div>
                <div className="text-sm font-bold tracking-tight text-slate-100 light:text-slate-900">RouteMind</div>
                <div className="text-[10px] text-teal-400 light:text-teal-700">Intelligence in every inference.</div>
              </div>
            )}
            <button
              type="button"
              aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
              onClick={() => setCollapsed((c) => !c)}
              className="rounded-md p-1.5 text-slate-400 hover:bg-slate-800 light:hover:bg-slate-100"
            >
              <Menu className="h-4 w-4" />
            </button>
          </div>
          {navContent}
        </aside>

        {/* Mobile drawer */}
        {mobileOpen && (
          <div className="fixed inset-0 z-40 flex md:hidden">
            <div className="fixed inset-0 bg-black/60" onClick={() => setMobileOpen(false)} />
            <aside className="relative z-50 flex w-64 flex-col border-r border-slate-800 bg-slate-900 light:bg-white">
              <div className="flex h-14 items-center justify-between border-b border-slate-800 px-3">
                <span className="text-sm font-bold">RouteMind</span>
                <button type="button" aria-label="Close navigation" onClick={() => setMobileOpen(false)}>
                  <X className="h-4 w-4" />
                </button>
              </div>
              {navContent}
            </aside>
          </div>
        )}

        <div className="flex min-w-0 flex-1 flex-col">
          {/* Top bar */}
          <header className="flex h-14 flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900/80 px-4 light:border-slate-200 light:bg-white">
            <div className="flex items-center gap-2">
              <button
                type="button"
                aria-label="Open menu"
                onClick={() => setMobileOpen(true)}
                className="rounded-md p-1.5 text-slate-300 hover:bg-slate-800 md:hidden"
              >
                <Menu className="h-4 w-4" />
              </button>
              <span className="text-xs font-medium text-slate-400 md:hidden">RouteMind</span>
              <div className="flex flex-wrap items-center gap-2">
                {demoMode ? (
                  <StatusBadge tone="amber">RECORDED DEMO (READ-ONLY)</StatusBadge>
                ) : backendError ? (
                  <StatusBadge tone="red">Backend Offline</StatusBadge>
                ) : health?.ollama_reachable ? (
                  <StatusBadge tone="green">Ollama Online ({health.ollama_version ?? "local"})</StatusBadge>
                ) : (
                  <StatusBadge tone="red">Ollama Offline</StatusBadge>
                )}
                {!demoMode && health?.router_loaded && (
                  <StatusBadge tone="indigo">Router v1 Active (31,683 params)</StatusBadge>
                )}
              </div>
            </div>

            <div className="flex items-center gap-2">
              <a
                href="https://github.com/sumanthreddyboyalla01/RouteMind"
                target="_blank"
                rel="noreferrer"
                className="hidden sm:inline-flex rounded-lg border border-slate-700 px-2.5 py-1 text-xs font-medium text-slate-300 hover:bg-slate-800 light:border-slate-300 light:text-slate-700 light:hover:bg-slate-100"
              >
                GitHub Source
              </a>
              {!staticDemoOnly ? (
                <button
                  type="button"
                  onClick={onToggleDemo}
                  className={`rounded-lg border px-2.5 py-1 text-xs font-medium ${
                    demoMode
                      ? "border-amber-500/50 bg-amber-500/15 text-amber-300"
                      : "border-slate-700 text-slate-300 hover:bg-slate-800 light:border-slate-300 light:text-slate-700"
                  }`}
                >
                  {demoMode ? "Exit Recorded Demo" : "Recorded Demo"}
                </button>
              ) : (
                <span className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-300">
                  Static Portfolio Build
                </span>
              )}
              <button
                type="button"
                aria-label="Toggle theme"
                onClick={onToggleTheme}
                className="rounded-lg border border-slate-700 p-1.5 text-slate-300 hover:bg-slate-800 light:border-slate-300 light:text-slate-700"
              >
                {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
              </button>
            </div>
          </header>

          {demoMode && (
            <div
              role="status"
              className="border-b border-amber-500/30 bg-amber-500/10 px-4 py-2 text-xs text-amber-200 light:text-amber-900"
            >
              <strong>RECORDED DEMO — Live inference requires local installation.</strong> Displaying frozen Phase 3–7 benchmark & trace artifacts only; zero requests sent to localhost and administrative controls are disabled.
            </div>
          )}

          {!demoMode && backendError && (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-2 border-b border-rose-500/30 bg-rose-500/10 px-4 py-2 text-xs text-rose-200 light:text-rose-900"
            >
              <span>
                <strong>Local Backend Unavailable ({backendError}):</strong> Run{" "}
                <code className="rounded bg-black/30 px-1">.\scripts\start.ps1</code> or{" "}
                <code className="rounded bg-black/30 px-1">.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000</code>.
                Never simulating fake inference.
              </span>
              <button
                type="button"
                onClick={onToggleDemo}
                className="rounded border border-amber-400/50 bg-amber-500/20 px-2 py-0.5 font-medium text-amber-200 hover:bg-amber-500/30"
              >
                Open Recorded Demo
              </button>
            </div>
          )}

          <main className="mx-auto w-full max-w-7xl flex-1 p-4 md:p-6">{children}</main>
        </div>
      </div>
    </div>
  );
}
