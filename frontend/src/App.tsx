import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import { api } from "./services/apiClient";
import type {
  AppSettings,
  HardwareResponse,
  HealthResponse,
  NavPageId,
  PolicyDescriptor,
} from "./types/api";
import { DashboardLayout } from "./layouts/DashboardLayout";

const OverviewPage = lazy(() => import("./pages/OverviewPage").then((m) => ({ default: m.OverviewPage })));
const PlaygroundPage = lazy(() => import("./pages/PlaygroundPage").then((m) => ({ default: m.PlaygroundPage })));
const ModelsPage = lazy(() => import("./pages/ModelsPage").then((m) => ({ default: m.ModelsPage })));
const HardwarePage = lazy(() => import("./pages/HardwarePage").then((m) => ({ default: m.HardwarePage })));
const RoutingInspectorPage = lazy(() => import("./pages/RoutingInspectorPage").then((m) => ({ default: m.RoutingInspectorPage })));
const VerificationPage = lazy(() => import("./pages/VerificationPage").then((m) => ({ default: m.VerificationPage })));
const CachePage = lazy(() => import("./pages/CachePage").then((m) => ({ default: m.CachePage })));
const AnalyticsPage = lazy(() => import("./pages/AnalyticsPage").then((m) => ({ default: m.AnalyticsPage })));
const ExperimentsPage = lazy(() => import("./pages/ExperimentsPage").then((m) => ({ default: m.ExperimentsPage })));
const SettingsPage = lazy(() => import("./pages/SettingsPage").then((m) => ({ default: m.SettingsPage })));
const ArchitecturePage = lazy(() => import("./pages/ArchitecturePage").then((m) => ({ default: m.ArchitecturePage })));

const IS_STATIC_DEMO = import.meta.env.VITE_DEMO_ONLY === "true";

const INITIAL_DEMO_SETTINGS: AppSettings = {
  default_policy: "switching_aware_v2",
  default_recovery_profile: "balanced",
  default_timeout_seconds: 60,
  default_max_output_tokens: 128,
  default_num_ctx: 1024,
  default_max_attempts: 2,
  default_verification_mode: "verified",
  exact_cache_enabled: true,
  semantic_cache_enabled: false,
  persist_response_cache_opt_in: false,
  telemetry_content_opt_in: false,
  hardware_poll_interval_ms: 4000,
  theme: "dark",
};

export function App() {
  const [activePage, setActivePage] = useState<NavPageId>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [hardware, setHardware] = useState<HardwareResponse | null>(null);
  const [policies, setPolicies] = useState<PolicyDescriptor[]>([]);
  const [settings, setSettings] = useState<AppSettings>(INITIAL_DEMO_SETTINGS);
  const [backendError, setBackendError] = useState<string | null>(
    IS_STATIC_DEMO ? "Static portfolio demo build — zero requests sent to visitor localhost." : null
  );
  const [demoMode, setDemoMode] = useState<boolean>(IS_STATIC_DEMO);
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    try {
      const saved = localStorage.getItem("routemind.theme");
      return saved === "light" ? "light" : "dark";
    } catch {
      return "dark";
    }
  });

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "light") {
      root.classList.add("light");
    } else {
      root.classList.remove("light");
    }
    try {
      localStorage.setItem("routemind.theme", theme);
    } catch {
      /* ignore */
    }
  }, [theme]);

  const pollHealthAndHardware = useCallback(async () => {
    if (IS_STATIC_DEMO) return;
    try {
      const [h, hw] = await Promise.all([api.health(), api.hardware()]);
      setHealth(h);
      setHardware(hw);
      setBackendError(null);
    } catch (err: any) {
      setHealth(null);
      setBackendError(err?.message || "Local backend unreachable at 127.0.0.1:8000");
    }
  }, []);

  useEffect(() => {
    if (IS_STATIC_DEMO) return;
    let active = true;
    (async () => {
      try {
        const [h, hw, pols, st] = await Promise.all([
          api.health(),
          api.hardware(),
          api.policies(),
          api.getSettings(),
        ]);
        if (!active) return;
        setHealth(h);
        setHardware(hw);
        setPolicies(pols.policies || []);
        if (st.settings) setSettings(st.settings);
        setBackendError(null);
      } catch (err: any) {
        if (!active) return;
        setBackendError(err?.message || "Local backend unreachable at 127.0.0.1:8000");
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (demoMode || IS_STATIC_DEMO) return;
    const intervalMs = Math.max(1000, settings.hardware_poll_interval_ms || 4000);
    const id = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        void pollHealthAndHardware();
      }
    }, intervalMs);
    return () => window.clearInterval(id);
  }, [demoMode, settings.hardware_poll_interval_ms, pollHealthAndHardware]);

  return (
    <DashboardLayout
      activePage={activePage}
      onNavigate={setActivePage}
      health={health}
      backendError={backendError}
      demoMode={demoMode}
      staticDemoOnly={IS_STATIC_DEMO}
      onToggleDemo={() => {
        if (!IS_STATIC_DEMO) setDemoMode((d) => !d);
      }}
      theme={theme}
      onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
    >
      <Suspense
        fallback={
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-6 text-xs text-slate-400">
            Loading RouteMind view...
          </div>
        }
      >
        {activePage === "overview" && (
          <OverviewPage
            health={health}
            hardware={hardware}
            demoMode={demoMode}
            pollIntervalMs={settings.hardware_poll_interval_ms}
          />
        )}
        {activePage === "playground" && (
          <PlaygroundPage
            policies={policies}
            settings={settings}
            demoMode={demoMode}
            ollamaOnline={Boolean(health?.ollama_reachable)}
          />
        )}
        {activePage === "models" && <ModelsPage demoMode={demoMode} />}
        {activePage === "hardware" && <HardwarePage hardware={hardware} demoMode={demoMode} />}
        {activePage === "routing" && <RoutingInspectorPage policies={policies} demoMode={demoMode} />}
        {activePage === "verification" && <VerificationPage demoMode={demoMode} />}
        {activePage === "cache" && <CachePage demoMode={demoMode} />}
        {activePage === "analytics" && <AnalyticsPage demoMode={demoMode} />}
        {activePage === "experiments" && <ExperimentsPage demoMode={demoMode} />}
        {activePage === "settings" && (
          <SettingsPage
            settings={settings}
            policies={policies}
            demoMode={demoMode}
            onSettingsUpdated={setSettings}
          />
        )}
        {activePage === "architecture" && <ArchitecturePage health={health} />}
      </Suspense>
    </DashboardLayout>
  );
}

export default App;
