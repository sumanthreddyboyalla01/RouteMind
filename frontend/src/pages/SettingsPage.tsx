import { useEffect, useState } from "react";
import { RotateCcw, Save, ShieldCheck } from "lucide-react";
import { api } from "../services/apiClient";
import type { AppSettings, PolicyDescriptor } from "../types/api";
import { Card, ConfirmDialog, StatusBadge } from "../components/UiPrimitives";

export interface SettingsPageProps {
  settings: AppSettings;
  policies: PolicyDescriptor[];
  demoMode: boolean;
  onSettingsUpdated: (next: AppSettings) => void;
}

export function SettingsPage({ settings, policies, demoMode, onSettingsUpdated }: SettingsPageProps) {
  const [draft, setDraft] = useState<AppSettings>(settings);
  const [safetyLimits, setSafetyLimits] = useState<Record<string, number>>({});
  const [privacyNotice, setPrivacyNotice] = useState("");
  const [saving, setSaving] = useState(false);
  const [savedBanner, setSavedBanner] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirmReset, setConfirmReset] = useState(false);

  useEffect(() => {
    setDraft(settings);
  }, [settings]);

  useEffect(() => {
    if (demoMode) return;
    api
      .getSettings()
      .then((res) => {
        setDraft(res.settings);
        setSafetyLimits(res.non_overridable_safety_policy || {});
        setPrivacyNotice(res.privacy_notice || "");
      })
      .catch(() => {});
  }, [demoMode]);

  async function saveChanges() {
    setSaving(true);
    setError(null);
    setSavedBanner(null);
    try {
      const res = await api.patchSettings(draft);
      setDraft(res.settings);
      onSettingsUpdated(res.settings);
      setSavedBanner("Settings saved and applied to live orchestrator defaults.");
    } catch (e: any) {
      setError(e?.message || "Failed to update settings.");
    } finally {
      setSaving(false);
    }
  }

  async function performReset() {
    setConfirmReset(false);
    setError(null);
    try {
      const res = await api.resetSettings();
      setDraft(res.settings);
      onSettingsUpdated(res.settings);
      setSavedBanner("Settings restored to conservative local defaults.");
    } catch (e: any) {
      setError(e?.message || "Failed to reset settings.");
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-lg font-bold">System Settings & Safety Bounds</h1>
          <p className="text-xs text-slate-400 light:text-slate-600">
            Configure local execution defaults, privacy opt-ins, and UI polling cadence. Hardware protection bounds remain non-overridable.
          </p>
        </div>
        {!demoMode && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setConfirmReset(true)}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs font-medium hover:bg-slate-800 light:border-slate-300 light:bg-white"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Reset to Defaults
            </button>
            <button
              type="button"
              onClick={() => void saveChanges()}
              disabled={saving}
              className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <Save className="h-3.5 w-3.5" /> {saving ? "Saving..." : "Save Settings"}
            </button>
          </div>
        )}
      </div>

      {error && <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">{error}</div>}
      {savedBanner && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">{savedBanner}</div>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card title="Inference & Orchestration Defaults">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
            <label className="space-y-1">
              <span className="text-slate-400">Default Routing Policy</span>
              <select
                value={draft.default_policy}
                disabled={demoMode}
                onChange={(e) => setDraft({ ...draft, default_policy: e.target.value })}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 light:border-slate-300 light:bg-white"
              >
                {(policies.length > 0 ? policies : [{ id: draft.default_policy }]).map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.id}
                  </option>
                ))}
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Default Recovery Profile</span>
              <select
                value={draft.default_recovery_profile}
                disabled={demoMode}
                onChange={(e) => setDraft({ ...draft, default_recovery_profile: e.target.value as AppSettings["default_recovery_profile"] })}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 light:border-slate-300 light:bg-white"
              >
                <option value="fast">fast</option>
                <option value="balanced">balanced</option>
                <option value="reliable">reliable</option>
                <option value="memory_constrained">memory_constrained</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Verification Mode</span>
              <select
                value={draft.default_verification_mode}
                disabled={demoMode}
                onChange={(e) => setDraft({ ...draft, default_verification_mode: e.target.value as AppSettings["default_verification_mode"] })}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 light:border-slate-300 light:bg-white"
              >
                <option value="none">none</option>
                <option value="advisory">advisory</option>
                <option value="verified">verified</option>
                <option value="strict">strict</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Hardware Poll Interval (ms, 1000–30000)</span>
              <input
                type="number"
                min={1000}
                max={30000}
                disabled={demoMode}
                value={draft.hardware_poll_interval_ms}
                onChange={(e) => setDraft({ ...draft, hardware_poll_interval_ms: Number(e.target.value) })}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono light:border-slate-300 light:bg-white"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Timeout Seconds (5–180)</span>
              <input
                type="number"
                min={5}
                max={180}
                disabled={demoMode}
                value={draft.default_timeout_seconds}
                onChange={(e) => setDraft({ ...draft, default_timeout_seconds: Number(e.target.value) })}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono light:border-slate-300 light:bg-white"
              />
            </label>
            <label className="space-y-1">
              <span className="text-slate-400">Max Output Tokens (16–512)</span>
              <input
                type="number"
                min={16}
                max={512}
                disabled={demoMode}
                value={draft.default_max_output_tokens}
                onChange={(e) => setDraft({ ...draft, default_max_output_tokens: Number(e.target.value) })}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono light:border-slate-300 light:bg-white"
              />
            </label>
          </div>
        </Card>

        <Card title="Cache & Privacy Controls" subtitle="Conservative defaults prevent unintentional persistence">
          <div className="space-y-2.5 text-xs">
            <label className="flex items-center justify-between rounded-lg border border-slate-800 px-3 py-2 light:border-slate-200">
              <span>Exact Response Cache Enabled (In-Memory)</span>
              <input
                type="checkbox"
                disabled={demoMode}
                checked={draft.exact_cache_enabled}
                onChange={(e) => setDraft({ ...draft, exact_cache_enabled: e.target.checked })}
              />
            </label>
            <label className="flex items-center justify-between rounded-lg border border-slate-800 px-3 py-2 light:border-slate-200">
              <span>Experimental Semantic Cache (Similarity Guarded)</span>
              <input
                type="checkbox"
                disabled={demoMode}
                checked={draft.semantic_cache_enabled}
                onChange={(e) => setDraft({ ...draft, semantic_cache_enabled: e.target.checked })}
              />
            </label>
            <label className="flex items-center justify-between rounded-lg border border-amber-500/30 bg-amber-500/5 px-3 py-2">
              <span>Opt-In Disk Cache Content Persistence</span>
              <input
                type="checkbox"
                disabled={demoMode}
                checked={draft.persist_response_cache_opt_in}
                onChange={(e) => setDraft({ ...draft, persist_response_cache_opt_in: e.target.checked })}
              />
            </label>
            <label className="flex items-center justify-between rounded-lg border border-amber-500/30 bg-amber-500/5 px-3 py-2">
              <span>Opt-In Raw Prompt/Response Telemetry Logging</span>
              <input
                type="checkbox"
                disabled={demoMode}
                checked={draft.telemetry_content_opt_in}
                onChange={(e) => setDraft({ ...draft, telemetry_content_opt_in: e.target.checked })}
              />
            </label>
            {privacyNotice && <p className="text-[11px] text-slate-400">{privacyNotice}</p>}
          </div>
        </Card>
      </div>

      <Card
        title="Non-Overridable Hardware Protection Policy (ResourceGuard)"
        subtitle="Enforced strictly in backend/monitoring/resource_guard.py — cannot be weakened by API or UI"
        action={<StatusBadge tone="green">LOCKED BY POLICY</StatusBadge>}
      >
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-5 text-xs">
          {Object.entries(safetyLimits).map(([k, v]) => (
            <div key={k} className="rounded-lg border border-slate-800 bg-slate-950/60 p-2.5 light:border-slate-200 light:bg-slate-50">
              <div className="flex items-center gap-1 text-[11px] text-slate-400">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
                <span>{k}</span>
              </div>
              <div className="mt-1 font-mono text-sm font-semibold">{String(v)}</div>
            </div>
          ))}
        </div>
      </Card>

      <ConfirmDialog
        open={confirmReset}
        title="Restore Default RouteMind Settings?"
        message="This reverts timeouts, token limits, privacy opt-ins, and polling cadence back to safe conservative defaults."
        confirmLabel="Reset Defaults"
        onCancel={() => setConfirmReset(false)}
        onConfirm={() => void performReset()}
      />
    </div>
  );
}
