# RouteMind Frontend Architecture

## 1. Technology Stack & Constraints

- **Framework**: React 19 + TypeScript (`5.8.3`) built with Vite (`6.4.6`).
- **Styling**: Tailwind CSS v4 (`@tailwindcss/vite`) with custom slate/indigo/teal control-plane theme and persistent Dark/Light theme toggle ([index.css](file:///d:/Project2/frontend/src/styles/index.css)).
- **Icons & Visualization**: `lucide-react` and `recharts`. Zero runtime CDN scripts, zero external fonts, and zero remote telemetry beacons.
- **Deployment Binding**: Single-origin production static bundle (`frontend/dist/`) served cleanly by FastAPI on `http://127.0.0.1:8000`. Vite dev server (`127.0.0.1:5173`) proxies `/api` -> `http://127.0.0.1:8000`.

---

## 2. Application Structure

```text
frontend/src/
├── App.tsx                       # Root state, visibility-aware health/hardware polling, theme & Demo toggle
├── main.tsx
├── types/api.ts                  # Typed interfaces mirroring FastAPI Pydantic contracts
├── services/apiClient.ts         # Typed fetch wrapper + ReadableStream SSE frame parser with AbortController
├── data/recordedDemoFallback.ts  # Frozen Phase 3-5 snapshot shown strictly when Recorded Demo is active
├── components/UiPrimitives.tsx   # StatusBadge, Card, MetricTile, EmptyState, ConfirmDialog, formatters
├── layouts/DashboardLayout.tsx   # Collapsible sidebar + mobile drawer + honest Live/Offline/Demo header banners
└── pages/
    ├── OverviewPage.tsx
    ├── PlaygroundPage.tsx        # SSE streaming + Verified/Interactive toggle + sequential policy compare
    ├── ModelsPage.tsx
    ├── HardwarePage.tsx
    ├── RoutingInspectorPage.tsx
    ├── VerificationPage.tsx
    ├── CachePage.tsx             # 2-call Exact-Repeat speedup demo + selective cache clearing dialogs
    ├── AnalyticsPage.tsx
    ├── ExperimentsPage.tsx       # Allowlisted Phase 1-5 summaries + real diagnostic PNG/SVG plot viewer
    ├── SettingsPage.tsx
    └── ArchitecturePage.tsx
```

---

## 3. UI & Operational Guarantees

1. **Visibility-Aware Polling**: Health and hardware snapshot polling respects `hardware_poll_interval_ms` (default 4000 ms) and pauses automatically when `document.visibilityState === "hidden"`.
2. **Honest Live vs Recorded Demo Distinction**: When the FastAPI backend is unreachable, the UI shows `Backend Offline` cleanly without faking responses; switching to `Recorded Demo` renders a prominent amber `RECORDED DEMO (READ-ONLY)` banner built strictly from frozen Phase 3–5 experiment artifacts.
3. **True End-to-End Cancellation**: Clicking `Cancel Request` in `PlaygroundPage` triggers both browser `AbortController.abort()` and `POST /api/v1/inference/cancel/{request_id}`.
4. **Destructive Action Confirmation**: Clearing any cache tier (`CachePage`) or resetting settings (`SettingsPage`) requires confirmation inside an accessible `ConfirmDialog`.
5. **Safe Output Rendering**: Model responses, extracted fields, and verification evidence are rendered via React text escaping (zero `dangerouslySetInnerHTML`).
