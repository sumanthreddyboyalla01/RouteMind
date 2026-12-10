import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright-core";

const BASE_URL = process.env.ROUTEMIND_URL || "http://127.0.0.1:8000";
const SHOTS_DIR = path.resolve(process.cwd(), "..", "docs", "screenshots");
fs.mkdirSync(SHOTS_DIR, { recursive: true });

function findBrowserExecutable() {
  const candidates = [
    "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
    "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
    "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  throw new Error("Neither Chrome nor Edge found on system.");
}

async function main() {
  const exe = findBrowserExecutable();
  const browser = await chromium.launch({
    executablePath: exe,
    headless: true,
    args: ["--no-sandbox", "--disable-gpu", "--proxy-bypass-list=<-loopback>"],
  });

  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];
  const report = { base_url: BASE_URL, browser_exe: exe, workflows: {} };

  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();

    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => pageErrors.push(err.message));
    page.on("requestfailed", (req) => failedRequests.push(`${req.method()} ${req.url()}: ${req.failure()?.errorText}`));

    // 1. Overview (Desktop 1440px)
    const t0 = Date.now();
    await page.goto(BASE_URL, { waitUntil: "networkidle", timeout: 30000 });
    await page.getByText(/Ollama Online/i).waitFor({ timeout: 15000 });
    await page.getByText(/Router v1 Active/i).waitFor({ timeout: 10000 });
    const overviewLoadMs = Date.now() - t0;
    const overviewOverflow = await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth);
    await page.screenshot({ path: path.join(SHOTS_DIR, "01_overview_desktop.png"), fullPage: true });
    report.workflows.overview = { ok: true, load_ms: overviewLoadMs, horizontal_overflow: overviewOverflow };

    // 2. Playground — Arithmetic + INV-9042 + Cancel
    await page.getByRole("button", { name: "Inference Playground" }).click();
    await page.getByRole("button", { name: "Submit Inference" }).waitFor({ timeout: 5000 });

    // Arithmetic (1st preset is already Arithmetic or click explicitly)
    await page.getByRole("button", { name: "Sample: Arithmetic" }).click();
    await page.getByRole("button", { name: "Submit Inference" }).click();
    await page.waitForTimeout(300);
    await page.getByRole("button", { name: "Submit Inference" }).waitFor({ timeout: 60000 });
    const arithText = await page.locator("main").innerText();
    await page.screenshot({ path: path.join(SHOTS_DIR, "02_playground_arithmetic_verified.png"), fullPage: true });
    report.workflows.playground_arithmetic = { ok: arithText.includes("384") && arithText.includes("VERIFIED") };

    // Extraction INV-9042
    await page.getByRole("button", { name: "Sample: Info Extraction" }).click();
    await page.getByRole("button", { name: "Submit Inference" }).click();
    await page.waitForTimeout(500);
    await page.getByRole("button", { name: "Submit Inference" }).waitFor({ timeout: 60000 });
    const extText = await page.locator("main").innerText();
    await page.screenshot({ path: path.join(SHOTS_DIR, "03_playground_extraction_verified.png"), fullPage: true });
    report.workflows.playground_extraction = {
      ok: extText.includes("INV-9042"),
      contains_verified: extText.includes("VERIFIED"),
    };

    // Adaptive recovery workflow check (small_first_fallback policy on arithmetic)
    await page.locator("#pg-policy").selectOption("small_first_fallback");
    await page.getByRole("button", { name: "Sample: Structured JSON" }).click();
    await page.getByRole("button", { name: "Submit Inference" }).click();
    await page.waitForTimeout(300);
    await page.getByRole("button", { name: "Submit Inference" }).waitFor({ timeout: 60000 });
    const adaptText = await page.locator("main").innerText();
    await page.screenshot({ path: path.join(SHOTS_DIR, "03b_playground_adaptive_trace.png"), fullPage: true });
    report.workflows.playground_adaptive_recovery = { ok: adaptText.includes("small_first_fallback") };

    // Cancel check
    await page.getByRole("button", { name: "Sample: General Open-Ended" }).click();
    await page.getByRole("button", { name: "Submit Inference" }).click();
    await page.waitForTimeout(250);
    const cancelBtn = page.getByRole("button", { name: "Cancel Request" });
    let cancelledHandled = false;
    if (await cancelBtn.isEnabled()) {
      await cancelBtn.click();
      await page.waitForTimeout(800);
      cancelledHandled = true;
    }
    report.workflows.playground_cancel = { ok: cancelledHandled };

    // 3. Model Registry
    await page.getByRole("button", { name: "Model Registry" }).click();
    await page.getByText("qwen2.5:0.5b").first().waitFor({ timeout: 10000 });
    await page.getByText("qwen3.5:4b").first().waitFor({ timeout: 10000 });
    await page.screenshot({ path: path.join(SHOTS_DIR, "04_models_registry.png"), fullPage: true });
    report.workflows.model_registry = { ok: true };

    // 4. Hardware Monitor
    await page.getByRole("button", { name: "Hardware Monitor" }).click();
    await page.getByText(/ResourceGuard/i).first().waitFor({ timeout: 10000 });
    await page.screenshot({ path: path.join(SHOTS_DIR, "05_hardware_monitor.png"), fullPage: true });
    report.workflows.hardware_monitor = { ok: true };

    // 5. Routing Inspector
    await page.getByRole("button", { name: "Routing Inspector" }).click();
    await page.getByRole("button", { name: /Explain Routing Decision/i }).click();
    await page.getByText(/Selection Decision/i).waitFor({ timeout: 20000 });
    await page.screenshot({ path: path.join(SHOTS_DIR, "06_routing_inspector.png"), fullPage: true });
    report.workflows.routing_inspector = { ok: true };

    // 6. Verification & Recovery
    await page.getByRole("button", { name: "Verification & Recovery" }).click();
    await page.getByRole("button", { name: "Conflicting Identifiers" }).click();
    await page.getByRole("button", { name: "Run VerificationEngine" }).click();
    await page.getByText(/^INVALID$/).first().waitFor({ timeout: 10000 });
    report.workflows.verification_sandbox = { ok: true };

    // 7. Cache Management (2-Call Speedup Demo)
    await page.getByRole("button", { name: "Cache Management" }).click();
    await page.getByRole("button", { name: "Run 2-Call Demo" }).click();
    await page.getByText(/Call #2 \(Repeat\)/i).waitFor({ timeout: 60000 });
    const cacheBody = await page.locator("main").innerText();
    await page.screenshot({ path: path.join(SHOTS_DIR, "07_cache_2call_speedup.png"), fullPage: true });
    report.workflows.cache_2call_demo = {
      ok: cacheBody.includes("Call #2 (Repeat)"),
      hit_recorded: cacheBody.includes("exact_memory_hit") || cacheBody.includes("exact_sqlite_hit"),
    };

    // 8. Analytics (Sanitized check)
    await page.getByRole("button", { name: "Analytics" }).click();
    await page.getByText(/Sanitized Request History/i).waitFor({ timeout: 10000 });
    const analyticsBody = await page.locator("main").innerText();
    await page.screenshot({ path: path.join(SHOTS_DIR, "08_analytics_sanitized.png"), fullPage: true });
    report.workflows.analytics = {
      ok: analyticsBody.includes("Sanitized Request History") && !analyticsBody.includes("Briefly explain why model switching"),
    };

    // 9. Experiments Explorer (Phase 7 default + plots)
    await page.getByRole("button", { name: "Experiments & Benchmarks" }).click();
    await page.getByText(/Phase 7 Frozen Independent Evaluation/i).first().waitFor({ timeout: 10000 });
    await page.waitForTimeout(800);
    const loadedImgs = await page.evaluate(() =>
      Array.from(document.querySelectorAll("img")).map((img) => ({
        alt: img.alt,
        complete: img.complete,
        naturalWidth: img.naturalWidth,
      }))
    );
    await page.screenshot({ path: path.join(SHOTS_DIR, "09_experiments_phase7.png"), fullPage: true });
    report.workflows.experiments = {
      ok: loadedImgs.length >= 5 && loadedImgs.every((i) => i.complete && i.naturalWidth > 0),
      images_loaded: loadedImgs.length,
    };

    // 10. Recorded Demo + Light Theme + Tablet/Mobile Responsive checks
    await page.getByRole("button", { name: "Overview" }).click();
    await page.getByRole("button", { name: /^Recorded Demo$/i }).click();
    await page.getByText(/RECORDED DEMO \(READ-ONLY\)/i).waitFor({ timeout: 5000 });
    await page.getByRole("button", { name: "Exit Recorded Demo" }).click();

    await page.setViewportSize({ width: 768, height: 1024 });
    await page.waitForTimeout(200);
    const tabletOverflow = await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth);

    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(200);
    const mobileOverflow = await page.evaluate(() => document.documentElement.scrollWidth > document.documentElement.clientWidth);
    await page.getByRole("button", { name: "Open menu" }).click();
    await page.waitForTimeout(200);
    await page.screenshot({ path: path.join(SHOTS_DIR, "10_mobile_drawer.png"), fullPage: false });
    await page.getByRole("button", { name: "Close navigation" }).click();

    report.workflows.responsive_and_demo = {
      ok: !tabletOverflow && !mobileOverflow,
      tablet_overflow: tabletOverflow,
      mobile_overflow: mobileOverflow,
    };

    report.console_errors = consoleErrors;
    report.page_errors = pageErrors;
    report.failed_requests = failedRequests;
    console.log(JSON.stringify(report, null, 2));
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
