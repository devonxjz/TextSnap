import { createRequire } from "node:module";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const baseURL = new URL(process.argv[2] || "http://127.0.0.1:8000");
const input = process.argv[3] || fileURLToPath(new URL("../app/web/static/sample.jpg", import.meta.url));

const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const rows = [];
  for (let index = 0; index < 6; index += 1) {
    await page.goto(baseURL.href);
    await page.locator("#file-input").setInputFiles(input);
    let submittedAt;
    const start = page.waitForEvent("request", { predicate: (request) => {
      if (new URL(request.url()).pathname !== "/ocr" || request.method() !== "POST") return false;
      submittedAt = performance.now();
      return true;
    } });
    const response = page.waitForResponse((reply) => new URL(reply.url()).pathname === "/ocr");
    await page.getByRole("button", { name: "Đọc chữ", exact: true }).click();
    const [, reply] = await Promise.all([start, response]);
    if (!reply.ok()) throw new Error(`OCR request returned ${reply.status()}`);
    await page.locator("#recognized-text").filter({ hasText: /\S/ }).waitFor({ state: "visible" });
    const renderMs = performance.now() - submittedAt;
    const data = await reply.json();
    rows.push({ render_ms: renderMs, preview: Boolean(data.preview),
      timings_ms: data.timings_ms });
  }

  const measurements = rows.slice(1);
  const latency = (values) => {
    const sorted = [...values].sort((a, b) => a - b);
    return { p50: sorted[Math.ceil(0.5 * sorted.length) - 1], p95: sorted[Math.ceil(0.95 * sorted.length) - 1] };
  };
  console.log(JSON.stringify({
    origin: baseURL.origin, browser: `Chromium ${browser.version()}`, viewport: page.viewportSize(),
    secure_context: await page.evaluate(() => window.isSecureContext),
    camera_capture: await page.locator("#camera-input").getAttribute("capture"),
    preview: measurements.every((row) => row.preview), warmup: 1,
    render_ms: latency(measurements.map((row) => row.render_ms)),
    pipeline_ms: latency(measurements.map((row) => row.timings_ms.total)),
    queue_ms: latency(measurements.map((row) => row.timings_ms.queue_wait)), measurements,
  }, null, 2));
} finally {
  await browser.close();
}
