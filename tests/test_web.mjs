import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { after, before, test } from "node:test";

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const baseURL = process.env.TEXTSNAP_TEST_URL || "http://127.0.0.1:8000";
const input = process.env.TEXTSNAP_TEST_IMAGE
  || fileURLToPath(new URL("../data/sprint1_baseline/01.png", import.meta.url));
const screenshots = process.env.TEXTSNAP_SCREENSHOTS;
let browser;

before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

test("desktop selects an image, then reads it with the real CPU API", async () => {
  const page = await browser.newPage({ viewport: { width: 1536, height: 1024 } });
  try {
    await page.goto(baseURL);
    await page.getByRole("heading", { name: "Trích xuất chữ từ ảnh" }).waitFor();
    if (screenshots) await page.screenshot({ path: join(screenshots, "desktop-upload.png") });
    let requests = 0;
    page.on("request", (request) => { if (isOcr(request)) requests += 1; });
    await chooseFile(page, "Chọn ảnh");
    await page.getByRole("img", { name: "Ảnh đã chọn" }).waitFor();
    assert.equal(requests, 0);

    await readImage(page);
    assert.match(await page.locator("#recognized-text").innerText(), /Nguyễn Văn An/);
    assert.ok(await page.locator("#outline polygon").count() >= 3);
    assert.equal(requests, 1);
    assert.ok((await page.locator("#image-panel").boundingBox()).x
      < (await page.locator("#text-panel").boundingBox()).x);
    if (screenshots) await page.screenshot({ path: join(screenshots, "desktop-result.png") });

    await page.getByRole("button", { name: "Ảnh đã xử lý", exact: true }).click();
    await page.getByRole("img", { name: "Ảnh đã xử lý", exact: true }).waitFor();
    await page.getByRole("heading", { name: "Histogram mức xám" }).waitFor();
    assert.equal(await page.locator("#outline").isVisible(), false);
    await page.getByRole("button", { name: "Ảnh gốc" }).click();
    assert.equal(await page.locator("#outline").isVisible(), true);
    assert.equal(await page.title(), "TextSnap");
    assert.equal(await page.getByRole("link", { name: "TextSnap", exact: true }).count(), 1);
    assert.ok(await page.locator("#image-viewer").evaluate(viewer => viewer.scrollHeight - viewer.clientHeight < 3));
    await page.getByRole("button", { name: "Phóng to" }).click();
    await page.getByRole("button", { name: "125%", exact: true }).waitFor();
    await page.getByRole("button", { name: "125%", exact: true }).click();
    const imageBefore = await page.locator("#image-panel").boundingBox();
    const textBefore = await page.locator("#text-panel").boundingBox();
    await page.getByText("Chi tiết xử lý", { exact: true }).click();
    await page.getByText("Nhận dạng", { exact: true }).waitFor();
    const imageAfter = await page.locator("#image-panel").boundingBox();
    const textAfter = await page.locator("#text-panel").boundingBox();
    const details = await page.locator("#processing-details").boundingBox();
    assert.ok(details.y >= Math.max(imageAfter.y + imageAfter.height, textAfter.y + textAfter.height));
    assert.ok(Math.abs(imageBefore.height - imageAfter.height) < 1, "Opening details keeps the image panel stable");
    assert.ok(Math.abs(textBefore.height - textAfter.height) < 1, "Opening details keeps the text panel stable");
    if (screenshots) await page.screenshot({ path: join(screenshots, "desktop-details.png"), fullPage: true });
  } finally {
    await page.close();
  }
});

test("mobile keeps the camera selection on cancel or network failure and renders real OCR", async () => {
  const context = await browser.newContext({
    viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true,
    ignoreHTTPSErrors: true, permissions: ["clipboard-read", "clipboard-write"],
  });
  try {
    const page = await context.newPage();
    await page.goto(baseURL);
    assert.equal(await page.locator("#camera-input").getAttribute("capture"), "environment");
    if (baseURL.startsWith("https:")) assert.ok(await page.evaluate(() => isSecureContext));
    assert.ok((await page.getByRole("button", { name: "Chụp ảnh" }).boundingBox()).height >= 44);
    assert.ok((await page.getByRole("button", { name: "Chọn ảnh" }).boundingBox()).height >= 44);
    if (screenshots) await page.screenshot({ path: join(screenshots, "mobile-upload.png") });
    await chooseFile(page, "Chụp ảnh");
    await page.getByRole("img", { name: "Ảnh đã chọn" }).waitFor();
    const initialURL = await page.locator("#upload-image").getAttribute("src");
    const canceled = page.waitForEvent("filechooser");
    await page.getByRole("button", { name: "Chụp lại" }).click();
    await canceled;
    await page.locator("#camera-input").dispatchEvent("cancel");
    assert.equal(await page.locator("#upload-image").getAttribute("src"), initialURL);

    await page.route("**/ocr", (route) => route.abort("failed"), { times: 1 });
    await page.getByRole("button", { name: "Đọc chữ", exact: true }).click();
    await page.getByRole("button", { name: "Thử lại" }).waitFor();
    assert.equal(await page.locator("#upload-image").getAttribute("src"), initialURL);

    await readImage(page, "Thử lại");
    assert.equal(await page.locator("#text-panel").isVisible(), true);
    assert.equal(await page.locator("#image-panel").isVisible(), false);
    if (screenshots) await page.screenshot({ path: join(screenshots, "mobile-result.png") });
    await page.getByRole("button", { name: "Sao chép" }).click();
    const transcript = await page.evaluate(() => navigator.clipboard.readText());
    assert.match(transcript, /Nguyễn Văn An/);
    await page.getByText("Chi tiết xử lý", { exact: true }).click();
    const waitMetric = await page.getByText("Chờ xử lý", { exact: true }).boundingBox();
    const preprocessMetric = await page.getByText("Tiền xử lý", { exact: true }).boundingBox();
    assert.equal(waitMetric.y, preprocessMetric.y, "Mobile timings fit into two columns");
    assert.ok(preprocessMetric.x > waitMetric.x);
    if (screenshots) await page.screenshot({ path: join(screenshots, "mobile-details.png"), fullPage: true });
    await page.getByText("Chi tiết xử lý", { exact: true }).click();
    await page.getByRole("tab", { name: "Ảnh", exact: true }).click();
    await page.locator("#outline polygon").first().waitFor();
    await checkOverlay(page);
    await page.setViewportSize({ width: 360, height: 780 });
    await checkOverlay(page);
    await page.getByRole("heading", { name: "Histogram mức xám" }).waitFor();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 360);
    await page.setViewportSize({ width: 844, height: 390 });
    assert.ok(await page.getByRole("tab", { name: "Ảnh", exact: true }).isVisible());
    await checkOverlay(page);
  } finally {
    await context.close();
  }
});

test("an unavailable OCR server keeps the image selected and allows retry", async () => {
  const page = await browser.newPage();
  try {
    await page.goto(baseURL);
    await chooseFile(page, "Chọn ảnh");
    const preview = page.getByRole("img", { name: "Ảnh đã chọn" });
    const selectedImage = await preview.getAttribute("src");

    await page.route("**/ocr", (route) => route.fulfill({
      status: 502, contentType: "text/html", body: "<h1>Bad Gateway</h1>",
    }), { times: 1 });
    await page.getByRole("button", { name: "Đọc chữ", exact: true }).click();
    const retry = page.getByRole("button", { name: "Thử lại", exact: true });
    await retry.waitFor();
    assert.equal(await page.locator("#upload-message").innerText(),
      "Máy chủ OCR tạm thời không phản hồi. Hãy thử lại sau.");
    assert.equal(await preview.getAttribute("src"), selectedImage);

    await page.route("**/ocr", (route) => route.fulfill({
      status: 503, json: { detail: { code: "ocr_busy" } },
    }), { times: 1 });
    await retry.click();
    await page.getByText("Hệ thống đang bận. Hãy thử lại sau ít giây.", { exact: true }).waitFor();
    await readImage(page, "Thử lại");
  } finally {
    await page.close();
  }
});

test("drag and drop and the demo image stop at preview before any OCR request", async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  try {
    await page.goto(baseURL);
    let requests = 0;
    page.on("request", (request) => { if (isOcr(request)) requests += 1; });
    const fileBytes = Array.from(await readFile(input));
    const dataTransfer = await page.evaluateHandle((bytes) => {
      const transfer = new DataTransfer();
      transfer.items.add(new File([new Uint8Array(bytes)], "keo-tha.png", { type: "image/png" }));
      return transfer;
    }, fileBytes);
    await page.locator("#drop-zone").dispatchEvent("drop", { dataTransfer });
    await page.getByText("keo-tha.png", { exact: true }).waitFor();
    assert.equal(requests, 0);

    await page.goto(baseURL);
    await page.getByRole("button", { name: "Dùng ảnh mẫu" }).click();
    await page.getByRole("img", { name: "Ảnh đã chọn" }).waitFor();
    assert.equal(requests, 0);
    await readImage(page);
    assert.ok(await page.locator("#outline polygon").count() > 0);
    if (screenshots) await page.screenshot({ path: join(screenshots, "desktop-sample-result.png") });
  } finally {
    await page.close();
  }
});

test("OCR text remains plain text and a warning with coordinates is drawn on the source", async () => {
  const page = await browser.newPage();
  try {
    const text = "<img src=x onerror=alert(1)>";
    const polygon = [[50, 50], [240, 50], [240, 100], [50, 100]];
    await page.route("**/ocr", (route) => route.fulfill({ json: {
      text,
      lines: [{ text, polygon }],
      image_size: { width: 1080, height: 1440 },
      warnings: [{ message: "Có một dòng cần kiểm tra.", polygon }],
    } }));
    await page.goto(baseURL);
    await chooseFile(page, "Chọn ảnh");
    await readImage(page);
    assert.equal(await page.locator("#recognized-text").innerText(), text);
    assert.equal(await page.locator("#recognized-text img").count(), 0);
    await page.getByText("Có một dòng cần kiểm tra.").waitFor();
    assert.equal(await page.locator("#outline .warning-polygon").count(), 1);
    assert.equal(await page.getByRole("button", { name: "Ảnh xem trước" }).isEnabled(), false);
  } finally {
    await page.close();
  }
});

test("the processed preview shows the applied method and renders both log histograms", async () => {
  const page = await browser.newPage();
  try {
    const sample = await readFile(new URL("../app/web/static/sample.jpg", import.meta.url));
    const before = Array(256).fill(0);
    const after = Array(256).fill(0);
    before[32] = after[84] = 999;
    before[1] = after[4] = 9;
    await page.route("**/ocr", (route) => route.fulfill({ json: {
      text: "TextSnap",
      lines: [],
      image_size: { width: 1080, height: 1440 },
      warnings: [],
      preprocessing: { method: "log", perspective_corrected: false },
      preview: `data:image/jpeg;base64,${sample.toString("base64")}`,
      histograms: { before, after },
    } }));
    await page.goto(baseURL);
    await chooseFile(page, "Chọn ảnh");
    await readImage(page);
    await page.getByRole("button", { name: "Ảnh đã xử lý", exact: true }).click();
    await page.getByText("Phương pháp · Logarit", { exact: true }).waitFor();
    assert.equal(await page.locator("#outline").isVisible(), false);
    const plots = page.getByRole("img", { name: /^(Trước|Sau) xử lý/ });
    assert.equal(await plots.count(), 2);
    for (const [index, gray] of [1, 4].entries()) {
      const heights = await plots.nth(index).evaluate((canvas, level) => {
        const context = canvas.getContext("2d");
        const column = context.getImageData(level * canvas.width / 256, 0, 1, canvas.height).data;
        return column.filter((value, offset) => offset % 4 === 3 && value > 0).length / canvas.height;
      }, gray);
      assert.ok(Math.abs(heights - 1 / 3) < 0.02, "A 9-pixel bin occupies a third of the shared log scale");
    }
  } finally {
    await page.close();
  }
});

function isOcr(request) {
  return new URL(request.url()).pathname === "/ocr" && request.method() === "POST";
}

async function chooseFile(page, name) {
  const chooser = page.waitForEvent("filechooser");
  await page.getByRole("button", { name, exact: true }).click();
  await (await chooser).setFiles(input);
}

async function readImage(page, name = "Đọc chữ") {
  const response = page.waitForResponse((reply) => isOcr(reply.request()));
  await page.getByRole("button", { name, exact: true }).click();
  assert.equal((await response).status(), 200);
  await page.getByRole("heading", { name: "Kết quả nhận dạng" }).waitFor();
}

async function checkOverlay(page) {
  const image = await page.locator("#result-image").boundingBox();
  const outline = await page.locator("#outline").boundingBox();
  for (const key of ["x", "y", "width", "height"]) {
    assert.ok(Math.abs(image[key] - outline[key]) < 2, `Overlay alignment at ${key}`);
  }
  const sourceRatio = await page.locator("#outline").evaluate(({ viewBox }) => {
    const { width, height } = viewBox.baseVal;
    return width / height;
  });
  assert.ok(Math.abs(image.width / image.height - sourceRatio) < 0.01, "EXIF-normalized aspect ratio");
}
