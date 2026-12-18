const sampleURL = "/static/sample.jpg";
const maxUploadBytes = 20 * 1024 * 1024;
const svgNamespace = "http://www.w3.org/2000/svg";
const uploadErrors = {
  invalid_image: "Ảnh có thể bị hỏng. Hãy chọn hoặc chụp lại ảnh.",
  unsupported_image_type: "Hãy chọn ảnh JPG hoặc PNG.",
  image_too_large: "Ảnh vượt quá 20 MiB. Hãy chọn ảnh nhỏ hơn.",
  request_too_large: "Ảnh vượt quá 20 MiB. Hãy chọn ảnh nhỏ hơn.",
  image_too_many_pixels: "Ảnh vượt quá 25 triệu pixel. Hãy chọn ảnh có độ phân giải thấp hơn.",
  ocr_busy: "Hệ thống đang bận. Hãy thử lại sau ít giây.",
};
const timingLabels = {
  queue_wait: "Chờ xử lý",
  preprocessing: "Tiền xử lý",
  detection: "Phát hiện dòng",
  rescan: "Quét lại chữ nhỏ",
  cropping: "Cắt dòng",
  recognition: "Nhận dạng",
  assembly: "Ghép kết quả",
};
const processingLabels = { original: "Ảnh gốc", log: "Logarit", retinex: "Retinex", invert: "Đảo sáng tối" };

const get = (id) => document.getElementById(id);
const uploadView = get("upload-view");
const uploadImage = get("upload-image");
const uploadForm = get("upload-form");
const dropZone = get("drop-zone");
const fileInput = get("file-input");
const cameraInput = get("camera-input");
const readButton = get("read-button");
const sampleButton = get("sample-button");
const newImage = get("new-image");
const resultView = get("result-view");
const resultImage = get("result-image");
const imageFrame = get("image-frame");
const outline = get("outline");
const copyButton = get("copy-button");
const tabList = get("result-tabs");
const tabs = Array.from(tabList.querySelectorAll("[role=tab]"));
const imageButtons = [get("original-button"), get("preview-button")];
const fileButtons = [get("pick-image"), get("change-image"), newImage];
const cameraButtons = [get("take-photo"), get("retake-photo")];

const state = {
  file: null,
  photoURL: null,
  result: null,
  pending: null,
  retry: false,
  zoom: 100,
};

for (const button of fileButtons) button.addEventListener("click", handleFilePicker);
for (const button of cameraButtons) button.addEventListener("click", handleCamera);
for (const input of [fileInput, cameraInput]) input.addEventListener("change", handleImageSelect);
dropZone.addEventListener("dragover", handleDragOver);
dropZone.addEventListener("dragleave", handleDragLeave);
dropZone.addEventListener("drop", handleDrop);
sampleButton.addEventListener("click", handleSample);
uploadForm.addEventListener("submit", handleSubmit);
uploadImage.addEventListener("error", handlePreviewError);
copyButton.addEventListener("click", handleCopy);
tabList.addEventListener("click", handleTabClick);
tabList.addEventListener("keydown", handleTabKey);
imageButtons[0].addEventListener("click", () => showResultImage("original"));
imageButtons[1].addEventListener("click", () => showResultImage("preview"));
resultImage.addEventListener("load", () => {
  imageFrame.style.setProperty("--image-ratio", String(resultImage.naturalWidth / resultImage.naturalHeight));
});
get("zoom-out").addEventListener("click", () => setZoom(state.zoom - 25));
get("zoom-in").addEventListener("click", () => setZoom(state.zoom + 25));
get("zoom-level").addEventListener("click", () => setZoom(100));
window.addEventListener("pagehide", (event) => { if (!event.persisted) releasePhotoURL(); });

function handleFilePicker() {
  openPicker(fileInput);
}

function handleCamera() {
  openPicker(cameraInput);
}

function openPicker(input) {
  if (state.pending) return;
  input.value = "";
  input.click();
}

function handleImageSelect(event) {
  const [file] = event.currentTarget.files;
  if (file && !state.pending) selectPhoto(file);
}

function handleDragOver(event) {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = state.pending ? "none" : "copy";
  if (!state.pending) dropZone.classList.add("is-dragging");
}

function handleDragLeave(event) {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("is-dragging");
}

function handleDrop(event) {
  event.preventDefault();
  dropZone.classList.remove("is-dragging");
  if (state.pending) return;
  const [file] = event.dataTransfer.files;
  if (file) selectPhoto(file);
}

async function handleSample() {
  if (state.pending) return;
  showError("");
  setPending("sample");
  try {
    const response = await fetch(sampleURL);
    if (!response.ok) throw new Error("Sample unavailable");
    selectPhoto(new File([await response.blob()], "phieu-giao-nhan.jpg", { type: "image/jpeg" }));
  } catch {
    showError("Không tải được ảnh mẫu. Hãy thử lại hoặc chọn ảnh của bạn.");
  } finally {
    setPending(null);
  }
}

function selectPhoto(file) {
  if (!/^image\/(jpeg|png)$/i.test(file.type) && !/\.(jpe?g|png)$/i.test(file.name)) {
    showError(uploadErrors.unsupported_image_type);
    return;
  }
  if (file.size === 0 || file.size > maxUploadBytes) {
    showError(file.size === 0 ? "Tệp ảnh rỗng. Hãy chọn ảnh khác." : uploadErrors.image_too_large);
    return;
  }

  releasePhotoURL();
  state.file = file;
  state.photoURL = URL.createObjectURL(file);
  state.result = null;
  state.retry = false;
  resultImage.removeAttribute("src");
  outline.replaceChildren();
  uploadImage.src = state.photoURL;
  uploadImage.alt = "Ảnh đã chọn";
  get("media-title").textContent = "Ảnh đã chọn";
  get("selected-filename").textContent = file.name;
  get("read-label").textContent = "Đọc chữ";
  uploadView.classList.add("has-image");
  uploadView.hidden = false;
  resultView.hidden = true;
  newImage.hidden = true;
  dropZone.hidden = true;
  sampleButton.hidden = true;
  get("preview-actions").hidden = false;
  showError("");
  focusHeading("upload-title");
}

function releasePhotoURL() {
  if (state.photoURL) URL.revokeObjectURL(state.photoURL);
  state.photoURL = null;
}

function handlePreviewError() {
  if (state.file) showError(uploadErrors.invalid_image);
}

async function handleSubmit(event) {
  event.preventDefault();
  if (!state.file || state.pending) return;

  showError("");
  setPending("ocr");
  const body = new FormData();
  body.append("file", state.file);
  body.append("preview", "true");

  try {
    const response = await fetch("/ocr", { method: "POST", body });
    const data = await response.json().catch(() => null);
    if (!response.ok) {
      state.retry = true;
      const fallback = [502, 503, 504].includes(response.status)
        ? "Máy chủ OCR tạm thời không phản hồi. Hãy thử lại sau."
        : "Không xử lý được ảnh. Hãy thử lại.";
      showError(uploadErrors[data?.detail?.code] || fallback);
      return;
    }
    if (typeof data?.text !== "string" || !Array.isArray(data.lines) || !data.image_size) {
      throw new Error("Invalid OCR response");
    }
    state.retry = false;
    state.result = data;
    showResult(data);
  } catch {
    state.retry = true;
    showError("Không nhận được kết quả. Hãy kiểm tra kết nối và thử lại.");
  } finally {
    setPending(null);
  }
}

function showError(message) {
  const notice = get("upload-message");
  notice.textContent = message;
  notice.hidden = !message;
}

function setPending(action) {
  state.pending = action;
  for (const button of [...fileButtons, ...cameraButtons, readButton, sampleButton]) {
    button.disabled = action !== null;
  }
  uploadForm.setAttribute("aria-busy", String(action === "ocr"));
  get("upload-status").textContent = action === "ocr" ? "Đang đọc ảnh." : "";
  get("read-label").textContent = action === "ocr" ? "Đang đọc chữ…" : state.retry ? "Thử lại" : "Đọc chữ";
  sampleButton.textContent = action === "sample" ? "Đang tải ảnh mẫu…" : "Dùng ảnh mẫu";
}

function showResult(result) {
  uploadView.hidden = true;
  resultView.hidden = false;
  newImage.hidden = false;
  get("result-filename").textContent = state.file.name;
  get("copy-label").textContent = "Sao chép";
  get("copy-status").textContent = "";
  copyButton.disabled = !result.text;
  get("processing-details").open = false;

  const text = get("recognized-text");
  text.replaceChildren();
  if (result.text) {
    const [first, ...rest] = result.text.split("\n");
    const header = document.createElement("span");
    header.className = "first-line";
    header.textContent = first;
    text.append(header);
    if (rest.length) text.append("\n", rest.join("\n"));
  }

  const warnings = result.warnings || [];
  get("warning-text").textContent = warnings.map((warning) => {
    if (warning === "no_text_detected") return "Không tìm thấy chữ. Hãy thử chụp gần hơn và đủ sáng.";
    if (warning === "image_blurred") return "Ảnh bị nhòe. Hãy giữ máy ổn định và chụp lại.";
    if (warning === "glare_detected") return "Ảnh bị lóa. Hãy chụp lại với ánh sáng đều, tránh phản chiếu.";
    if (warning === "page_rotated") return "Ảnh có thể đang xoay ngang. Hãy xoay ảnh thẳng đứng rồi đọc lại.";
    return warning?.message || "Có vùng chữ cần kiểm tra.";
  }).join(" ");
  get("result-notice").hidden = warnings.length === 0;

  const { width, height } = result.image_size;
  imageFrame.style.setProperty("--image-ratio", String(width / height));
  outline.setAttribute("viewBox", `0 0 ${width} ${height}`);
  outline.replaceChildren();
  for (const line of result.lines) addPolygon(line.polygon);
  for (const warning of warnings) addPolygon(warning?.polygon, "warning-polygon");

  renderHistograms(result.histograms);
  renderTimings(result.timings_ms, result.preprocessing);
  selectTab("text");
  setZoom(100);
  showResultImage("original");
  focusHeading("result-title");
}

function addPolygon(points, className = "") {
  if (!Array.isArray(points) || points.length !== 4
    || !points.every((point) => Array.isArray(point) && point.length === 2 && point.every(Number.isFinite))) return;
  const polygon = document.createElementNS(svgNamespace, "polygon");
  polygon.setAttribute("points", points.map(([x, y]) => `${x},${y}`).join(" "));
  if (className) polygon.setAttribute("class", className);
  outline.append(polygon);
}

function renderHistograms(histograms) {
  const section = get("image-histograms");
  const series = [histograms?.before, histograms?.after];
  section.hidden = !series.every((bins) => Array.isArray(bins) && bins.length === 256
    && bins.every((count) => Number.isSafeInteger(count) && count >= 0));
  if (section.hidden) return;

  const peak = Math.max(...series[0], ...series[1]);
  const ceiling = Math.max(1, Math.ceil(Math.log10(1 + peak)));
  for (const [index, chart] of Array.from(section.querySelectorAll("figure")).entries()) {
    const bins = series[index];
    const canvas = chart.querySelector("canvas");
    const context = canvas.getContext("2d");
    const binWidth = canvas.width / bins.length;
    chart.querySelector(".histogram-counts span").textContent = ceiling;
    const mode = bins.indexOf(Math.max(...bins));
    const label = chart.querySelector("figcaption").textContent;
    canvas.setAttribute("aria-label", `${label} · Mức xám xuất hiện nhiều nhất là ${mode}.`);
    context.clearRect(0, 0, canvas.width, canvas.height);
    context.fillStyle = getComputedStyle(canvas).color;
    bins.forEach((count, level) => {
      const height = canvas.height * Math.log10(1 + count) / ceiling;
      context.fillRect(level * binWidth, canvas.height - height, binWidth, height);
    });
  }
}

function renderTimings(timings, preprocessing) {
  const total = get("processing-total");
  const hasTotal = Number.isFinite(timings?.total);
  total.hidden = !hasTotal;
  total.textContent = hasTotal ? `Tổng OCR · ${formatMilliseconds(timings.total)}` : "";

  const method = preprocessing?.method;
  get("processing-method").hidden = !method;
  get("processing-method-name").textContent = processingLabels[method] || method || "";

  const list = get("timings");
  list.replaceChildren();
  for (const [key, label] of Object.entries(timingLabels)) {
    if (Number.isFinite(timings?.[key])) {
      appendDetail(list, label, formatMilliseconds(timings[key]));
    }
  }
}

function formatMilliseconds(value) {
  return `${value.toLocaleString("vi-VN", { maximumFractionDigits: 1 })} ms`;
}

function appendDetail(list, label, value) {
  const metric = document.createElement("div");
  const term = document.createElement("dt");
  const detail = document.createElement("dd");
  term.textContent = label;
  detail.textContent = value;
  metric.append(term, detail);
  list.append(metric);
}

function handleTabClick(event) {
  const tab = event.target.closest("[data-tab]");
  if (tab) selectTab(tab.dataset.tab);
}

function handleTabKey(event) {
  const active = tabs.indexOf(document.activeElement);
  if (active < 0 || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
  event.preventDefault();
  const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : 1 - active;
  selectTab(tabs[next].dataset.tab);
  tabs[next].focus();
}

function selectTab(name) {
  resultView.dataset.tab = name;
  for (const tab of tabs) {
    const selected = tab.dataset.tab === name;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
}

function showResultImage(mode) {
  const preview = state.result?.preview;
  const preprocessing = state.result?.preprocessing;
  const hasPreview = typeof preview === "string" && preview.startsWith("data:image/jpeg;base64,");
  const hasProcessingView = !get("image-histograms").hidden || preprocessing?.perspective_corrected
    || (preprocessing?.method && preprocessing.method !== "original");
  const previewLabel = hasProcessingView ? "Ảnh đã xử lý" : "Ảnh xem trước";
  const usingPreview = mode === "preview" && hasPreview;
  imageButtons[0].setAttribute("aria-pressed", String(!usingPreview));
  imageButtons[1].setAttribute("aria-pressed", String(usingPreview));
  imageButtons[1].disabled = !hasPreview;
  imageButtons[1].textContent = previewLabel;
  resultImage.src = usingPreview ? preview : state.photoURL;
  resultImage.alt = usingPreview ? previewLabel : "Ảnh gốc";
  let caption = "Khung chữ hiển thị trên ảnh gốc.";
  if (usingPreview) {
    const method = preprocessing?.method;
    if (!hasProcessingView) caption = "Bản thu nhỏ của ảnh gốc.";
    else if (method === "original") caption = "Giữ độ sáng gốc.";
    else if (method) caption = `Phương pháp · ${processingLabels[method] || method}`;
    else caption = "Bản xem trước sau tiền xử lý.";
  }
  get("image-caption").textContent = caption;
  outline.toggleAttribute("hidden", usingPreview);
}

function setZoom(value) {
  state.zoom = Math.max(50, Math.min(200, value));
  imageFrame.style.setProperty("--zoom", String(state.zoom / 100));
  get("zoom-level").textContent = `${state.zoom}%`;
  get("zoom-out").disabled = state.zoom === 50;
  get("zoom-in").disabled = state.zoom === 200;
}

async function handleCopy() {
  if (!state.result?.text) return;
  try {
    await navigator.clipboard.writeText(state.result.text);
    get("copy-label").textContent = "Đã sao chép";
    get("copy-status").textContent = "Đã sao chép văn bản.";
  } catch {
    get("copy-status").textContent = "Không sao chép được. Bạn có thể bôi đen văn bản để sao chép.";
  }
}

function focusHeading(id) {
  get(id).focus({ preventScroll: true });
  window.scrollTo(0, 0);
}
