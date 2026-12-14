/** X-TERMINAL frontend behavior. */

import { api } from "./api.js";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => document.querySelectorAll(selector);

const appLayout = $(".app-layout");
const sidebar = $("#sidebar");
const fileInput = $("#fileInput");
const labsNav = $("#labsNav");
const workspace = $(".workspace");
const originalFrame = $("#originalFrame");
const imgOriginal = $("#imgOriginal");
const imgProcessed = $("#imgProcessed");
const compareOriginal = $("#compareOriginal");
const comparisonLayer = $("#comparisonLayer");
const propertiesPanel = $("#propertiesPanel");
const propertiesContent = $("#propertiesContent");
const executionConsole = $("#executionConsole");
const logEntries = $("#logEntries");
const infoGrid = $("#infoGrid");
const statsGrid = $("#statsGrid");

const labDescriptions = {
  lab1: "Grayscale conversion",
  lab2: "Image details and translation",
  lab3: "Pixel-level image statistics",
  lab4: "Geometric transformations",
  lab5: "Histogram and thresholding",
  lab6: "Histogram and equalization",
  lab7: "Point intensity operations",
  lab8: "Image repair and restoration",
  lab9: "Kernel filters and intensity scaling",
  lab10: "Fourier-domain filtering",
  lab11: "Threshold, edge, and region methods",
  lab12: "Binary shape operations",
  lab13: "Encoding and reconstruction",
};

const THEMES = ["dark", "light", "midnight", "amber", "dracula", "nord"];
const THEME_META_COLORS = {
  dark: "#03090b",
  light: "#dce8e4",
  midnight: "#040812",
  amber: "#0d0803",
  dracula: "#12081f",
  nord: "#d8dee9",
};

function savedTheme() {
  try {
    const saved = localStorage.getItem("theme");
    return THEMES.includes(saved) ? saved : "dark";
  } catch {
    return "dark";
  }
}

const state = {
  imageId: null,
  originalImageId: null,
  resultImageId: null,
  imageInfo: null,
  imageBlobUrl: null,
  processedBlobUrl: null,
  processedFileName: null,
  processedOperation: null,
  labs: null,
  selectedLab: null,
  selectedOperation: null,
  processing: false,
  zoom: 1,
  lastExecution: null,
  comparisonMetrics: null,
  comparisonError: null,
  visualizationUrls: [],
  theme: savedTheme(),
};

function init() {
  createXMarks();
  createMatrixRain();
  applyTheme();
  writeLog("INFO", "X-TERMINAL interface initialized.");

  $("#uploadBtn").addEventListener("click", () => fileInput.click());
  $("#emptyUploadBtn").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", async (event) => {
    const [file] = event.target.files;
    if (file) await handleFile(file);
    fileInput.value = "";
  });

  $("#sampleBtn").addEventListener("click", () => {
    showToast("Sample images are not available in this build.", "info");
  });
  $("#resetBtn").addEventListener("click", clearImage);
  $("#runBtn").addEventListener("click", executeOperation);
  $("#executeOpBtn").addEventListener("click", executeOperation);
  $("#runAgainBtn").addEventListener("click", executeOperation);
  $("#downloadBtn").addEventListener("click", downloadProcessed);
  $("#fullscreenBtn").addEventListener("click", toggleFullscreen);

  $("#themeToggle").addEventListener("click", toggleThemeMenu);
  $$(".theme-option").forEach((option) => {
    option.addEventListener("click", () => selectTheme(option.dataset.themeName));
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".theme-picker")) closeThemeMenu();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeThemeMenu();
  });
  $("#aboutBtn").addEventListener("click", () => openInfoDialog(
    "ABOUT THE WORKSTATION",
    "X-TERMINAL",
    "A browser-based image processing workstation built by Omar Essa. All listed labs and operation parameters are loaded from the connected FastAPI backend."
  ));
  $("#helpBtn").addEventListener("click", () => openInfoDialog(
    "QUICK GUIDE",
    "Run an image operation",
    "Upload or drop an image, choose an operation from a lab in the left index, adjust its available parameters, then run it. Compare the source and result with the slider; download the output when ready."
  ));
  $("#infoDialog").addEventListener("click", (event) => {
    if (event.target === $("#infoDialog")) $("#infoDialog").close();
  });

  $("#overviewBtn").addEventListener("click", showLabsOverview);
  $("#sidebarToggle").addEventListener("click", toggleSidebar);
  $("#propertiesToggle").addEventListener("click", () => propertiesPanel.classList.toggle("open"));
  $("#propertiesClose").addEventListener("click", () => propertiesPanel.classList.remove("open"));

  $("#collapseConsole").addEventListener("click", () => {
    const collapsed = executionConsole.classList.toggle("collapsed");
    $("#collapseConsole").setAttribute("aria-label", collapsed ? "Expand console" : "Collapse console");
    $("#collapseConsole").textContent = collapsed ? "⌃" : "⌄";
  });
  $$(".console-tab").forEach((tab) => tab.addEventListener("click", () => switchConsoleTab(tab)));

  $("#compareSlider").addEventListener("input", updateComparison);
  $("#zoomInBtn").addEventListener("click", () => setZoom(state.zoom + 0.1));
  $("#zoomOutBtn").addEventListener("click", () => setZoom(state.zoom - 0.1));
  $("#fitImageBtn").addEventListener("click", () => setZoom(1));

  ["dragenter", "dragover"].forEach((eventName) => {
    workspace.addEventListener(eventName, (event) => {
      event.preventDefault();
      workspace.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((eventName) => {
    workspace.addEventListener(eventName, (event) => {
      event.preventDefault();
      workspace.classList.remove("drag-over");
    });
  });
  workspace.addEventListener("drop", async (event) => {
    const [file] = event.dataTransfer.files;
    if (file) await handleFile(file);
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      propertiesPanel.classList.remove("open");
      appLayout.classList.remove("sidebar-open");
    }
  });

  renderInfoGrid();
  loadLabs();
}

function createXMarks() {
  $$("[data-x-mark]").forEach((mark) => {
    for (let row = 0; row < 9; row += 1) {
      for (let column = 0; column < 9; column += 1) {
        if (row !== column && row + column !== 8) continue;
        const cube = document.createElement("span");
        cube.className = `x-cube ${column < 4 ? "red" : "green"}`;
        cube.style.animationDelay = `${((row * 3 + column * 2) % 12) * 0.055}s`;
        mark.appendChild(cube);
      }
    }
  });
}

function createMatrixRain() {
  const rain = $("#matrixRain");
  const columns = Math.min(24, Math.ceil(window.innerWidth / 58));
  const alphabet = "0123456789ABCDEF";
  for (let index = 0; index < columns; index += 1) {
    const column = document.createElement("span");
    const chars = Array.from({ length: 14 }, () => alphabet[Math.floor(Math.random() * alphabet.length)]);
    column.className = `matrix-column${index % 7 === 0 ? " red" : ""}`;
    column.textContent = chars.join("\n");
    column.style.setProperty("--column-left", `${(index / columns) * 100}%`);
    column.style.setProperty("--fall-time", `${19 + (index % 8) * 2}s`);
    column.style.setProperty("--fall-delay", `${-((index * 1.7) % 22)}s`);
    rain.appendChild(column);
  }
}

async function loadLabs() {
  try {
    state.labs = await api.listLabs();
    renderLabs();
    writeLog("SUCCESS", `Connected to backend registry. ${Object.keys(state.labs).length} labs loaded.`);
  } catch (error) {
    console.error(error);
    labsNav.replaceChildren();
    const message = document.createElement("div");
    message.className = "nav-loading";
    message.textContent = `Registry unavailable: ${error.message}`;
    labsNav.appendChild(message);
    writeLog("ERROR", `Failed to load labs: ${error.message}`);
    showToast(`Could not load labs: ${error.message}`, "error");
  }
}

function renderLabs() {
  labsNav.replaceChildren();
  for (const [labId, lab] of Object.entries(state.labs)) {
    const section = document.createElement("section");
    section.className = "lab-section";
    section.dataset.lab = labId;

    const header = document.createElement("button");
    header.className = "lab-header";
    header.type = "button";
    header.setAttribute("aria-expanded", "false");

    const number = document.createElement("span");
    number.className = "lab-number";
    number.textContent = labId.replace("lab", "").padStart(2, "0");

    const title = document.createElement("span");
    title.className = "lab-title";
    const titleText = document.createElement("strong");
    titleText.textContent = lab.title;
    const description = document.createElement("small");
    description.textContent = labDescriptions[labId] || "Image processing operations";
    title.append(titleText, description);

    const arrow = document.createElement("span");
    arrow.className = "lab-arrow";
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = "›";
    header.append(number, title, arrow);

    const operations = document.createElement("div");
    operations.className = "lab-ops";
    operations.hidden = true;
    for (const [operationId, operation] of Object.entries(lab.operations)) {
      const button = document.createElement("button");
      button.className = "op-btn";
      button.type = "button";
      button.textContent = operation.name;
      button.dataset.lab = labId;
      button.dataset.operation = operationId;
      button.addEventListener("click", () => selectOperation(labId, operationId, button));
      operations.appendChild(button);
    }

    header.addEventListener("click", () => {
      const expanded = header.getAttribute("aria-expanded") !== "true";
      header.setAttribute("aria-expanded", String(expanded));
      operations.hidden = !expanded;
      $("#overviewBtn").classList.remove("active");
      if (expanded) section.scrollIntoView({ block: "nearest", behavior: "smooth" });
    });

    section.append(header, operations);
    labsNav.appendChild(section);
  }
}

function showLabsOverview() {
  $("#overviewBtn").classList.add("active");
  $$(".lab-header").forEach((header) => header.setAttribute("aria-expanded", "false"));
  $$(".lab-ops").forEach((operations) => { operations.hidden = true; });
  labsNav.scrollTo({ top: 0, behavior: "smooth" });
  appLayout.classList.remove("sidebar-open");
  writeLog("INFO", "Labs overview opened.");
}

function selectOperation(labId, operationId, button) {
  $$(".op-btn").forEach((item) => item.classList.toggle("active", item === button));
  $$(".lab-section").forEach((section) => section.classList.toggle("selected", section.dataset.lab === labId));
  $("#overviewBtn").classList.remove("active");

  state.selectedLab = labId;
  state.selectedOperation = operationId;
  const operation = state.labs[labId].operations[operationId];
  $("#panelOpName").textContent = operation.name;
  renderParams(operation.parameters);
  $("#runBtn").disabled = !state.imageId || state.processing;
  $("#executeOpBtn").disabled = !state.imageId || state.processing;
  setExecutionStatus("ready", state.imageId ? "Operation selected. Ready to run." : "Upload an image to execute this operation.");
  writeLog("INFO", `Selected operation: ${operation.name} (${labId}/${operationId}).`);

  if (window.matchMedia("(max-width: 980px)").matches) {
    propertiesPanel.classList.add("open");
    appLayout.classList.remove("sidebar-open");
  }
}

function renderParams(parameters = []) {
  propertiesContent.replaceChildren();
  if (!parameters.length) {
    const empty = document.createElement("div");
    empty.className = "properties-empty";
    empty.innerHTML = '<span aria-hidden="true">⌖</span><p>This operation has no configurable parameters.</p>';
    propertiesContent.appendChild(empty);
    return;
  }

  for (const parameter of parameters) {
    const group = document.createElement("div");
    group.className = "param-group";
    const label = document.createElement("label");
    label.className = "param-label";
    label.textContent = parameter.label;
    label.htmlFor = `param-${parameter.id}`;
    group.appendChild(label);

    const hint = document.createElement("span");
    hint.className = "param-hint";
    hint.textContent = getParameterHint(parameter);
    if (hint.textContent) group.appendChild(hint);

    if (parameter.type === "select") {
      const select = document.createElement("select");
      select.className = "param-select";
      select.id = `param-${parameter.id}`;
      select.dataset.param = parameter.id;
      for (const value of parameter.options || []) {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = value;
        option.selected = value === parameter.default;
        select.appendChild(option);
      }
      group.appendChild(select);
    } else if (parameter.type === "text") {
      const input = document.createElement("input");
      input.className = "param-number";
      input.type = "text";
      input.id = `param-${parameter.id}`;
      input.dataset.param = parameter.id;
      input.value = parameter.default ?? "";
      group.appendChild(input);
    } else if (parameter.type === "boolean") {
      const row = document.createElement("label");
      row.className = "param-check-row";
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.id = `param-${parameter.id}`;
      checkbox.dataset.param = parameter.id;
      checkbox.checked = parameter.default === true;
      const text = document.createElement("span");
      text.textContent = parameter.label;
      row.append(checkbox, text);
      group.appendChild(row);
    } else {
      appendNumericParameter(group, parameter);
    }
    propertiesContent.appendChild(group);
  }
}

function getParameterHint(parameter) {
  if (parameter.type === "select") return (parameter.options || []).join(" / ");
  if (parameter.type === "boolean") return `Default: ${parameter.default ? "on" : "off"}`;
  const range = [];
  if (parameter.min !== undefined) range.push(`min ${parameter.min}`);
  if (parameter.max !== undefined) range.push(`max ${parameter.max}`);
  return `Default ${parameter.default}${range.length ? ` · ${range.join(" · ")}` : ""}`;
}

function coordinateLimit(parameter) {
  // Pixel-coordinate parameters are bounded by the loaded image, not the
  // generic registry max (100000): cap inputs/sliders at the image size.
  if (!state.imageInfo) return null;
  if (["left", "right", "seed_x", "x"].includes(parameter.id)) return state.imageInfo.columns;
  if (["top", "bottom", "seed_y", "y"].includes(parameter.id)) return state.imageInfo.rows;
  return null;
}

function appendNumericParameter(group, parameter) {
  const limit = coordinateLimit(parameter);
  const max = limit ?? parameter.max;
  const defaultValue = limit !== null && parameter.default > limit ? limit : parameter.default;
  const row = document.createElement("div");
  row.className = "param-number-row";
  const number = document.createElement("input");
  number.className = "param-number";
  number.type = "number";
  number.id = `param-${parameter.id}`;
  number.dataset.param = parameter.id;
  number.value = defaultValue ?? "";
  if (parameter.min !== undefined) number.min = parameter.min;
  if (max !== undefined) number.max = max;
  if (parameter.step !== undefined) number.step = parameter.step;
  row.appendChild(number);

  if (parameter.min !== undefined && max !== undefined) {
    const range = document.createElement("input");
    range.className = "param-range";
    range.type = "range";
    range.min = parameter.min;
    range.max = max;
    range.step = parameter.step ?? 1;
    range.value = defaultValue ?? parameter.min;
    range.setAttribute("aria-label", `${parameter.label} slider`);
    range.addEventListener("input", () => { number.value = range.value; });
    number.addEventListener("input", () => {
      if (number.value !== "") range.value = number.value;
    });
    row.insertBefore(range, number);
  }
  group.appendChild(row);
}

function collectParams() {
  const params = {};
  propertiesContent.querySelectorAll("[data-param]").forEach((input) => {
    if (input.type === "checkbox") {
      params[input.dataset.param] = input.checked;
    } else if (input.type === "number") {
      if (input.value !== "") params[input.dataset.param] = Number(input.value);
    } else {
      params[input.dataset.param] = input.value;
    }
  });
  return params;
}

async function handleFile(file) {
  if (!file.type.startsWith("image/")) {
    showToast("Please select a valid image file.", "error");
    writeLog("ERROR", `Rejected non-image file: ${file.name}.`);
    return;
  }

  try {
    writeLog("INFO", `Uploading ${file.name}…`);
    const info = await api.uploadImage(file);
    if (state.imageBlobUrl) URL.revokeObjectURL(state.imageBlobUrl);
    state.imageId = info.image_id;
    state.originalImageId = info.image_id;
    state.imageInfo = info;
    state.imageBlobUrl = URL.createObjectURL(file);

    imgOriginal.src = state.imageBlobUrl;
    originalFrame.classList.add("has-image");
    $("#origDims").textContent = `${info.rows} × ${info.columns}`;
    $("#origFilename").textContent = info.filename;
    $("#origChannels").textContent = `${info.channels} CHANNEL${info.channels === 1 ? "" : "S"}`;
    clearProcessedResult();
    $("#runBtn").disabled = !state.selectedOperation || state.processing;
    $("#executeOpBtn").disabled = !state.selectedOperation || state.processing;
    renderInfoGrid();
    if (state.selectedLab && state.selectedOperation) {
      renderParams(state.labs[state.selectedLab].operations[state.selectedOperation].parameters);
    }
    setExecutionStatus("ready", "Image loaded. Select or run an operation.");
    writeLog("SUCCESS", `Image uploaded: ${info.filename} (${info.rows} × ${info.columns}, ${info.channels} channel(s)).`);
    showToast("Image uploaded successfully.", "success");
  } catch (error) {
    console.error(error);
    writeLog("ERROR", `Upload failed: ${error.message}`);
    showToast(error.message, "error");
  }
}

function clearProcessedResult() {
  clearAnalysis();
  if (state.processedBlobUrl) URL.revokeObjectURL(state.processedBlobUrl);
  state.processedBlobUrl = null;
  state.processedFileName = null;
  state.processedOperation = null;
  state.resultImageId = null;
  state.lastExecution = null;
  state.comparisonMetrics = null;
  state.comparisonError = null;
  comparisonLayer.hidden = true;
  $("#processedEmpty").hidden = false;
  $("#compareControl").hidden = true;
  $("#downloadBtn").disabled = true;
  $("#runAgainBtn").hidden = true;
  $("#processedOperation").textContent = "NO RESULT YET";
  setResultBadge("ready");
  renderStatsGrid(null);
}

function clearAnalysis() {
  state.visualizationUrls.forEach((url) => URL.revokeObjectURL(url));
  state.visualizationUrls = [];
  $("#analysisPanel").hidden = true;
  $("#analysisSummary").replaceChildren();
  $("#analysisImages").replaceChildren();
  $("#analysisTables").replaceChildren();
}

function clearImage() {
  if (state.imageBlobUrl) URL.revokeObjectURL(state.imageBlobUrl);
  state.imageBlobUrl = null;
  state.imageId = null;
  state.originalImageId = null;
  state.imageInfo = null;
  imgOriginal.removeAttribute("src");
  originalFrame.classList.remove("has-image");
  $("#origDims").textContent = "— × —";
  $("#origFilename").textContent = "NO IMAGE LOADED";
  $("#origChannels").textContent = "— CHANNELS";
  clearProcessedResult();

  state.selectedLab = null;
  state.selectedOperation = null;
  $$(".op-btn, .lab-section").forEach((item) => item.classList.remove("active", "selected"));
  $("#panelOpName").textContent = "Select a lab operation";
  renderParams([]);
  $("#runBtn").disabled = true;
  $("#executeOpBtn").disabled = true;
  renderInfoGrid();
  setExecutionStatus("ready", "Upload an image and select an operation to start.");
  writeLog("INFO", "Workspace reset. Ready for a new image.");
}

async function executeOperation() {
  if (!state.imageId || !state.selectedLab || !state.selectedOperation || state.processing) return;

  const { selectedLab, selectedOperation } = state;
  const operation = state.labs[selectedLab].operations[selectedOperation];
  const params = collectParams();
  state.processing = true;
  $("#runBtn").disabled = true;
  $("#executeOpBtn").disabled = true;
  $("#runAgainBtn").disabled = true;
  setExecutionStatus("processing", `Running ${operation.name}…`);
  setResultBadge("processing");
  const startedAt = performance.now();
  writeLog("INFO", `Submitting ${selectedLab}/${selectedOperation} to the image service.`);

  try {
    const result = await api.processImage(
      state.imageId,
      selectedLab,
      selectedOperation,
      params,
      operation.analysis === true,
    );
    const durationMs = Math.round(performance.now() - startedAt);
    state.resultImageId = result.resultImageId || null;
    if (result.resultImageId) {
      state.imageId = result.resultImageId;
    }
    if (state.processedBlobUrl) URL.revokeObjectURL(state.processedBlobUrl);
    state.processedBlobUrl = result.url;
    state.processedFileName = state.imageInfo?.filename || "image";
    state.processedOperation = { labId: selectedLab, operationId: selectedOperation, name: operation.name };
    state.lastExecution = {
      durationMs,
      sizeBytes: result.blob.size,
      contentType: result.blob.type,
      metadata: result.metadata,
      results: result.results,
    };
    renderAnalysis(result);
    state.comparisonMetrics = null;
    state.comparisonError = null;

    imgProcessed.src = result.url;
    compareOriginal.src = state.imageBlobUrl;
    comparisonLayer.hidden = false;
    $("#processedEmpty").hidden = true;
    $("#compareControl").hidden = false;
    $("#compareSlider").value = "50";
    updateComparison();
    $("#processedOperation").textContent = `${operation.name} · ${formatBytes(result.blob.size)}`;
    $("#downloadBtn").disabled = false;
    $("#runAgainBtn").hidden = false;
    $("#runAgainBtn").disabled = false;
    setResultBadge("success");
    setExecutionStatus("success", `${operation.name} completed in ${durationMs} ms.`);
    renderStatsGrid(state.lastExecution);
    writeLog("SUCCESS", `${operation.name} completed in ${durationMs} ms. Output: ${formatBytes(result.blob.size)}.`);
    try {
      if (!state.originalImageId || !state.resultImageId) {
        throw new Error("The source or result image ID is unavailable.");
      }
      state.comparisonMetrics = await api.compareImages(state.originalImageId, state.resultImageId);
      renderStatsGrid(state.lastExecution);
      writeLog("SUCCESS", "Source and result comparison metrics loaded.");
    } catch (error) {
      state.comparisonError = error.message;
      renderStatsGrid(state.lastExecution);
      writeLog("ERROR", `Image comparison failed: ${error.message}`);
    }
    showToast("Processing completed successfully.", "success");
  } catch (error) {
    console.error(error);
    const durationMs = Math.round(performance.now() - startedAt);
    setResultBadge("failed");
    setExecutionStatus("failed", `${operation.name} failed: ${error.message}`);
    writeLog("ERROR", `Processing failed after ${durationMs} ms: ${error.message}`);
    showToast(error.message, "error");
  } finally {
    state.processing = false;
    $("#runBtn").disabled = !state.selectedOperation || !state.imageId;
    $("#executeOpBtn").disabled = !state.selectedOperation || !state.imageId;
    $("#runAgainBtn").disabled = false;
  }
}

function renderAnalysis(result) {
  clearAnalysis();
  const analysisResults = result.results || {};
  const visualizations = result.visualizations || [];
  if (!Object.keys(analysisResults).length && !visualizations.length) return;

  const summaryItems = Object.entries(analysisResults).filter(
    ([key, value]) => !["histogram", "huffman_codes", "threshold_history", "psnr_infinite"].includes(key)
      && (value === null || ["string", "number", "boolean"].includes(typeof value)),
  );
  const seed = analysisResults.seed;
  if (seed && typeof seed === "object") {
    summaryItems.push(["seed", `x=${seed.x}, y=${seed.y}, intensity=${seed.intensity}`]);
  }
  for (const [key, value] of summaryItems) {
    let display = value;
    if (key === "psnr_db" && analysisResults.psnr_infinite) display = "∞ (lossless)";
    else if (typeof value === "number") {
      display = key === "compression_ratio" ? `${value.toFixed(3)}:1` : value.toFixed(4).replace(/\.?0+$/, "");
    } else if (value === null) {
      display = "Not defined";
    }
    appendInfoItem($("#analysisSummary"), key.replaceAll("_", " "), display);
  }

  for (const item of visualizations) {
    const figure = document.createElement("figure");
    figure.className = "analysis-figure";
    const image = document.createElement("img");
    image.src = item.url;
    image.alt = item.label;
    image.loading = "lazy";
    const caption = document.createElement("figcaption");
    caption.textContent = item.label;
    figure.append(image, caption);
    $("#analysisImages").appendChild(figure);
    state.visualizationUrls.push(item.url);
  }

  const histogram = analysisResults.histogram;
  if (Array.isArray(histogram) && histogram.length) {
    const details = document.createElement("details");
    details.className = "analysis-details";
    const summary = document.createElement("summary");
    summary.textContent = `Histogram probabilities and Huffman codes (${histogram.length} symbols)`;
    const table = document.createElement("table");
    const header = document.createElement("tr");
    ["Value", "Count", "Probability", "Code"].forEach((label) => {
      const cell = document.createElement("th");
      cell.textContent = label;
      header.appendChild(cell);
    });
    table.appendChild(header);
    histogram.forEach((entry) => {
      const row = document.createElement("tr");
      [entry.value, entry.count, Number(entry.probability).toFixed(6), entry.code].forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = String(value);
        row.appendChild(cell);
      });
      table.appendChild(row);
    });
    details.append(summary, table);
    $("#analysisTables").appendChild(details);
  }

  const history = analysisResults.threshold_history;
  if (Array.isArray(history) && history.length) {
    const details = document.createElement("details");
    details.className = "analysis-details";
    const summary = document.createElement("summary");
    summary.textContent = "Iterative threshold history";
    const values = document.createElement("p");
    values.textContent = history.map((value) => Number(value).toFixed(2)).join(" → ");
    details.append(summary, values);
    $("#analysisTables").appendChild(details);
  }

  $("#analysisPanel").hidden = false;
}

function setExecutionStatus(status, message) {
  const label = status.toUpperCase();
  $("#resultCard").dataset.status = status;
  $("#execStatusText").textContent = label;
  $("#resultMessage").textContent = message;
  $("#execStatusIndicator").className = `result-indicator status-${status}`;
}

function setResultBadge(status) {
  const badge = $("#resultStatusBadge");
  badge.className = `result-badge status-${status}`;
  badge.textContent = status.toUpperCase();
}

function updateComparison() {
  const position = Number($("#compareSlider").value);
  comparisonLayer.style.setProperty("--compare-position", `${position}%`);
}

function setZoom(value) {
  state.zoom = Math.max(0.5, Math.min(2, Math.round(value * 10) / 10));
  $("#zoomValue").textContent = `${Math.round(state.zoom * 100)}%`;
  imgOriginal.style.transform = `scale(${state.zoom})`;
  comparisonLayer.style.setProperty("--image-zoom", state.zoom);
}

function toggleSidebar() {
  if (window.matchMedia("(max-width: 680px)").matches) {
    appLayout.classList.toggle("sidebar-open");
  } else {
    appLayout.classList.toggle("sidebar-collapsed");
  }
}

function switchConsoleTab(selectedTab) {
  $$(".console-tab").forEach((tab) => {
    const active = tab === selectedTab;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  $$(".console-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel${selectedTab.dataset.tab[0].toUpperCase()}${selectedTab.dataset.tab.slice(1)}`);
  });
}

function renderInfoGrid() {
  infoGrid.replaceChildren();
  if (!state.imageInfo) {
    appendInfoItem(infoGrid, "Image", "No image loaded");
    return;
  }
  const info = state.imageInfo;
  appendInfoItem(infoGrid, "Filename", info.filename);
  appendInfoItem(infoGrid, "Dimensions", `${info.rows} × ${info.columns}`);
  appendInfoItem(infoGrid, "Channels", info.channels);
  appendInfoItem(infoGrid, "Pixel type", info.dtype);
  appendInfoItem(infoGrid, "Format", info.content_type?.split("/")[1] || "—");
  appendInfoItem(infoGrid, "Total pixels", Number(info.total_pixels).toLocaleString());
}

function renderStatsGrid(execution) {
  statsGrid.replaceChildren();
  if (!execution) {
    appendInfoItem(statsGrid, "Execution", "No completed operation");
    return;
  }
  appendInfoItem(statsGrid, "Execution time", `${execution.durationMs} ms (client measured)`);
  appendInfoItem(statsGrid, "Result size", `${execution.sizeBytes} bytes`);
  appendInfoItem(statsGrid, "Content type", execution.contentType || "Not provided");
  appendInfoItem(statsGrid, "Operation", `${state.processedOperation.labId}/${state.processedOperation.operationId}`);

  if (state.comparisonMetrics?.dimensions_match && state.comparisonMetrics.metrics) {
    const { mse, rmse, psnr, identical } = state.comparisonMetrics.metrics;
    appendInfoItem(statsGrid, "Comparison", "Source vs result");
    appendInfoItem(statsGrid, "MSE", Number(mse).toFixed(2));
    appendInfoItem(statsGrid, "RMSE", Number(rmse).toFixed(2));
    appendInfoItem(statsGrid, "PSNR", identical ? "∞ (identical)" : `${Number(psnr).toFixed(2)} dB`);
  } else if (state.comparisonMetrics) {
    appendInfoItem(statsGrid, "Comparison", "Dimensions differ; metrics unavailable");
  } else if (state.comparisonError) {
    appendInfoItem(statsGrid, "Comparison", `Unavailable: ${state.comparisonError}`);
  }

  const metadata = execution.metadata["x-metadata"];
  if (metadata) {
    const details = document.createElement("details");
    details.className = "stat-item metadata-detail";
    const summary = document.createElement("summary");
    summary.textContent = "Backend response metadata";
    const value = document.createElement("pre");
    value.textContent = metadata;
    details.append(summary, value);
    statsGrid.appendChild(details);
  }
}

function appendInfoItem(parent, label, value) {
  const item = document.createElement("div");
  item.className = parent === statsGrid ? "stat-item" : "info-item";
  const name = document.createElement("span");
  name.textContent = label;
  const content = document.createElement("strong");
  content.textContent = String(value ?? "—");
  content.title = content.textContent;
  item.append(name, content);
  parent.appendChild(item);
}

function writeLog(level, message) {
  const entry = document.createElement("div");
  entry.className = `log-entry log-${level.toLowerCase()}`;
  const time = document.createElement("span");
  time.className = "log-time";
  time.textContent = new Date().toLocaleTimeString([], { hour12: false });
  const status = document.createElement("span");
  status.className = "log-level";
  status.textContent = `[${level}]`;
  const text = document.createElement("span");
  text.className = "log-msg";
  text.textContent = message;
  entry.append(time, status, text);
  logEntries.appendChild(entry);
  while (logEntries.children.length > 200) logEntries.firstElementChild.remove();
  logEntries.scrollTop = logEntries.scrollHeight;
}

function downloadProcessed() {
  if (!state.processedBlobUrl) return;
  const link = document.createElement("a");
  const baseName = (state.processedFileName || "image").replace(/\.[^/.]+$/, "") || "image";
  link.href = state.processedBlobUrl;
  link.download = `processed_${baseName}.png`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  writeLog("INFO", `Downloaded result for ${state.processedOperation?.name || "last operation"}.`);
}

async function toggleFullscreen() {
  try {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
    } else {
      await $("#processedFrame").requestFullscreen();
    }
  } catch (error) {
    showToast(`Fullscreen preview is unavailable: ${error.message}`, "error");
    writeLog("WARN", `Could not open fullscreen preview: ${error.message}`);
  }
}

function applyTheme() {
  document.documentElement.dataset.theme = state.theme;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.content = THEME_META_COLORS[state.theme] || THEME_META_COLORS.dark;
  $("#themeToggle").setAttribute("aria-label", `Theme: ${state.theme}. Select theme`);
  $(".theme-label").textContent = state.theme.toUpperCase();
  $$(".theme-option").forEach((option) => {
    option.setAttribute("aria-checked", String(option.dataset.themeName === state.theme));
  });
  try {
    localStorage.setItem("theme", state.theme);
  } catch (error) {
    console.warn("Theme preference could not be saved.", error);
  }
}

function toggleThemeMenu() {
  const menu = $("#themeMenu");
  const open = menu.hidden;
  menu.hidden = !open;
  $("#themeToggle").setAttribute("aria-expanded", String(open));
  if (open) $(`.theme-option[data-theme-name="${state.theme}"]`)?.focus();
}

function closeThemeMenu() {
  const menu = $("#themeMenu");
  if (!menu || menu.hidden) return;
  menu.hidden = true;
  $("#themeToggle").setAttribute("aria-expanded", "false");
}

function selectTheme(theme) {
  if (!THEMES.includes(theme)) return;
  const changed = theme !== state.theme;
  state.theme = theme;
  applyTheme();
  closeThemeMenu();
  $("#themeToggle").focus();
  if (changed) writeLog("INFO", `Interface theme switched to ${state.theme}.`);
}

function openInfoDialog(eyebrow, title, message) {
  $("#dialogEyebrow").textContent = eyebrow;
  $("#dialogTitle").textContent = title;
  $("#dialogText").textContent = message;
  $("#infoDialog").showModal();
}

function showToast(message, type = "info") {
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  $("#toastContainer").appendChild(toast);
  window.setTimeout(() => toast.remove(), 4200);
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

init();
