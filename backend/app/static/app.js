(() => {
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  let distributionChart, trafficChart, modelChart;
  let datasetLoaded = false;
  let laboratoryLoaded = false;

  function isDark() { return document.documentElement.classList.contains("dark"); }

  function applyTheme(theme, persist = true) {
    const dark = theme === "dark";
    document.documentElement.classList.toggle("dark", dark);
    document.documentElement.classList.toggle("light-mode", !dark);
    document.body.classList.toggle("light-mode", !dark);
    if (persist) localStorage.setItem("netsentry-theme", theme);
    $$('[aria-label="Switch theme"]').forEach((button) => {
      button.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
    });
    updateAllChartThemes();
  }

  function chartPalette() {
    const dark = isDark();
    return {
      text: dark ? "#94a3b8" : "#64748b",
      grid: dark ? "rgba(51,65,85,.55)" : "rgba(226,232,240,.95)",
      legend: dark ? "#cbd5e1" : "#334155",
      border: dark ? "#0f172a" : "#ffffff",
    };
  }

  function updateAllChartThemes() {
    const palette = chartPalette();
    [distributionChart, trafficChart, modelChart].filter(Boolean).forEach((chart) => {
      if (chart.options?.plugins?.legend?.labels) chart.options.plugins.legend.labels.color = palette.legend;
      if (chart.options?.scales?.x) {
        chart.options.scales.x.ticks.color = palette.text;
        chart.options.scales.x.grid.color = palette.grid;
      }
      if (chart.options?.scales?.y) {
        chart.options.scales.y.ticks.color = palette.text;
        chart.options.scales.y.grid.color = palette.grid;
      }
      chart.update("none");
    });
  }

  const savedTheme = localStorage.getItem("netsentry-theme");
  applyTheme(savedTheme || (window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark"), false);

  $("#theme-toggle")?.addEventListener("click", () => applyTheme(isDark() ? "light" : "dark"));
  $("#mobile-theme-toggle")?.addEventListener("click", () => applyTheme(isDark() ? "light" : "dark"));

  const views = {
    overview: $("#overview-view"),
    dataset: $("#dataset-view"),
    traffic: $("#traffic-view"),
    laboratory: $("#laboratory-view"),
    explainability: $("#explainability-view"),
  };
  const titles = {
    overview: "Platform Overview",
    dataset: "Dataset Explorer",
    traffic: "Traffic Analysis",
    laboratory: "Model Laboratory",
    explainability: "SHAP Explainability",
  };

  function showView(name) {
    if (!views[name]) return;
    Object.entries(views).forEach(([key, view]) => view?.classList.toggle("active", key === name));
    $$(".nav-button, .mobile-nav").forEach((button) => button.classList.toggle("active", button.dataset.view === name));
    $("#page-title").textContent = titles[name];
    if (name === "dataset") loadDatasetExplorer();
    if (name === "laboratory") loadLaboratory();
    if (history.replaceState) history.replaceState(null, "", `#${name}`);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  $$(".nav-button, .mobile-nav").forEach((button) => button.addEventListener("click", () => showView(button.dataset.view)));
  $$('[data-open-view]').forEach((button) => button.addEventListener("click", () => showView(button.dataset.openView)));

  async function fetchJson(url) {
    const response = await fetch(url);
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
    return payload;
  }

  async function loadDatasetExplorer() {
    if (datasetLoaded) return;
    try {
      const stats = await fetchJson("/api/v1/dataset-stats");
      $("#dataset-records").textContent = Number(stats.total_records).toLocaleString();
      $("#dataset-features").textContent = Number(stats.total_features).toLocaleString();
      $("#dataset-classes").textContent = Number(stats.class_count).toLocaleString();
      $("#dataset-updated").textContent = "500k stratified sample";

      const entries = Object.entries(stats.class_distribution || {}).sort((a, b) => b[1] - a[1]);
      const palette = chartPalette();
      const ctx = $("#distribution-chart");
      if (distributionChart) distributionChart.destroy();
      distributionChart = new Chart(ctx, {
        type: "doughnut",
        data: { labels: entries.map(([label]) => label), datasets: [{ data: entries.map(([, value]) => value), backgroundColor: ["#6366f1","#10b981","#ef4444","#06b6d4","#f59e0b","#ec4899","#8b5cf6","#14b8a6","#f97316","#64748b","#22d3ee","#a855f7","#84cc16","#fb7185","#38bdf8"], borderColor: palette.border, borderWidth: 3 }] },
        options: { responsive:true, maintainAspectRatio:false, cutout:"58%", plugins:{legend:{position:"bottom",labels:{color:palette.legend,boxWidth:9,padding:9,font:{family:"Plus Jakarta Sans",size:10}}}} }
      });

      const previewBody = $("#preview-body");
      previewBody.replaceChildren();
      (stats.first_rows || []).forEach((row) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td>${row["Destination Port"] ?? "N/A"}</td><td>${row["Flow Duration"] ?? "N/A"}</td><td>${row["Fwd Packet Length Mean"] ?? "N/A"}</td><td>${row["Flow Bytes/s"] ?? "N/A"}</td><td><span class="table-label">${row.Label ?? "N/A"}</span></td>`;
        previewBody.append(tr);
      });
      datasetLoaded = true;
    } catch (error) {
      $("#dataset-updated").textContent = error.message;
    }
  }

  let modelMetricCache = null;

  function formatAccuracy(value) {
    const truncated = Math.trunc(Number(value) * 10000) / 100;
    return `${truncated.toFixed(2)}%`;
  }

  async function engineSummary(modelType) {
    try {
      if (!modelMetricCache) modelMetricCache = await fetchJson("/api/v1/model-info");
      const desiredName = modelType === "random_forest" ? "Random Forest" : "XGBoost";
      const row = (modelMetricCache.final_metrics || []).find((item) => item.Model === desiredName);
      if (!row) throw new Error("Model metric not found");
      if (modelSelect?.value === modelType) {
        $("#selected-engine-label").textContent = `Model: ${row.Model}`;
        $("#selected-engine-accuracy").textContent = `(${formatAccuracy(row.Accuracy)} Acc)`;
        $("#engine-summary").innerHTML = `<div class="engine-row"><span>Model</span><strong>${row.Model}</strong></div><div class="engine-row"><span>Accuracy</span><strong>${formatAccuracy(row.Accuracy)}</strong></div><div class="engine-row"><span>Macro F1</span><strong>${(Number(row["Macro F1"])*100).toFixed(2)}%</strong></div><div class="engine-row"><span>Classes</span><strong>${modelMetricCache.class_wise_metrics ? 15 : "N/A"}</strong></div>`;
      }
    } catch (error) {
      if (modelSelect?.value === modelType) {
        $("#selected-engine-accuracy").textContent = "Metrics unavailable";
        $("#engine-summary").innerHTML = `<div class="engine-row"><span>Status</span><strong>${error.message}</strong></div>`;
      }
    }
  }

  async function loadLaboratory() {
    if (laboratoryLoaded) return;
    try {
      const payload = await fetchJson("/api/v1/model-info");
      const rows = payload.final_metrics || [];
      const palette = chartPalette();
      const labels = rows.map((row) => row.Model);
      const accuracy = rows.map((row) => Number(row.Accuracy) * 100);
      const macroF1 = rows.map((row) => Number(row["Macro F1"]) * 100);
      if (modelChart) modelChart.destroy();
      modelChart = new Chart($("#model-chart"), {
        type:"bar",
        data:{labels,datasets:[{label:"Accuracy (%)",data:accuracy,backgroundColor:"#10b981",borderRadius:8},{label:"Macro F1 (%)",data:macroF1,backgroundColor:"#6366f1",borderRadius:8}]},
        options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{position:"bottom",labels:{color:palette.legend,boxWidth:10,padding:14}}},scales:{x:{ticks:{color:palette.text},grid:{color:palette.grid}},y:{beginAtZero:true,max:100,ticks:{color:palette.text},grid:{color:palette.grid}}}}
      });

      const body = $("#model-metrics-body");
      body.replaceChildren();
      rows.forEach((row) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td><strong>${row.Model}</strong></td><td>${(Number(row.Accuracy)*100).toFixed(2)}%</td><td>${(Number(row.Precision)*100).toFixed(2)}%</td><td>${(Number(row.Recall)*100).toFixed(2)}%</td><td><span class="metric-badge">${(Number(row["Macro F1"])*100).toFixed(2)}%</span></td>`;
        body.append(tr);
      });

      const grid = $("#class-metrics-grid");
      grid.replaceChildren();
      (payload.class_wise_metrics || []).forEach((row) => {
        const card = document.createElement("article");
        card.className = "class-card";
        card.innerHTML = `<div><strong>${row.Class}</strong><small>${Number(row.Support).toLocaleString()} support</small></div><div class="class-scores"><span>Precision<strong>${(Number(row.Precision)*100).toFixed(1)}%</strong></span><span>Recall<strong>${(Number(row.Recall)*100).toFixed(1)}%</strong></span><span>F1<strong>${(Number(row["F1-score"])*100).toFixed(1)}%</strong></span></div>`;
        grid.append(card);
      });
      laboratoryLoaded = true;
    } catch (error) {
      $("#model-metrics-body").innerHTML = `<tr><td colspan="5">${error.message}</td></tr>`;
    }
  }

  const modelSelect = $("#model-select");
  modelSelect?.addEventListener("change", () => {
    const modelName = modelSelect.value === "random_forest" ? "Random Forest" : "XGBoost";
    $("#selected-engine-label").textContent = `Model: ${modelName}`;
    $("#selected-engine-accuracy").textContent = "Loading metrics…";
    engineSummary(modelSelect.value);
  });
  const initialModelType = modelSelect?.value || "xgboost";
  const initialModelName = initialModelType === "random_forest" ? "Random Forest" : "XGBoost";
  $("#selected-engine-label").textContent = `Model: ${initialModelName}`;
  engineSummary(initialModelType);

  const form = $("#upload-form");
  const input = $("#file-input");
  const dropZone = $("#drop-zone");
  const analyzeButton = $("#analyze-button");
  const fileName = $("#file-name");
  const terminal = $("#log-terminal");
  const logLines = $("#log-lines");
  const logOutput = $("#log-output");
  let selectedFile = null;

  function chooseFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".csv")) {
      selectedFile = null;
      fileName.textContent = "Please choose a .csv file";
      analyzeButton.disabled = true;
      return;
    }
    selectedFile = file;
    fileName.textContent = `${file.name} · ${(file.size / 1048576).toFixed(2)} MB`;
    analyzeButton.disabled = false;
  }

  dropZone?.addEventListener("click", () => input.click());
  input?.addEventListener("change", () => chooseFile(input.files[0]));
  ["dragenter","dragover"].forEach((name) => dropZone?.addEventListener(name, (event) => { event.preventDefault(); dropZone.classList.add("drop-active"); }));
  ["dragleave","drop"].forEach((name) => dropZone?.addEventListener(name, (event) => { event.preventDefault(); dropZone.classList.remove("drop-active"); }));
  dropZone?.addEventListener("drop", (event) => chooseFile(event.dataTransfer.files[0]));

  function appendLog(message) {
    const line = document.createElement("div");
    line.textContent = `> ${message}`;
    logLines.append(line);
    logOutput.scrollTop = logOutput.scrollHeight;
  }

  function renderTrafficChart(counts) {
    const entries = Object.entries(counts).filter(([label]) => label !== "BENIGN");
    const palette = chartPalette();
    if (trafficChart) trafficChart.destroy();
    trafficChart = new Chart($("#traffic-chart"), {type:"pie",data:{labels:entries.map(([label])=>label),datasets:[{data:entries.map(([,value])=>value),backgroundColor:["#ef4444","#f97316","#eab308","#06b6d4","#8b5cf6","#ec4899","#14b8a6","#6366f1"],borderColor:palette.border,borderWidth:3}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{position:"bottom",labels:{color:palette.legend,boxWidth:9,padding:10}}}}});
  }

  function renderFlows(flows) {
    const body = $("#flows-body");
    body.replaceChildren();
    flows.slice(0,5).forEach((flow) => {
      const attack = flow.predicted_label !== "BENIGN";
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${flow.destination_port ?? "N/A"}</td><td>${flow.flow_duration == null ? "N/A" : Number(flow.flow_duration).toLocaleString()}</td><td><span class="table-label ${attack ? "attack" : "benign"}">${flow.predicted_label}</span></td><td>${(Number(flow.confidence)*100).toFixed(1)}%</td>`;
      body.append(tr);
    });
  }

  form?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!selectedFile) return;
    const modelType = modelSelect.value;
    const modelName = modelType === "random_forest" ? "Random Forest" : "XGBoost";
    const body = new FormData();
    body.append("file", selectedFile);
    body.append("model_type", modelType);

    terminal.classList.remove("hidden");
    logLines.replaceChildren();
    $("#analysis-results").classList.add("hidden");
    $("#error-message").classList.add("hidden");
    analyzeButton.disabled = true;
    appendLog("Uploading file to Flask API...");

    const simulated = [`Parsing CSV and identifying traffic flows...`,`Validating 77 feature columns...`,`Running ${modelName} inference engine...`,`Calculating threat probabilities...`];
    let index = 0;
    const timer = setInterval(() => { if (index < simulated.length) appendLog(simulated[index++]); },650);

    try {
      const response = await fetch("/api/v1/analyze", {method:"POST",body});
      const payload = await response.json();
      clearInterval(timer);
      if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
      (payload.logs || []).forEach(appendLog);
      appendLog("Analysis Complete.");

      const counts = payload.counts || {};
      const total = Number(payload.row_count || 0);
      const benign = Number(counts.BENIGN || 0);
      $("#total-flows").textContent = total.toLocaleString();
      $("#benign-flows").textContent = benign.toLocaleString();
      $("#attack-flows").textContent = (total-benign).toLocaleString();
      renderTrafficChart(counts);
      renderFlows(payload.top_suspicious_flows || []);
      $("#analysis-results").classList.remove("hidden");
      $("#analysis-results").scrollIntoView({behavior:"smooth",block:"start"});
    } catch (error) {
      clearInterval(timer);
      appendLog(`Error: ${error.message}`);
      $("#error-message").textContent = error.message;
      $("#error-message").classList.remove("hidden");
    } finally {
      analyzeButton.disabled = !selectedFile;
    }
  });

  async function checkApiStatus() {
    try {
      const health = await fetchJson("/api/v1/health");
      $("#api-status").textContent = health.status === "healthy" ? "API Healthy" : "API Unavailable";
    } catch (_) {
      $("#api-status").textContent = "API Unavailable";
    }
  }

  const initialView = location.hash.replace("#", "");
  showView(views[initialView] ? initialView : "overview");
  checkApiStatus();

  if (window.lucide) lucide.createIcons();
})();
