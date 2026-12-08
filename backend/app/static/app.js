(() => {
  const $ = (selector) => document.querySelector(selector);
  const $$ = (selector) => [...document.querySelectorAll(selector)];
  let distributionChart, trafficChart, modelChart;
  let datasetLoaded = false;
  let laboratoryLoaded = false;
  let datasetStatsCache = null;
  let datasetInfoCache = null;
  let modelInfoCache = null;
  let lessonRequestId = 0;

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

  function getDatasetStats() {
    if (!datasetStatsCache) {
      return fetchJson("/api/v1/dataset-stats").then((data) => {
        datasetStatsCache = data;
        return data;
      });
    }
    return Promise.resolve(datasetStatsCache);
  }

  function getDatasetInfo() {
    if (!datasetInfoCache) {
      return fetchJson("/api/v1/dataset-info").then((data) => {
        datasetInfoCache = data;
        return data;
      });
    }
    return Promise.resolve(datasetInfoCache);
  }

  function getModelInfo() {
    if (!modelInfoCache) {
      return fetchJson("/api/v1/model-info").then((data) => {
        modelInfoCache = data;
        return data;
      });
    }
    return Promise.resolve(modelInfoCache);
  }

  function node(tag, className = "", text = "") {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== "") element.textContent = String(text);
    return element;
  }

  function section(title, text, className = "") {
    const block = node("section", `learning-section ${className}`.trim());
    block.append(node("h3", "learning-subtitle", title), node("p", "learning-copy", text));
    return block;
  }

  function callout(title, text, tone = "indigo") {
    const block = node("aside", `learning-callout ${tone}`);
    block.append(node("strong", "", title), node("p", "", text));
    return block;
  }

  function list(items, className = "learning-list") {
    const result = node("ul", className);
    items.forEach((item) => {
      const entry = node("li");
      if (typeof item === "string") {
        entry.textContent = item;
      } else {
        entry.append(node("strong", "", item.name), document.createTextNode(` — ${item.reason}`));
      }
      result.append(entry);
    });
    return result;
  }

  function codeCard(label, code) {
    const card = node("section", "learning-code-card");
    const header = node("div", "learning-code-header");
    header.append(node("span", "", label));
    const copy = node("button", "copy-code", "Copy code");
    copy.type = "button";
    copy.dataset.copyCode = "true";
    header.append(copy);
    const pre = node("pre", "learning-code");
    pre.append(node("code", "", code));
    card.append(header, pre);
    return card;
  }

  function statPill(label, value) {
    const item = node("div", "learning-stat");
    item.append(node("span", "", label), node("strong", "", value));
    return item;
  }

  function percent(value, total) {
    return total > 0 ? `${((Number(value) / total) * 100).toFixed(2)}%` : "0.00%";
  }

  function featureMeaning(name, category) {
    const normalized = name.toLowerCase();
    if (name === "Destination Port") return "The numbered network service door the flow is talking to.";
    if (name === "Flow Duration") return "How long this measured conversation lasted; the source dataset defines the unit.";
    if (normalized.includes("iat")) return "A measurement of the time gaps between packets or flow events; the suffix says which summary is recorded.";
    if (normalized.includes("bytes/s")) return "How many bytes were recorded per second for this flow.";
    if (normalized.includes("packets/s")) return "How many packets were recorded per second for this direction or flow.";
    if (normalized.includes("packet length") || normalized.includes("segment size") || normalized.includes("length")) {
      return "A measurement of packet or header size; words such as mean, max, min, and std describe how it is summarized.";
    }
    if (normalized.includes("flag") || normalized.includes("psh") || normalized.includes("urg")) {
      return "A count of a TCP control flag seen in the flow. Flags are small markers used while network connections communicate.";
    }
    if (normalized.includes("active")) return "A summary of periods when packets were actively moving in the flow.";
    if (normalized.includes("idle")) return "A summary of quiet gaps when the flow had little or no packet activity.";
    if (normalized.includes("subflow")) return "A packet or byte total recorded for a sub-part of the larger flow.";
    if (normalized.includes("win_bytes")) return "The initial TCP window-size value recorded for this direction of the connection.";
    if (normalized.includes("bulk")) return "A measurement of grouped or repeated traffic in this direction; the suffix says whether it counts bytes, packets, or rate.";
    if (normalized.includes("header")) return "The number or size of bytes in packet headers for this direction.";
    if (normalized.includes("variance")) return "How spread out the measured packet sizes are.";
    if (normalized.includes("mean")) return "The average value of the named packet or flow measurement.";
    if (normalized.includes("std")) return "How much the named measurement typically varies around its average.";
    if (normalized.includes("max")) return "The largest recorded value for the named measurement.";
    if (normalized.includes("min")) return "The smallest recorded value for the named measurement.";
    if (normalized.startsWith("total ")) return "A total count or amount for the named traffic measurement.";
    return `A numeric traffic measurement grouped under ${category}. The exact name tells which direction or summary it describes.`;
  }

  function sampleTable(rows) {
    const wrapper = node("div", "learning-table-wrap");
    const table = node("table", "learning-table");
    const headers = ["Destination Port", "Flow Duration", "Fwd Packet Length Mean", "Flow Bytes/s", "Label"];
    const thead = node("thead");
    const headerRow = node("tr");
    headers.forEach((name) => headerRow.append(node("th", "", name)));
    thead.append(headerRow);
    const tbody = node("tbody");
    rows.forEach((row) => {
      const tr = node("tr");
      headers.forEach((name) => tr.append(node("td", "", row[name] ?? "Not included in this preview")));
      tbody.append(tr);
    });
    table.append(thead, tbody);
    wrapper.append(table);
    return wrapper;
  }

  function classDistributionList(stats) {
    const total = Number(stats.total_records);
    const entries = Object.entries(stats.class_distribution || {}).sort((a, b) => b[1] - a[1]);
    const largest = Math.max(1, ...entries.map(([, count]) => Number(count)));
    const chart = node("div", "learning-bars");
    entries.forEach(([label, count]) => {
      const row = node("div", "learning-bar-row");
      const header = node("div", "learning-bar-label");
      header.append(node("strong", "", label), node("span", "", `${Number(count).toLocaleString()} · ${percent(count, total)}`));
      const track = node("div", "learning-bar-track");
      const bar = node("span", "learning-bar-fill");
      bar.style.width = `${Math.max(Number(count) ? 2 : 0, (Number(count) / largest) * 100)}%`;
      bar.setAttribute("aria-label", `${label}: ${Number(count).toLocaleString()} records, ${percent(count, total)}`);
      track.append(bar);
      row.append(header, track);
      chart.append(row);
    });
    return chart;
  }

  function makeFeatureDictionary(metadata) {
    const wrapper = node("div", "feature-dictionary");
    const searchLabel = node("label", "learning-label", "Search all model inputs");
    const search = node("input", "learning-search");
    search.type = "search";
    search.placeholder = "Try “port”, “duration”, or “flag”";
    search.dataset.featureSearch = "true";
    search.setAttribute("aria-label", "Search the 77 model features");
    searchLabel.append(search);
    wrapper.append(searchLabel);
    (metadata.used_features || []).forEach((group) => {
      const groupPanel = node("section", "feature-group");
      groupPanel.dataset.featureGroup = "true";
      const heading = node("h4", "feature-group-title", `${group.category} · ${group.features.length}`);
      const grid = node("div", "feature-grid");
      group.features.forEach((name) => {
        const card = node("article", "feature-item");
        card.dataset.featureName = name.toLowerCase();
        card.append(node("strong", "", name), node("p", "", featureMeaning(name, group.category)));
        grid.append(card);
      });
      groupPanel.append(heading, grid);
      wrapper.append(groupPanel);
    });
    return wrapper;
  }

  function renderSampleRows(rows, query = "") {
    const body = $("#preview-body");
    body.replaceChildren();
    const terms = query.toLowerCase().trim();
    const visibleRows = rows
      .map((row, index) => ({ row, index }))
      .filter(({ row, index }) => !terms || [index + 1, ...Object.values(row)].some((value) => String(value).toLowerCase().includes(terms)));
    visibleRows.forEach(({ row, index }) => {
      const tr = node("tr");
      tr.append(node("td", "preview-row-number", `Example ${String(index + 1).padStart(2, "0")}`));
      ["Destination Port", "Flow Duration", "Fwd Packet Length Mean", "Flow Bytes/s"].forEach((name) => {
        tr.append(node("td", "", row[name] ?? "N/A"));
      });
      const labelCell = node("td");
      const label = String(row.Label ?? "N/A");
      labelCell.append(node("span", `table-label ${label === "BENIGN" ? "benign" : "attack"}`, label));
      tr.append(labelCell);
      body.append(tr);
    });
    $("#preview-result-count").textContent = `Showing ${visibleRows.length} of ${rows.length} examples`;
    $("#sample-search-clear").disabled = !terms;
    if (!visibleRows.length) {
      const tr = node("tr");
      const cell = node("td", "preview-empty", terms
        ? "No examples match that search. Try a port, label, or measurement value."
        : "No preview rows are available.");
      cell.colSpan = 6;
      tr.append(cell);
      body.append(tr);
    }
  }

  $("#sample-search")?.addEventListener("input", (event) => {
    if (datasetStatsCache) renderSampleRows(datasetStatsCache.first_rows || [], event.target.value);
  });
  $("#sample-search-clear")?.addEventListener("click", () => {
    $("#sample-search").value = "";
    $("#sample-search").focus();
    if (datasetStatsCache) renderSampleRows(datasetStatsCache.first_rows || []);
  });

  const datasetClassColors = ["#6366f1","#10b981","#ef4444","#06b6d4","#f59e0b","#ec4899","#8b5cf6","#14b8a6","#f97316","#64748b","#22d3ee","#a855f7","#84cc16","#fb7185","#38bdf8"];
  let distributionFilter = "all";
  const datasetCountLabelsPlugin = {
    id: "datasetCountLabels",
    afterDatasetsDraw(chart) {
      const { ctx, chartArea } = chart;
      const bars = chart.getDatasetMeta(0).data;
      const values = chart.data.datasets[0].data;
      const palette = chartPalette();
      ctx.save();
      ctx.font = "700 10px 'Plus Jakarta Sans', sans-serif";
      ctx.fillStyle = palette.text;
      bars.forEach((bar, index) => {
        const label = Number(values[index]).toLocaleString();
        const width = ctx.measureText(label).width;
        const atEdge = bar.x + width + 12 > chartArea.right;
        ctx.textAlign = atEdge ? "right" : "left";
        ctx.textBaseline = "middle";
        ctx.fillText(label, atEdge ? bar.x - 7 : bar.x + 8, bar.y);
      });
      ctx.restore();
    },
  };

  function renderDatasetDistribution(stats, filter = distributionFilter) {
    distributionFilter = filter;
    const allEntries = Object.entries(stats.class_distribution || {}).sort((a, b) => b[1] - a[1]);
    const total = Number(stats.total_records);
    const benignCount = Number(stats.class_distribution?.BENIGN || 0);
    const attackCount = total - benignCount;
    const attackEntries = allEntries.filter(([label]) => label !== "BENIGN");
    const entries = filter === "attacks" ? attackEntries : allEntries;
    const palette = chartPalette();

    $("#distribution-chart").setAttribute(
      "aria-label",
      `${filter === "attacks" ? "Attack-only" : "All-class"} horizontal bar chart with ${entries.length} labels from ${total.toLocaleString()} saved dataset rows; exact counts are printed beside each bar.`,
    );
    $("#distribution-totals").replaceChildren(
      statPill("BENIGN flows", benignCount.toLocaleString()),
      statPill("Attack flows", attackCount.toLocaleString()),
    );
    $("#all-class-count").textContent = `${allEntries.length} classes`;
    $("#attack-class-count").textContent = `${attackEntries.length} classes`;
    $("#distribution-caption").textContent = filter === "attacks"
      ? `Showing ${attackEntries.length} attack labels only. The bar lengths use each label's real row count; the tooltip also shows its share of the full ${total.toLocaleString()}-row sample.`
      : `All ${allEntries.length} traffic labels are included. BENIGN traffic is ${percent(benignCount, total)} of the sample, so switch to “Attack classes only” to compare the less common labels more easily.`;
    $("#distribution-footnote").textContent = filter === "attacks"
      ? `Attack-only view excludes ${benignCount.toLocaleString()} BENIGN flows to make attack classes easier to compare. Counts remain actual row counts; percentages in tooltips use all ${total.toLocaleString()} sample rows.`
      : "All traffic view includes BENIGN traffic. The longest bar is the most common label; exact row counts are printed beside each bar.";
    $$(".distribution-filter").forEach((button) => {
      const selected = button.dataset.distributionFilter === filter;
      button.classList.toggle("active", selected);
      button.setAttribute("aria-pressed", String(selected));
    });

    if (distributionChart) distributionChart.destroy();
    distributionChart = new Chart($("#distribution-chart"), {
      type: "bar",
      data: {
        labels: entries.map(([label]) => label),
        datasets: [{
          data: entries.map(([, value]) => Number(value)),
          backgroundColor: entries.map(([label], index) => label === "BENIGN" ? "#6366f1" : datasetClassColors[(index + 1) % datasetClassColors.length]),
          borderRadius: 6,
          borderSkipped: false,
          barThickness: 18,
          maxBarThickness: 22,
        }],
      },
      plugins: [datasetCountLabelsPlugin],
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 450 },
        layout: { padding: { right: 56 } },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (context) => {
                const count = Number(context.raw);
                return `${count.toLocaleString()} rows · ${percent(count, total)} of all traffic`;
              },
            },
          },
        },
        scales: {
          x: {
            beginAtZero: true,
            ticks: { color: palette.text, maxTicksLimit: 6, callback: (value) => Number(value).toLocaleString() },
            grid: { color: palette.grid },
            title: { display: true, text: "Number of flow records", color: palette.text, font: { family: "Plus Jakarta Sans", size: 11, weight: "600" } },
          },
          y: {
            ticks: { color: palette.text, autoSkip: false, font: { family: "Plus Jakarta Sans", size: 11 } },
            grid: { display: false },
          },
        },
      },
    });
  }

  $$(".distribution-filter").forEach((button) => {
    button.addEventListener("click", () => {
      if (datasetStatsCache) renderDatasetDistribution(datasetStatsCache, button.dataset.distributionFilter);
    });
  });

  async function loadDatasetExplorer() {
    if (datasetLoaded) return;
    try {
      const stats = await getDatasetStats();
      $("#dataset-records").textContent = Number(stats.total_records).toLocaleString();
      $("#dataset-features").textContent = Number(stats.total_features).toLocaleString();
      $("#dataset-classes").textContent = Number(stats.class_count).toLocaleString();
      $("#dataset-updated").textContent = `${Number(stats.full_dataset_records).toLocaleString()} original rows`;

      renderDatasetDistribution(stats);
      renderSampleRows(stats.first_rows || [], $("#sample-search")?.value || "");
      datasetLoaded = true;
    } catch (error) {
      $("#dataset-updated").textContent = error.message;
    }
  }

  const learningDialog = $("#learning-dialog");
  const learningContent = $("#learning-content");
  const lessonTitles = {
    challenge: ["Platform Overview · The Challenge", "Why network traffic needs careful inspection"],
    models: ["System Architecture · Model Engines", "Two models examine the same kind of traffic"],
    "raw-csv": ["Architecture · Step 1", "What is inside a network CSV?"],
    preprocessing: ["Architecture · Step 2", "Clean and prepare the measurements"],
    xgboost: ["Architecture · Step 3", "How the XGBoost engine learns"],
    shap: ["Architecture · Step 4", "How SHAP helps explain a model"],
    flask: ["Architecture · Step 5", "How Flask connects the model to this page"],
    dataset: ["Dataset Explorer", "Meet the data and its features"],
    cli: ["Behind the scenes", "The real data and model workflow"],
    "random-forest": ["Model Laboratory · Random Forest", "A committee of decision trees"],
    "xgboost-model": ["Model Laboratory · XGBoost", "A sequence of trees that learns from errors"],
    metrics: ["Model Laboratory · Metrics", "What do these scores tell us?"],
  };

  function addFeatureMetadata(container, metadata) {
    const droppedTitle = node("h3", "learning-subtitle mt-6", `${(metadata.dropped_features || []).length} columns left out before training`);
    container.append(droppedTitle);
    container.append(list(metadata.dropped_features || []));
  }

  function explainModelMetrics(container, modelInfo, modelName) {
    const row = (modelInfo.final_metrics || []).find((item) => item.Model === modelName);
    if (!row) {
      container.append(callout("Metrics unavailable", `The saved report does not include ${modelName}.`, "amber"));
      return;
    }

    const scores = node("div", "learning-stats-grid");
    [
      ["Accuracy", Number(row.Accuracy)],
      ["Precision", Number(row.Precision)],
      ["Recall", Number(row.Recall)],
      ["Macro F1", Number(row["Macro F1"])],
      ["Weighted F1", Number(row["Weighted F1"])],
    ].forEach(([name, value]) => scores.append(statPill(name, `${(value * 100).toFixed(2)}%`)));
    container.append(node("h3", "learning-subtitle", `${modelName} · measured evaluation results`), scores);
    container.append(list([
      "Accuracy: the share of all test flows assigned the correct label.",
      "Precision: when the model predicts a particular class, how often that prediction is correct (averaged equally across classes in this report).",
      "Recall: how many real examples of each class the model finds (averaged across classes here).",
      "Macro F1: combines precision and recall for each class, then gives every class equal weight.",
      "Weighted F1: combines the class scores while giving larger test classes more influence.",
    ]));
    container.append(callout(
      "Why Accuracy can look higher than Macro F1",
      "BENIGN flows are much more common than several attack types. Accuracy is dominated by common rows, while Macro F1 gives rare classes the same importance as common ones.",
      "amber",
    ));
    const rareClasses = (modelInfo.class_wise_metrics || [])
        .filter((item) => item.Model === modelName)
        .filter((item) => Number(item.Support) <= 25)
        .sort((a, b) => Number(a.Support) - Number(b.Support));
    if (rareClasses.length) {
      container.append(section(`Rare classes in the saved ${modelName} test report`, "These are actual test-row supports in the checked-in class-wise report:"));
      container.append(list(rareClasses.map((item) => ({
        name: item.Class,
        reason: `${Number(item.Support).toLocaleString()} test examples; F1 ${(Number(item["F1-score"]) * 100).toFixed(1)}%.${Number(item.Support) === 0 ? " No true examples of this class were present in the test split." : ""}`,
      }))));
      container.append(callout("Read zero support carefully", "A test class with zero true examples cannot measure how well the model detects that class. A zero score for that class is not evidence that the model missed a test example.", "amber"));
    }
  }

  async function renderLesson(key, content) {
    if (key === "challenge") {
      const [stats, modelInfo] = await Promise.all([getDatasetStats(), getModelInfo()]);
      const benignCount = Number(stats.class_distribution?.BENIGN || 0);
      content.append(
        section("Networks create a huge stream of measurements", "A firewall often checks rules or known signatures. This project explores a different tool: machine-learning models look at numeric summaries of network flows and assign one of the dataset's known traffic labels."),
        callout("A prediction is a clue, not proof", "The model chooses among 15 labels learned from CIC-IDS2017. It does not guarantee that an unfamiliar future attack will be recognized, and an analyst should validate important alerts.", "amber"),
        section("Why the data balance matters", `The saved ${Number(stats.total_records).toLocaleString()}-row training sample contains ${benignCount.toLocaleString()} BENIGN flows (${percent(benignCount, Number(stats.total_records))}). Rare attack examples are much fewer, so this project compares both Random Forest and XGBoost using per-class results as well as overall accuracy.`),
      );
      ["Random Forest", "XGBoost"].forEach((name) => explainModelMetrics(content, modelInfo, name));
      return;
    }

    if (key === "models") {
      const modelInfo = await getModelInfo();
      const classCount = new Set((modelInfo.class_wise_metrics || []).map((row) => row.Class)).size;
      content.append(
        section("The same prepared measurements go to either model", `This platform has two trained model pipelines. Both use the same ${classCount}-class label set and the same 77 numeric input features, but they learn patterns differently.`),
        section("Random Forest · a committee of trees", "Many independent decision trees inspect the flow and vote on a label. The combined vote can be less sensitive to one tree's unusual decision."),
        codeCard("Random Forest settings from the training pipeline", `rf_params = {\n    "n_estimators": 100,\n    "max_depth": None,\n    "max_features": "sqrt",\n    "class_weight": "balanced",\n    "random_state": 42,\n    "n_jobs": -1,\n}\nrandom_forest = RandomForestClassifier(**rf_params)`),
        section("XGBoost · trees improve the ensemble in sequence", "XGBoost builds a sequence of small decision trees. Each new tree is trained to improve the ensemble's remaining errors; it is not the same voting process as Random Forest."),
        codeCard("XGBoost settings from the training pipeline", `xgb_params = {\n    "n_estimators": 100,\n    "max_depth": 6,\n    "learning_rate": 0.1,\n    "subsample": 0.8,\n    "colsample_bytree": 0.8,\n    "objective": "multi:softprob",\n    "num_class": ${classCount},\n    "eval_metric": "mlogloss",\n    "tree_method": "hist",\n    "random_state": 42,\n    "n_jobs": -1,\n}\nxgboost = XGBClassifier(**xgb_params)`),
        callout("Choose one model or compare two separate runs", "Normal inference uses the model you select; it does not combine the models into one ensemble. In Traffic Analysis, turn on “Compare both models” to send the same CSV through each saved pipeline separately. The comparison shows predicted label counts; it cannot measure accuracy without verified labels.", "emerald"),
      );
      ["Random Forest", "XGBoost"].forEach((name) => explainModelMetrics(content, modelInfo, name));
      return;
    }

    if (key === "raw-csv") {
      const stats = await getDatasetStats();
      content.append(
        section("Think of a row as one recorded conversation", `A network flow is a summary of traffic between endpoints. Each row has numeric measurements such as packet sizes, timing, and port. The labeled training data has ${Number(stats.total_features).toLocaleString()} model input features plus a Label that says what kind of traffic it was.`),
        node("div", "learning-stats-grid", ""),
      );
      const pills = content.querySelector(".learning-stats-grid");
      pills.append(statPill("Original labeled rows", Number(stats.full_dataset_records).toLocaleString()));
      pills.append(statPill("Training sample", Number(stats.total_records).toLocaleString()));
      pills.append(statPill("Model features", Number(stats.total_features).toLocaleString()));
      content.append(section("A real preview from the checked-in statistics", "These are the first five saved sample rows. This compact preview contains selected columns, not every one of the 77 model inputs."));
      content.append(sampleTable(stats.first_rows || []));
      content.append(codeCard("A CSV shape (real column names; row values shown above)", "Destination Port,Flow Duration,Fwd Packet Length Mean,Flow Bytes/s,Label"));
      return;
    }

    if (key === "preprocessing") {
      const metadata = await getDatasetInfo();
      content.append(
        section("Why prepare the data first?", "The saved model was trained on numeric traffic measurements. Preparation handles impossible infinite values, fills missing measurements, and scales columns so values with very different sizes are easier to work with."),
        callout("Data leakage, in simple words", "Imagine giving a student the answer key instead of the questions. IP addresses, timestamps, and unique flow IDs can reveal identities or collection timing rather than reusable traffic behavior. Removing them helps the model learn the traffic measurements instead.", "amber"),
        list(metadata.dropped_features || []),
        codeCard("Preprocessing steps from the training pipeline", `frame[feature_columns] = frame[feature_columns].replace([np.inf, -np.inf], np.nan)\n\nnumerical_pipeline = Pipeline(steps=[\n    ("imputer", SimpleImputer(strategy="median")),\n    ("scaler", StandardScaler()),\n])\npreprocessor = ColumnTransformer(\n    transformers=[("numerical", numerical_pipeline, feature_columns)],\n    remainder="drop",\n)`),
        callout("Median means the middle value", "For each feature, the imputer fills a missing number with that feature's median from the training data. StandardScaler then centers and rescales the numeric columns.", "emerald"),
      );
      return;
    }

    if (key === "xgboost" || key === "xgboost-model") {
      const metrics = await getModelInfo();
      const classCount = new Set((metrics.class_wise_metrics || []).map((row) => row.Class)).size;
      content.append(
        section("A careful tree-building sequence", "XGBoost combines decision trees. Later trees learn patterns that help correct earlier errors. Think of a relay where each runner uses what the previous runners learned—but the actual process is mathematical optimization, not people voting."),
        codeCard("Project XGBoost settings and balanced training", `xgb_params = {\n    "n_estimators": 100,\n    "max_depth": 6,\n    "learning_rate": 0.1,\n    "subsample": 0.8,\n    "colsample_bytree": 0.8,\n    "objective": "multi:softprob",\n    "num_class": class_count,\n    "eval_metric": "mlogloss",\n    "tree_method": "hist",\n    "random_state": 42,\n    "n_jobs": -1,\n}\n\nsample_weights = compute_sample_weight(class_weight="balanced", y=y_train)\nmodel.fit(x_train, y_train, classifier__sample_weight=sample_weights)`),
        list([
          "100 trees are added during training; each tree can have at most 6 levels.",
          "Learning rate 0.1 makes each update smaller and more gradual.",
          "Each tree uses a random 80% sample of rows and 80% of features (subsample and colsample_bytree).",
          `multi:softprob produces scores for the ${classCount} traffic classes.`,
          "mlogloss measures multiclass probability error during training; hist builds trees with histogram-based splits.",
          "random_state=42 makes randomized choices repeatable; n_jobs=-1 allows parallel work across available cores.",
          "Balanced sample weights give under-represented training classes more influence.",
        ]),
      );
      explainModelMetrics(content, metrics, "XGBoost");
      content.append(codeCard("The trained pipeline predicts test rows; the API uses class probabilities", `predictions = model.predict(x_test)\n\n# API inference uses the fitted preprocessor and classifier:\nfeatures = model.named_steps["preprocessor"].transform(feature_chunk)\nprobabilities = model.named_steps["classifier"].predict_proba(features)`));
      content.append(section("Which model does the dashboard use?", "XGBoost is selected by default in Traffic Analysis. The model dropdown lets you choose Random Forest instead; Flask uses that selection for this uploaded file."));
      content.append(codeCard("The API's model selection default", `model_type = request.form.get("model_type", "xgboost").strip().lower()\n\nmodel_keys = {\n    "xgboost": ("nids_model_state", "XGBoost"),\n    "random_forest": ("nids_random_forest_state", "Random Forest"),\n}`));
      return;
    }

    if (key === "random-forest") {
      const metrics = await getModelInfo();
      content.append(
        section("A committee of decision trees", "A decision tree asks a sequence of questions about a flow. Random Forest trains many trees and combines their votes. A single unusual tree is less likely to decide the result by itself."),
        codeCard("Random Forest settings from the project", `rf_params = {\n    "n_estimators": 100,\n    "max_depth": None,\n    "max_features": "sqrt",\n    "min_samples_split": 2,\n    "min_samples_leaf": 1,\n    "class_weight": "balanced",\n    "random_state": 42,\n    "n_jobs": -1,\n}\nmodel = RandomForestClassifier(**rf_params)`),
        list([
          "100 trees contribute to the committee's prediction.",
          "sqrt means each split considers a randomly selected square-root-sized group of features.",
          "No maximum depth is imposed by this setting; splits stop under the estimator's other rules.",
          "A branch needs at least 2 samples to split, and a final leaf needs at least 1 sample.",
          "Balanced class weights give rare training labels more weight.",
          "random_state=42 makes randomized choices repeatable; n_jobs=-1 allows parallel work across available cores.",
        ]),
      );
      explainModelMetrics(content, metrics, "Random Forest");
      content.append(section("Try it in the dashboard", "Open Traffic Analysis and choose Random Forest from the model selector. The same validated CSV format is sent to Flask, which then runs this saved model pipeline."));
      return;
    }

    if (key === "metrics") {
      const metrics = await getModelInfo();
      content.append(
        section("The report measures different kinds of correctness", "These scores come from the saved model evaluation report. They describe the recorded test split, not a guarantee about future network traffic."),
        callout("Model selection used Macro F1 first", "The training code compares the pair (Macro F1, Accuracy). XGBoost is saved as the best model because it has the higher Macro F1 in this report; accuracy breaks a tie.", "indigo"),
      );
      ["XGBoost", "Random Forest"].forEach((name) => explainModelMetrics(content, metrics, name));
      return;
    }

    if (key === "shap") {
      content.append(
        section("Why explain a prediction?", "A model can produce a label without making its reasoning easy to see. SHAP is a method for estimating how each input feature contributes to a model output, so a person can inspect the evidence."),
        callout("Two different questions", "Global importance asks which features mattered on average across a sample. A single-flow explanation asks which features mattered for one specific row and one selected class.", "indigo"),
        codeCard("SHAP code used in this repository", `explainer = shap.TreeExplainer(classifier)\nexplanation = explainer(transformed)\nvalues = normalize_shap_values(explanation.values, len(class_names))`),
        list([
          "The explain_model.py workflow draws a reproducible 500-row sample from the stratified 20% test split.",
          "The generate_shap.py workflow samples 500 rows from the DDoS source CSV.",
          "Both workflows transform the selected feature rows with the saved preprocessor before passing them to TreeExplainer.",
          "The summary plot averages absolute contributions across sampled rows and class outputs.",
        ]),
        callout("This saved explanation is for XGBoost", "The current global plot and TreeExplainer workflow use the XGBoost classifier. Random Forest is available elsewhere in the dashboard for classification and class-level evaluation, but a Random Forest SHAP plot is not included here.", "indigo"),
        callout("Important: SHAP values are not probability percentages", "This TreeExplainer is initialized with the XGBoost classifier's default raw output. Contributions explain class output margins. A value is not a direct percentage-point change in attack probability.", "amber"),
      );
      const imageFigure = node("figure", "learning-image-figure");
      const image = node("img", "learning-shap-image");
      image.src = "/api/v1/shap-summary";
      image.alt = "Saved global SHAP feature-importance bar plot";
      const caption = node("figcaption", "", "Saved global plot from the project's SHAP analysis; it summarizes a sampled dataset, not the current upload.");
      imageFigure.append(image, caption);
      content.append(imageFigure);
      return;
    }

    if (key === "flask") {
      const metadata = await getDatasetInfo();
      const featureCount = (metadata.used_features || []).reduce((count, group) => count + group.features.length, 0);
      content.append(
        section("The browser and Flask take turns", `The browser sends the selected CSV and model choice to Flask. Flask checks the file, removes label and known leakage columns, validates the ${featureCount} model features, runs the saved preprocessing/model pipeline in chunks, and returns JSON for the page to display.`),
        node("ol", "learning-flow-list", ""),
        codeCard("Request fields accepted by /api/v1/analyze", `POST /api/v1/analyze\nmultipart form fields:\n  file: <CSV file>\n  model_type: "xgboost" | "random_forest"`),
        callout("Response shape (placeholders, not a real analysis result)", "The angle-bracket values below describe fields only. Actual row counts, labels, probabilities, and logs come from each successful API response.", "amber"),
        codeCard("Response fields returned by Flask", `{\n  "row_count": "<number of uploaded rows>",\n  "counts": { "<label>": "<predicted row count>" },\n  "top_suspicious_flows": [\n    { "row_index": "<row>", "predicted_label": "<label>",\n      "confidence": "<model score>", "suspicious_score": "<score>",\n      "destination_port": "<number or null>", "flow_duration": "<number or null>" }\n  ],\n  "model_name": "<XGBoost or Random Forest>",\n  "logs": ["<messages returned after processing>"]\n}`),
      );
      const flow = content.querySelector(".learning-flow-list");
      ["Browser submits CSV + model choice", "Flask validates and arranges the feature columns", "The saved pipeline predicts rows in chunks of up to 25,000", "Flask returns counts, suspicious-flow summaries, and logs as JSON", "JavaScript draws the result cards and chart"].forEach((text) => flow.append(node("li", "", text)));
      return;
    }

    if (key === "dataset") {
      const [stats, metadata] = await Promise.all([getDatasetStats(), getDatasetInfo()]);
      const actualFeatures = (metadata.used_features || []).reduce((count, group) => count + group.features.length, 0);
      content.append(section("What is in this dataset?", "CIC-IDS2017 is a collection of labeled network-flow records. The project keeps a reproducible, stratified sample for model training so each class can be represented according to its observed frequency."));
      const statsGrid = node("div", "learning-stats-grid");
      statsGrid.append(statPill("Original records", Number(stats.full_dataset_records).toLocaleString()));
      statsGrid.append(statPill("Stratified sample", Number(stats.total_records).toLocaleString()));
      statsGrid.append(statPill("Model features", String(actualFeatures)));
      statsGrid.append(statPill("Traffic classes", Number(stats.class_count).toLocaleString()));
      content.append(statsGrid);
      content.append(callout("Training and test split", "The sampled rows are split with stratification: 80% for training and 20% for testing, using random_state=42. For this 500,000-row sample that is 400,000 training rows and 100,000 test rows.", "emerald"));
      content.append(section("Class balance: every class is shown", "Bars compare class counts with the largest class. The exact record count and percentage are printed beside every class, including the very small classes."));
      content.append(classDistributionList(stats));
      content.append(section("First five saved sample rows", "Searches and table values are limited to the five rows and selected columns included in dataset_stats.json."));
      const searchLabel = node("label", "learning-label", "Find text in these five rows");
      const sampleSearch = node("input", "learning-search");
      sampleSearch.type = "search";
      sampleSearch.placeholder = "Search label, port, or value";
      sampleSearch.dataset.sampleSearch = "true";
      sampleSearch.id = "learning-sample-search";
      searchLabel.htmlFor = sampleSearch.id;
      const sampleWrap = node("div", "learning-sample-preview");
      sampleWrap.append(searchLabel, sampleSearch, sampleTable(stats.first_rows || []));
      content.append(sampleWrap);
      content.append(section("Plain-language guide to the exact model inputs", "Descriptions are learning aids based on the feature names; check the CIC-IDS2017 documentation when you need authoritative protocol definitions."));
      content.append(makeFeatureDictionary(metadata));
      addFeatureMetadata(content, metadata);
      return;
    }

    if (key === "cli") {
      const stats = await getDatasetStats();
      const commands = [
        ["Generate saved dataset statistics", "python ml/src/evaluation/generate_dataset_stats.py"],
        ["Train and evaluate the models", "python ml/src/models/train_baseline.py"],
        ["Export saved evaluation tables", "python ml/src/evaluation/export_report_tables.py"],
        ["Create sampled SHAP explanations", "python ml/src/evaluation/explain_model.py"],
        ["Generate SHAP plots for a DDoS source sample", "python ml/src/evaluation/generate_shap.py"],
      ];
      content.append(
        section("These commands are real project scripts", "Run them from the repository root in an environment with the project's Python dependencies and data files. The dashboard does not run these commands."),
        list(commands.map(([name, command]) => ({ name, reason: command }))),
        codeCard("Terminal commands · run from the repository root", commands.map(([, command]) => command).join("\n")),
        callout("Training can take significant resources", `The training script reads the CIC-IDS2017 files and trains two models on a ${Number(stats.total_records).toLocaleString()}-row sample. SHAP commands need the saved model and matching source data.`, "amber"),
      );
      return;
    }

    content.append(section("Learning topic unavailable", "Choose another Learn more button to explore the system."));
  }

  async function openLesson(key) {
    const title = lessonTitles[key];
    if (!title || !learningDialog) return;
    const requestId = ++lessonRequestId;
    $("#learning-kicker").textContent = title[0];
    $("#learning-title").textContent = title[1];
    $("#learning-intro").textContent = "A plain-language guide, with verified project details and code.";
    learningContent.replaceChildren(node("p", "learning-loading", "Loading verified project data…"));
    document.body.classList.add("dialog-open");
    $(".learning-panel").scrollTop = 0;
    if (!learningDialog.open) learningDialog.showModal();
    $("#learning-close").focus();
    try {
      const lessonBody = node("div", "learning-content-inner");
      await renderLesson(key, lessonBody);
      if (requestId === lessonRequestId) learningContent.replaceChildren(lessonBody);
    } catch (error) {
      if (requestId === lessonRequestId) {
        learningContent.replaceChildren(callout("Could not load this explanation", error.message, "amber"));
      }
    }
    if (requestId === lessonRequestId) {
      if (window.lucide) lucide.createIcons();
      $(".learning-panel").scrollTop = 0;
    }
  }

  $$("[data-lesson]").forEach((button) => {
    button.addEventListener("click", () => openLesson(button.dataset.lesson));
  });
  $$("[data-card-lesson]").forEach((card) => {
    card.addEventListener("click", () => openLesson(card.dataset.cardLesson));
    card.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      openLesson(card.dataset.cardLesson);
    });
  });
  $("#learning-close")?.addEventListener("click", () => learningDialog.close());
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && learningDialog?.open) {
      event.preventDefault();
      learningDialog.close();
    }
  });
  learningDialog?.addEventListener("click", (event) => {
    if (event.target === learningDialog) learningDialog.close();
  });
  learningDialog?.addEventListener("close", () => {
    lessonRequestId += 1;
    document.body.classList.remove("dialog-open");
  });
  learningContent?.addEventListener("input", (event) => {
    if (event.target.matches("[data-feature-search]")) {
      const query = event.target.value.toLowerCase().trim();
      learningContent.querySelectorAll("[data-feature-name]").forEach((feature) => {
        feature.hidden = !feature.dataset.featureName.includes(query);
      });
      learningContent.querySelectorAll("[data-feature-group]").forEach((group) => {
        group.hidden = !group.querySelector("[data-feature-name]:not([hidden])");
      });
    }
    if (event.target.matches("[data-sample-search]")) {
      const query = event.target.value.toLowerCase().trim();
      learningContent.querySelectorAll(".learning-table tbody tr").forEach((row) => {
        row.hidden = !row.textContent.toLowerCase().includes(query);
      });
    }
  });
  learningContent?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-copy-code]");
    if (!button) return;
    const code = button.closest(".learning-code-card")?.querySelector("code")?.textContent || "";
    try {
      await navigator.clipboard.writeText(code);
      button.textContent = "Copied";
    } catch (error) {
      button.textContent = "Copy unavailable";
      button.title = "Your browser did not allow clipboard access.";
    }
  });

  let modelMetricCache = null;

  function formatAccuracy(value) {
    const truncated = Math.trunc(Number(value) * 10000) / 100;
    return `${truncated.toFixed(2)}%`;
  }

  async function engineSummary(modelType) {
    try {
      if (!modelMetricCache) modelMetricCache = await getModelInfo();
      const desiredName = modelType === "random_forest" ? "Random Forest" : "XGBoost";
      const row = (modelMetricCache.final_metrics || []).find((item) => item.Model === desiredName);
      if (!row) throw new Error("Model metric not found");
      if (modelSelect?.value === modelType) {
        $("#selected-engine-label").textContent = `Model: ${row.Model}`;
        $("#selected-engine-accuracy").textContent = `(${formatAccuracy(row.Accuracy)} Acc)`;
        const summary = $("#engine-summary");
        summary.replaceChildren();
        [
          ["Model", row.Model],
          ["Accuracy", formatAccuracy(row.Accuracy)],
          ["Macro F1", `${(Number(row["Macro F1"]) * 100).toFixed(2)}%`],
          ["Classes", modelMetricCache.class_wise_metrics ? String(new Set(modelMetricCache.class_wise_metrics.map((item) => item.Class)).size) : "N/A"],
        ].forEach(([label, value]) => {
          const item = node("div", "engine-row");
          item.append(node("span", "", label), node("strong", "", value));
          summary.append(item);
        });
      }
    } catch (error) {
      if (modelSelect?.value === modelType) {
        $("#selected-engine-accuracy").textContent = "Metrics unavailable";
        const item = node("div", "engine-row");
        item.append(node("span", "", "Status"), node("strong", "", error.message));
        $("#engine-summary").replaceChildren(item);
      }
    }
  }

  async function loadLaboratory() {
    if (laboratoryLoaded) return;
    try {
      const payload = await getModelInfo();
      modelMetricCache = payload;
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
        const tr = node("tr");
        const model = node("td");
        model.append(node("strong", "", row.Model));
        tr.append(model);
        [row.Accuracy, row.Precision, row.Recall].forEach((value) => tr.append(node("td", "", `${(Number(value) * 100).toFixed(2)}%`)));
        const macro = node("td");
        macro.append(node("span", "metric-badge", `${(Number(row["Macro F1"]) * 100).toFixed(2)}%`));
        tr.append(macro);
        body.append(tr);
      });

      renderClassReport("XGBoost");
      laboratoryLoaded = true;
    } catch (error) {
      const row = node("tr");
      const cell = node("td", "", error.message);
      cell.colSpan = 5;
      row.append(cell);
      $("#model-metrics-body").replaceChildren(row);
    }

    function renderClassReport(modelName) {
      const grid = $("#class-metrics-grid");
      const rows = (modelMetricCache?.class_wise_metrics || [])
        .filter((row) => row.Model === modelName);
      $("#class-report-model-name").textContent = modelName;
      grid.setAttribute("aria-labelledby", modelName === "XGBoost" ? "class-tab-xgboost" : "class-tab-random-forest");
      $$(".model-tab").forEach((tab) => {
        const selected = tab.dataset.classModel === modelName;
        tab.classList.toggle("active", selected);
        tab.setAttribute("aria-selected", String(selected));
        tab.tabIndex = selected ? 0 : -1;
      });
      grid.replaceChildren();
      if (!rows.length) {
        grid.append(node("p", "class-report-empty", `${modelName} class-level results are not available in the saved evaluation report yet.`));
        return;
      }
      rows.forEach((row) => {
        const card = node("article", "class-card");
        const heading = node("div");
        heading.append(node("strong", "", row.Class), node("small", "", `${Number(row.Support).toLocaleString()} test rows`));
        const scores = node("div", "class-scores");
        [["Precision", row.Precision], ["Recall", row.Recall], ["F1", row["F1-score"]]].forEach(([label, value]) => {
          const score = node("span", "", label);
          score.append(node("strong", "", `${(Number(value) * 100).toFixed(1)}%`));
          scores.append(score);
        });
        card.append(heading, scores);
        grid.append(card);
      });
    }

    $$(".model-tab").forEach((tab) => {
      tab.addEventListener("click", () => renderClassReport(tab.dataset.classModel));
      tab.addEventListener("keydown", (event) => {
        if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
        event.preventDefault();
        const nextName = tab.dataset.classModel === "XGBoost" ? "Random Forest" : "XGBoost";
        renderClassReport(nextName);
        $(`[data-class-model="${nextName}"]`).focus();
      });
    });

    $("#evaluation-report-card")?.addEventListener("click", (event) => {
      if (event.target.closest("button")) return;
      openLesson("metrics");
    });
    $("#evaluation-report-card")?.addEventListener("keydown", (event) => {
      if ((event.key === "Enter" || event.key === " ") && !event.target.closest("button")) {
        event.preventDefault();
        openLesson("metrics");
      }
    });

    const trainingSteps = $$(".training-step");
    let trainingRunning = false;
    $("#training-play")?.addEventListener("click", async (event) => {
      if (trainingRunning) return;
      trainingRunning = true;
      const button = event.currentTarget;
      button.disabled = true;
      button.querySelector("span").textContent = "Playing walkthrough…";
      trainingSteps.forEach((step) => step.classList.remove("active", "complete"));
      const stageNames = [
        "A stratified sample keeps the observed class proportions in view.",
        "The held-out test split is kept separate from model fitting.",
        "The fitted preprocessing pipeline fills missing values and scales numeric inputs.",
        "Both saved classifiers learn from the training partition.",
        "The experiment compares Macro F1 first, then accuracy.",
      ];
      const pause = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 1000;
      for (let index = 0; index < trainingSteps.length; index += 1) {
        trainingSteps[index].classList.add("active");
        $("#training-status").textContent = stageNames[index];
        if (pause) await new Promise((resolve) => window.setTimeout(resolve, pause));
        trainingSteps[index].classList.remove("active");
        trainingSteps[index].classList.add("complete");
      }
      $("#training-status").textContent = "Walkthrough complete. No model was retrained.";
      button.querySelector("span").textContent = "Replay training walkthrough";
      button.disabled = false;
      trainingRunning = false;
    });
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

  const classColors = ["#6366f1","#10b981","#ef4444","#06b6d4","#f59e0b","#ec4899","#8b5cf6","#14b8a6","#f97316","#64748b","#22d3ee","#a855f7","#84cc16","#fb7185","#38bdf8"];

  function renderTrafficChart(counts) {
    const entries = Object.entries(counts).filter(([, value]) => Number(value) > 0);
    const palette = chartPalette();
    if (trafficChart) trafficChart.destroy();
    trafficChart = new Chart($("#traffic-chart"), {
      type: "bar",
      data: {
        labels: entries.map(([label]) => label),
        datasets: [{
          label: "Predicted rows",
          data: entries.map(([, value]) => Number(value)),
          backgroundColor: entries.map((_, index) => classColors[index % classColors.length]),
          borderRadius: 6,
        }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: (context) => `${Number(context.raw).toLocaleString()} rows` } } },
        scales: {
          x: { beginAtZero: true, ticks: { color: palette.text, callback: (value) => Number(value).toLocaleString() }, grid: { color: palette.grid } },
          y: { ticks: { color: palette.text, autoSkip: false }, grid: { display: false } },
        },
      },
    });
  }

  function renderDistribution(counts, total) {
    const body = $("#distribution-body");
    body.replaceChildren();
    Object.entries(counts).forEach(([label, count]) => {
      const tr = node("tr");
      const labelCell = node("td");
      labelCell.append(node("span", `table-label ${label === "BENIGN" ? "benign" : "attack"}`, label));
      tr.append(labelCell, node("td", "", Number(count).toLocaleString()), node("td", "", percent(count, total)));
      body.append(tr);
    });
    const benign = Number(counts.BENIGN || 0);
    $("#benign-share").textContent = `${percent(benign, total)} of all rows`;
    $("#attack-share").textContent = `${percent(total - benign, total)} of all rows`;
  }

  function renderFlows(flows) {
    const body = $("#flows-body");
    body.replaceChildren();
    $("#flows-empty").classList.toggle("hidden", flows.length > 0);
    flows.slice(0,5).forEach((flow) => {
      const attack = flow.predicted_label !== "BENIGN";
      const tr = node("tr");
      tr.append(node("td", "", (Number(flow.row_index) + 1).toLocaleString()));
      tr.append(node("td", "", flow.destination_port ?? "N/A"));
      tr.append(node("td", "", flow.flow_duration == null ? "N/A" : Number(flow.flow_duration).toLocaleString()));
      const label = node("td");
      label.append(node("span", `table-label ${attack ? "attack" : "benign"}`, flow.predicted_label));
      tr.append(
        label,
        node("td", "", `${(Number(flow.confidence) * 100).toFixed(1)}%`),
        node("td", "", `${(Number(flow.suspicious_score) * 100).toFixed(1)}%`),
      );
      body.append(tr);
    });
  }

  function renderProcessing(processing, total, modelName) {
    const columns = processing || {};
    const received = columns.columns_received || [];
    const used = columns.features_used || [];
    const excluded = columns.columns_excluded || [];
    const chunkSize = Number(columns.chunk_size) || 0;
    const chunkCount = chunkSize ? Math.ceil(total / chunkSize) : 1;
    $("#processing-summary").textContent =
      `Flask received ${received.length} CSV columns, selected ${used.length} trained features, and classified ${total.toLocaleString()} rows using ${modelName}.`;

    const flow = $("#processing-flow");
    flow.replaceChildren();
    [
      ["CSV columns received", `${received.length} columns`],
      ["Non-model columns removed", excluded.length ? excluded.join(", ") : "None present"],
      ["Trained features selected", `${used.length} numeric features in the model's saved order`],
      ["Data prepared", "Infinite values become missing; median imputation fills gaps, then StandardScaler scales features"],
      ["Rows sent through pipeline", `${chunkCount} chunk${chunkCount === 1 ? "" : "s"} · maximum ${chunkSize.toLocaleString()} rows per chunk`],
      ["Prediction returned", `${total.toLocaleString()} class labels · ${modelName}`],
    ].forEach(([title, detail], index) => {
      const step = node("div", "processing-step");
      step.append(node("span", "processing-step-number", String(index + 1).padStart(2, "0")), node("strong", "", title), node("small", "", detail));
      flow.append(step);
    });

    const details = $("#processing-columns");
    details.classList.add("processing-columns");
    details.replaceChildren();
    [
      ["Columns found in your CSV", received],
      ["Features used by the model", used],
      ["Columns excluded from inference", excluded],
    ].forEach(([title, values]) => {
      const group = node("section", "processing-column-group");
      group.append(node("h4", "", `${title} (${values.length})`));
      const list = node("div", "processing-column-list");
      values.forEach((value) => list.append(node("span", "processing-column-chip", value)));
      group.append(list);
      details.append(group);
    });
  }

  const historyKey = "nids-classification-history-v1";

  function readHistory() {
    try {
      const raw = localStorage.getItem(historyKey);
      const entries = raw ? JSON.parse(raw) : [];
      if (!Array.isArray(entries)) throw new Error("Saved history is not a list.");
      return entries;
    } catch (error) {
      $("#history-status").textContent = `Could not read browser-local history: ${error.message}`;
      return [];
    }
  }

  function renderHistory() {
    const container = $("#classification-history");
    const entries = readHistory();
    container.replaceChildren();
    if (!entries.length) {
      container.append(node("p", "history-empty", "No classifications saved in this browser yet."));
      return;
    }
    entries.forEach((entry) => {
      const item = node("article", "history-entry");
      const date = new Date(entry.timestamp);
      const time = Number.isNaN(date.getTime()) ? "Unknown date" : date.toLocaleString();
      const results = entry.results && typeof entry.results === "object" ? Object.entries(entry.results) : [];
      const modelNames = results.length
        ? results.map(([name]) => name).join(" + ")
        : Array.isArray(entry.models) ? entry.models.join(" + ") : String(entry.model || "Unknown model");
      item.append(node("strong", "", `${Number(entry.row_count).toLocaleString()} row${Number(entry.row_count) === 1 ? "" : "s"}`));
      item.append(node("small", "", `${time} · ${modelNames}`));
      if (results.length) {
        results.forEach(([name, result]) => {
          item.append(node("span", "", `${name}: ${Number(result.benign_count).toLocaleString()} BENIGN · ${Number(result.attack_count).toLocaleString()} predicted non-BENIGN`));
        });
      } else {
        item.append(node("span", "", `${Number(entry.attack_count || 0).toLocaleString()} predicted non-BENIGN`));
      }
      container.append(item);
    });
  }

  function saveHistory(payloads) {
    const results = Object.fromEntries(payloads.map((payload) => {
      const counts = payload.counts || {};
      return [payload.model_name, {
        row_count: Number(payload.row_count),
        benign_count: Number(counts.BENIGN || 0),
        attack_count: Number(payload.row_count) - Number(counts.BENIGN || 0),
        counts,
      }];
    }));
    const payload = payloads[0];
    const entry = {
      timestamp: new Date().toISOString(),
      row_count: Number(payload.row_count),
      results,
    };
    try {
      const entries = readHistory();
      entries.unshift(entry);
      localStorage.setItem(historyKey, JSON.stringify(entries.slice(0, 10)));
      $("#history-status").textContent = "Saved locally in this browser. No CSV or individual flow values were stored.";
      renderHistory();
    } catch (error) {
      $("#history-status").textContent = `Classification succeeded, but browser-local history could not be saved: ${error.message}`;
    }
  }

  $("#clear-history")?.addEventListener("click", () => {
    try {
      localStorage.removeItem(historyKey);
      $("#history-status").textContent = "Browser-local history cleared.";
      renderHistory();
    } catch (error) {
      $("#history-status").textContent = `Could not clear browser-local history: ${error.message}`;
    }
  });

  function renderComparison(randomForest, xgboost) {
    const card = $("#comparison-results");
    card.classList.remove("hidden");
    const total = Number(randomForest.row_count);
    const rfAttack = total - Number(randomForest.counts.BENIGN || 0);
    const xgbAttack = total - Number(xgboost.counts.BENIGN || 0);
    $("#comparison-summary").replaceChildren(
      node("p", "", `Random Forest: ${rfAttack.toLocaleString()} predicted non-BENIGN · XGBoost: ${xgbAttack.toLocaleString()} predicted non-BENIGN.`),
      node("p", "", "Both models processed the same uploaded file. Without trusted labels, these differences compare outputs only—not which model is more accurate."),
    );
    const body = $("#comparison-body");
    body.replaceChildren();
    const labels = [...new Set([...Object.keys(randomForest.counts || {}), ...Object.keys(xgboost.counts || {})])];
    labels.forEach((label) => {
      const rfCount = Number(randomForest.counts[label] || 0);
      const xgbCount = Number(xgboost.counts[label] || 0);
      const row = node("tr");
      row.append(node("td", "", label), node("td", "", rfCount.toLocaleString()), node("td", "", xgbCount.toLocaleString()), node("td", "", (rfCount - xgbCount).toLocaleString()));
      body.append(row);
    });

    const flowBody = $("#comparison-flows-body");
    flowBody.replaceChildren();
    const rfFlows = new Map((randomForest.top_suspicious_flows || []).map((flow) => [Number(flow.row_index), flow]));
    const xgbFlows = new Map((xgboost.top_suspicious_flows || []).map((flow) => [Number(flow.row_index), flow]));
    [...new Set([...rfFlows.keys(), ...xgbFlows.keys()])].sort((a, b) => a - b).forEach((rowIndex) => {
      const rfFlow = rfFlows.get(rowIndex);
      const xgbFlow = xgbFlows.get(rowIndex);
      const tr = node("tr");
      tr.append(
        node("td", "", (rowIndex + 1).toLocaleString()),
        node("td", "", rfFlow?.predicted_label || "Not in RF top five"),
        node("td", "", xgbFlow?.predicted_label || "Not in XGBoost top five"),
        node("td", "", [rfFlow && "Random Forest", xgbFlow && "XGBoost"].filter(Boolean).join(" + ")),
      );
      flowBody.append(tr);
    });
  }

  function displayAnalysis(payload, modelName) {
    const counts = payload.counts || {};
    const total = Number(payload.row_count || 0);
    const benign = Number(counts.BENIGN || 0);
    $("#api-response-status").textContent = `Flask returned ${total.toLocaleString()} row results using ${payload.model_name || modelName}. The logs below are the API response.`;
    $("#result-title").textContent = `Classified ${total.toLocaleString()} row${total === 1 ? "" : "s"}`;
    $("#result-subtitle").textContent = "Each label is the model's prediction for a CSV row—not a confirmed security verdict.";
    $("#result-model-badge").textContent = payload.model_name || modelName;
    $("#total-flows").textContent = total.toLocaleString();
    $("#benign-flows").textContent = benign.toLocaleString();
    $("#attack-flows").textContent = (total - benign).toLocaleString();
    renderDistribution(counts, total);
    renderTrafficChart(counts);
    renderFlows(payload.top_suspicious_flows || []);
    renderProcessing(payload.processing, total, payload.model_name || modelName);
    $("#analysis-results").classList.remove("hidden");
  }

  function explainAnalysisError(message) {
    if (/feature columns do not match|missing columns:|unexpected columns:/i.test(message)) {
      return `The CSV columns do not match the model inputs. The file needs the trained numeric features, without extra unexpected columns. Details: ${message}`;
    }
    if (/must be numeric|invalid columns/i.test(message)) {
      return `Some model feature columns contain text instead of numbers. Check the CSV values. Details: ${message}`;
    }
    if (/must have a \.csv extension|choose a \.csv file/i.test(message)) {
      return "This upload must be a CSV file. Choose a file whose name ends in .csv.";
    }
    if (/empty|no data rows|no header/i.test(message)) {
      return `Flask could not find usable data rows in this file. Details: ${message}`;
    }
    if (/exceeds the 256 MiB limit/i.test(message)) {
      return "This CSV is larger than the 256 MiB upload limit. Use a smaller file.";
    }
    return message;
  }

  async function requestAnalysis(file, modelType) {
    const body = new FormData();
    body.append("file", file);
    body.append("model_type", modelType);
    const response = await fetch("/api/v1/analyze", { method: "POST", body });
    let payload;
    try {
      payload = await response.json();
    } catch (_) {
      throw new Error("Flask responded, but the response body was not valid JSON.");
    }
    if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
    return payload;
  }

  async function runInference(file, modelType, compareModels, button) {
    const modelName = modelType === "random_forest" ? "Random Forest" : "XGBoost";
    terminal.classList.remove("hidden");
    logLines.replaceChildren();
    $("#analysis-results").classList.add("hidden");
    $("#comparison-results").classList.add("hidden");
    $("#comparison-body").replaceChildren();
    $("#comparison-flows-body").replaceChildren();
    $("#error-message").classList.add("hidden");
    button.disabled = true;
    $("#api-response-status").textContent = `Sending the CSV to Flask for ${modelName}. This request returns when inference is complete.`;
    let primaryPayload;

    try {
      primaryPayload = await requestAnalysis(file, modelType);
      (primaryPayload.logs || []).forEach(appendLog);
      displayAnalysis(primaryPayload, modelName);
    } catch (error) {
      $("#api-response-status").textContent = "The selected-model analysis did not complete successfully.";
      $("#error-message").textContent = explainAnalysisError(error.message);
      $("#error-message").classList.remove("hidden");
      button.disabled = button === analyzeButton ? !selectedFile : false;
      return;
    }

    const resultPayloads = [primaryPayload];
    if (compareModels) {
      const otherType = modelType === "random_forest" ? "xgboost" : "random_forest";
      const otherName = otherType === "random_forest" ? "Random Forest" : "XGBoost";
      $("#comparison-results").classList.remove("hidden");
      $("#comparison-summary").replaceChildren(node("p", "", `The selected-model result is ready. Sending the same CSV to ${otherName} for comparison…`));
      try {
        const otherPayload = await requestAnalysis(file, otherType);
        const randomForest = modelType === "random_forest" ? primaryPayload : otherPayload;
        const xgboost = modelType === "xgboost" ? primaryPayload : otherPayload;
        renderComparison(randomForest, xgboost);
        resultPayloads.push(otherPayload);
        $("#api-response-status").textContent = `Both Flask inference requests completed. The results compare predicted labels; there is no ground-truth accuracy score for an unlabeled upload.`;
      } catch (error) {
        $("#comparison-summary").replaceChildren(
          node("p", "comparison-error", `The selected model finished, but ${otherName} comparison failed: ${explainAnalysisError(error.message)}`),
        );
      }
    }

    saveHistory(resultPayloads);
    $("#analysis-results").scrollIntoView({ behavior: "smooth", block: "start" });
    button.disabled = button === analyzeButton ? !selectedFile : false;
  }

  form?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!selectedFile) return;
    await runInference(selectedFile, modelSelect.value, $("#compare-models").checked, analyzeButton);
  });

  async function loadSingleFlowForm() {
    try {
      const metadata = await getDatasetInfo();
      const container = $("#single-flow-fields");
      container.replaceChildren();
      (metadata.used_features || []).forEach((group, groupIndex) => {
        const section = node("fieldset", "single-flow-group");
        section.append(node("legend", "", `${group.category} · ${group.features.length} measurements`));
        const grid = node("div", "single-flow-grid");
        group.features.forEach((feature, featureIndex) => {
          const label = node("label", "single-flow-field");
          label.append(node("span", "", feature));
          const input = node("input", "single-flow-input");
          input.type = "number";
          input.step = "any";
          input.required = true;
          input.name = feature;
          input.autocomplete = "off";
          input.id = `single-flow-${groupIndex}-${featureIndex}`;
          label.htmlFor = input.id;
          label.append(input);
          grid.append(label);
        });
        section.append(grid);
        container.append(section);
      });
      $("#single-flow-submit").disabled = false;
    } catch (error) {
      $("#single-flow-fields").replaceChildren(node("p", "single-flow-error", `Could not load the model's feature list: ${error.message}`));
    }
  }

  $("#single-flow-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const singleForm = event.currentTarget;
    if (!singleForm.reportValidity()) return;
    const inputs = [...singleForm.querySelectorAll("input[name]")];
    const headers = inputs.map((input) => input.name);
    const values = inputs.map((input) => {
      const value = Number(input.value);
      if (!Number.isFinite(value)) throw new Error(`Enter a finite number for ${input.name}.`);
      return String(value);
    });
    const escapeCell = (value) => `"${String(value).replaceAll('"', '""')}"`;
    const csv = `${headers.map(escapeCell).join(",")}\r\n${values.map(escapeCell).join(",")}\r\n`;
    const file = new File([csv], "single-flow.csv", { type: "text/csv" });
    await runInference(file, modelSelect.value, $("#compare-models").checked, $("#single-flow-submit"));
  });

  loadSingleFlowForm();
  renderHistory();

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
