(() => {
  const LETTERS = ["A", "B", "C", "D", "E"];

  // Tabs
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabPanels = document.querySelectorAll(".tab-panel");

  // Status & API Modal
  const runtimePill = document.getElementById("runtime-pill");
  const runtimePillText = document.getElementById("runtime-pill-text");
  const openApiModalBtn = document.getElementById("open-api-modal-btn");
  const closeApiModalBtn = document.getElementById("close-api-modal-btn");
  const apiModalBackdrop = document.getElementById("api-modal-backdrop");
  const apiEnvNote = document.getElementById("api-env-note");
  const apiStatusMode = document.getElementById("api-status-mode");
  const hfTokenInput = document.getElementById("hf-token-input");
  const hfEndpointInput = document.getElementById("hf-endpoint-input");
  const toggleTokenVisBtn = document.getElementById("toggle-token-vis-btn");
  const presetCards = document.querySelectorAll(".preset-card");
  const apiModalMsg = document.getElementById("api-modal-msg");
  const saveApiBtn = document.getElementById("save-api-btn");
  const saveApiText = document.getElementById("save-api-text");
  const saveApiSpinner = document.getElementById("save-api-spinner");
  const resetApiBtn = document.getElementById("reset-api-btn");

  // Single Question Tab
  const questionInput = document.getElementById("question-input");
  const solveBtn = document.getElementById("solve-btn");
  const solveBtnText = document.getElementById("solve-btn-text");
  const solveSpinner = document.getElementById("solve-spinner");
  const clearBtn = document.getElementById("clear-btn");
  const copyBtn = document.getElementById("copy-btn");

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const uploadFeedback = document.getElementById("upload-feedback");
  const uploadMessage = document.getElementById("upload-message");
  const multiNav = document.getElementById("multi-question-nav");
  const prevQBtn = document.getElementById("prev-q-btn");
  const nextQBtn = document.getElementById("next-q-btn");
  const multiQCounter = document.getElementById("multi-q-counter");

  const maxTokensSlider = document.getElementById("max-tokens");
  const maxTokensVal = document.getElementById("max-tokens-val");
  const tempSlider = document.getElementById("temperature");
  const tempVal = document.getElementById("temperature-val");
  const topPSlider = document.getElementById("top-p");
  const topPVal = document.getElementById("top-p-val");

  const userChoicePills = document.getElementById("user-choice-pills");
  const correctChoicePills = document.getElementById("correct-choice-pills");

  const resultEmpty = document.getElementById("result-empty");
  const resultContent = document.getElementById("result-content");
  const resultModeBadge = document.getElementById("result-mode-badge");
  const resultLatency = document.getElementById("result-latency");
  const resultNotice = document.getElementById("result-notice");
  const predictedBox = document.getElementById("predicted-box");
  const predictedLetter = document.getElementById("predicted-letter");
  const comparisonCard = document.getElementById("comparison-card");
  const answerText = document.getElementById("answer-text");
  const choicesPreview = document.getElementById("choices-preview");
  const promptPreview = document.getElementById("prompt-preview");
  const examplesGrid = document.getElementById("examples-grid");

  // Benchmark & Optical Tab
  const benchSourcePaste = document.getElementById("bench-source-paste");
  const benchUploadBtn = document.getElementById("bench-upload-btn");
  const benchFileInput = document.getElementById("bench-file-input");
  const benchFileBadge = document.getElementById("bench-file-badge");
  const loadSampleBtn = document.getElementById("load-sample-btn");
  const emptyLoadSampleBtn = document.getElementById("empty-load-sample-btn");
  const togglePasteBtn = document.getElementById("toggle-paste-btn");
  const closePasteBtn = document.getElementById("close-paste-btn");
  const benchPasteInput = document.getElementById("bench-paste-input");
  const parsePasteBtn = document.getElementById("parse-paste-btn");
  const benchStatusBar = document.getElementById("bench-status-bar");
  const benchStatusText = document.getElementById("bench-status-text");

  const benchWorkspace = document.getElementById("bench-workspace");
  const benchQuestionsTitle = document.getElementById("bench-questions-title");
  const benchQuestionList = document.getElementById("bench-question-list");

  const optModeBtns = document.querySelectorAll(".opt-mode-btn");
  const quickKeyInput = document.getElementById("quick-key-input");
  const applyQuickKeyBtn = document.getElementById("apply-quick-key-btn");
  const clearOpticalBtn = document.getElementById("clear-optical-btn");
  const opticalCountPill = document.getElementById("optical-count-pill");
  const opticalGrid = document.getElementById("optical-grid");

  const runBenchBtn = document.getElementById("run-bench-btn");
  const benchBtnText = document.getElementById("bench-btn-text");
  const benchSpinner = document.getElementById("bench-spinner");
  const benchEmpty = document.getElementById("bench-empty");
  const benchResults = document.getElementById("bench-results");
  const userVsModelBar = document.getElementById("user-vs-model-bar");
  const benchNotice = document.getElementById("bench-notice");
  const benchDatasetTitle = document.getElementById("bench-dataset-title");
  const thUserChoice = document.getElementById("th-user-choice");
  const benchTableBody = document.getElementById("bench-table-body");
  const filterBtns = document.querySelectorAll(".filter-btn");

  const kpiAccuracy = document.getElementById("kpi-accuracy");
  const kpiBarFill = document.getElementById("kpi-bar-fill");
  const kpiCorrect = document.getElementById("kpi-correct");
  const kpiWrong = document.getElementById("kpi-wrong");
  const kpiLatency = document.getElementById("kpi-latency");

  let uploadedQuestions = [];
  let uploadedAnswers = [];
  let uploadedIndex = 0;
  let selectedUserChoice = null;
  let selectedCorrectChoice = null;

  let benchItems = [];
  let benchDatasetName = "Özel Test Seti";
  let opticalMode = "truth"; // "truth" | "user"
  let answerKeyMap = {}; // { 1: "B", ... }
  let userAnswerMap = {}; // { 1: "A", ... }
  let lastBenchmarkRows = [];
  let currentFilter = "all";

  let serverHealth = {
    has_env_token: false,
    is_ready: false,
    device_label: "CPU • Demo Modu",
    effective_endpoint_url: "",
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getStoredCloudConfig() {
    return {
      token: (sessionStorage.getItem("bilge_hf_token") || "").trim(),
      endpointUrl: (sessionStorage.getItem("bilge_hf_endpoint_url") || "").trim(),
    };
  }

  function refreshRuntimePill() {
    const { token, endpointUrl } = getStoredCloudConfig();
    if (token || endpointUrl) {
      const label = endpointUrl && !token ? "Bulut Endpoint • Aktif" : "HF Bulut API • Aktif";
      runtimePillText.textContent = label;
      runtimePill.classList.remove("status-pill--demo");
      runtimePill.classList.add("status-pill--live");
      apiStatusMode.textContent = endpointUrl ? `${label} (${endpointUrl})` : label;
      return;
    }
    runtimePillText.textContent = serverHealth.device_label;
    runtimePill.classList.toggle("status-pill--live", Boolean(serverHealth.is_ready));
    runtimePill.classList.toggle("status-pill--demo", !serverHealth.is_ready);
    apiStatusMode.textContent = serverHealth.is_ready
      ? `${serverHealth.device_label}`
      : `${serverHealth.device_label} — Canlı çıkarım için Colab köprüsü veya Endpoint girin`;
  }

  // Tab switching
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      tabBtns.forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      tabPanels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    });
  });

  function setLetterPill(container, letter) {
    container.querySelectorAll(".letter-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.letter === letter);
    });
  }

  userChoicePills.querySelectorAll(".letter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectedUserChoice = selectedUserChoice === btn.dataset.letter ? null : btn.dataset.letter;
      setLetterPill(userChoicePills, selectedUserChoice);
    });
  });

  correctChoicePills.querySelectorAll(".letter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectedCorrectChoice = selectedCorrectChoice === btn.dataset.letter ? null : btn.dataset.letter;
      setLetterPill(correctChoicePills, selectedCorrectChoice);
    });
  });

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error();
      const data = await res.json();
      serverHealth = data;
      apiEnvNote.textContent = data.has_env_token
        ? "Sunucuda (.env) HF_TOKEN algılandı. İsterseniz buradan Colab veya özel Endpoint URL tanımlayabilirsiniz."
        : "Yerel GPU olmadan gerçek modeli çalıştırmak için Colab köprüsü veya özel Endpoint bağlayın.";
      refreshRuntimePill();
    } catch (_err) {
      runtimePillText.textContent = "Bağlantı Yok";
    }
  }

  async function loadExamples() {
    try {
      const res = await fetch("/api/examples");
      if (!res.ok) throw new Error();
      const data = await res.json();
      renderExamples(data.examples || []);
    } catch (_err) {
      examplesGrid.innerHTML = "";
    }
  }

  function renderExamples(examples) {
    examplesGrid.innerHTML = "";
    examples.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "example-pill";
      btn.textContent = `${item.category}: ${item.title}`;
      btn.addEventListener("click", () => {
        document.querySelectorAll(".example-pill").forEach((el) => el.classList.remove("active"));
        btn.classList.add("active");
        questionInput.value = item.question;
        uploadedQuestions = [];
        uploadedAnswers = [];
        selectedCorrectChoice = item.answer || null;
        setLetterPill(correctChoicePills, selectedCorrectChoice);
        uploadFeedback.classList.add("hidden");
        questionInput.focus();
      });
      examplesGrid.appendChild(btn);
    });
  }

  async function handleSingleUpload(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);

    uploadFeedback.classList.remove("hidden");
    uploadMessage.textContent = `${file.name} yükleniyor...`;
    multiNav.classList.add("hidden");

    try {
      const res = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Yükleme başarısız.");

      uploadedQuestions = data.questions || [data.question_text];
      uploadedAnswers = data.answers || [];
      uploadedIndex = 0;
      questionInput.value = uploadedQuestions[0] || "";
      selectedCorrectChoice = uploadedAnswers[0] || null;
      setLetterPill(correctChoicePills, selectedCorrectChoice);
      uploadMessage.textContent = data.message;

      if (uploadedQuestions.length > 1) {
        multiNav.classList.remove("hidden");
        updateMultiNav();
      }
      document.querySelectorAll(".example-pill").forEach((el) => el.classList.remove("active"));
    } catch (err) {
      uploadMessage.textContent = `Hata: ${err.message}`;
    }
  }

  function updateMultiNav() {
    multiQCounter.textContent = `${uploadedIndex + 1} / ${uploadedQuestions.length}`;
    prevQBtn.disabled = uploadedIndex <= 0;
    nextQBtn.disabled = uploadedIndex >= uploadedQuestions.length - 1;
  }

  async function solveSingle() {
    const question = questionInput.value.trim();
    if (!question) {
      questionInput.focus();
      return;
    }

    solveBtn.disabled = true;
    solveBtnText.textContent = "Çözülüyor...";
    solveSpinner.classList.remove("hidden");

    try {
      const cloud = getStoredCloudConfig();
      const res = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          max_new_tokens: Number(maxTokensSlider.value),
          temperature: Number(tempSlider.value),
          top_p: Number(topPSlider.value),
          user_choice: selectedUserChoice,
          correct_choice: selectedCorrectChoice,
          hf_token: cloud.token || null,
          hf_endpoint_url: cloud.endpointUrl || null,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "İstek başarısız.");

      resultEmpty.classList.add("hidden");
      resultContent.classList.remove("hidden");
      copyBtn.classList.remove("hidden");

      const isLive = data.mode === "live" || data.mode === "cloud";
      resultModeBadge.textContent =
        data.mode === "cloud"
          ? "Bulut API"
          : data.mode === "live"
            ? `Canlı (${data.backend})`
            : "Demo Önizleme";
      resultModeBadge.classList.toggle("badge-mode--live", isLive);
      resultLatency.textContent = `${data.latency_ms ?? 0} ms`;

      if (data.predicted_choice) {
        predictedLetter.textContent = data.predicted_choice;
        predictedBox.classList.remove("hidden");
      } else {
        predictedBox.classList.add("hidden");
      }

      const cmp = data.comparison || {};
      if (cmp.user_choice || cmp.correct_choice) {
        const modelStatus =
          cmp.model_is_correct === true
            ? `${cmp.predicted_choice || "-"} (Doğru)`
            : cmp.model_is_correct === false
              ? `${cmp.predicted_choice || "-"} (Yanlış)`
              : cmp.predicted_choice || "-";
        const modelCls =
          cmp.model_is_correct === true ? "cmp-val--ok" : cmp.model_is_correct === false ? "cmp-val--err" : "";

        const userStatus =
          cmp.user_is_correct === true
            ? `${cmp.user_choice} (Doğru)`
            : cmp.user_is_correct === false
              ? `${cmp.user_choice} (Yanlış)`
              : cmp.user_choice || "Seçilmedi";
        const userCls =
          cmp.user_is_correct === true ? "cmp-val--ok" : cmp.user_is_correct === false ? "cmp-val--err" : "";

        const thirdTitle = cmp.correct_choice ? "Cevap Anahtarı" : "Eşleşme";
        const thirdVal = cmp.correct_choice
          ? cmp.correct_choice
          : cmp.user_matches_model === true
            ? "Aynı Şık"
            : cmp.user_matches_model === false
              ? "Farklı Şık"
              : "-";
        const thirdCls =
          !cmp.correct_choice && cmp.user_matches_model === true
            ? "cmp-val--ok"
            : !cmp.correct_choice && cmp.user_matches_model === false
              ? "cmp-val--err"
              : "";

        comparisonCard.innerHTML = `
          <div class="cmp-cell">
            <span class="cmp-title">Modelin Tahmini</span>
            <span class="cmp-val ${modelCls}">${escapeHtml(modelStatus)}</span>
          </div>
          <div class="cmp-cell">
            <span class="cmp-title">Senin Şıkkın</span>
            <span class="cmp-val ${userCls}">${escapeHtml(userStatus)}</span>
          </div>
          <div class="cmp-cell">
            <span class="cmp-title">${thirdTitle}</span>
            <span class="cmp-val ${thirdCls}">${escapeHtml(thirdVal)}</span>
          </div>
        `;
        comparisonCard.classList.remove("hidden");
      } else {
        comparisonCard.classList.add("hidden");
      }

      answerText.textContent = data.answer || "";
      promptPreview.textContent = data.prompt || "";

      if (data.notice) {
        resultNotice.textContent = data.notice;
        resultNotice.classList.remove("hidden");
      } else {
        resultNotice.classList.add("hidden");
      }

      const choices = Object.entries(data.parsed_choices || {});
      if (choices.length > 0) {
        choicesPreview.innerHTML = "";
        choices.forEach(([key, text]) => {
          const row = document.createElement("div");
          row.className = "choice-row";
          if (data.predicted_choice === key) row.classList.add("choice-row--active");

          const tags = [];
          if (data.predicted_choice === key) tags.push(`<span class="mini-tag">Model</span>`);
          if (cmp.user_choice === key) tags.push(`<span class="mini-tag mini-tag--user">Sen</span>`);
          if (cmp.correct_choice === key) tags.push(`<span class="mini-tag mini-tag--truth">Doğru</span>`);

          row.innerHTML = `
            <div class="choice-main"><strong>${escapeHtml(key)})</strong><span>${escapeHtml(text)}</span></div>
            <div class="choice-tags">${tags.join("")}</div>
          `;
          choicesPreview.appendChild(row);
        });
        choicesPreview.classList.remove("hidden");
      } else {
        choicesPreview.classList.add("hidden");
      }
    } catch (err) {
      resultEmpty.classList.add("hidden");
      resultContent.classList.remove("hidden");
      predictedBox.classList.add("hidden");
      comparisonCard.classList.add("hidden");
      choicesPreview.classList.add("hidden");
      resultNotice.classList.add("hidden");
      answerText.textContent = `Hata: ${err.message}`;
    } finally {
      solveBtn.disabled = false;
      solveBtnText.textContent = "Soruyu Çöz";
      solveSpinner.classList.add("hidden");
    }
  }

  // Optical Answer Key & Benchmark Functions
  function formatBenchQuestionCardText(item) {
    if (Array.isArray(item.choices) && item.choices.length > 0) {
      const opts = item.choices.map((c, idx) => `${LETTERS[idx] || idx + 1}) ${c}`).join("\n");
      return `${item.question}\n${opts}`;
    }
    return item.question || item.question_preview || "";
  }

  function loadItemsIntoOpticalForm(items, datasetName) {
    benchItems = items;
    benchDatasetName = datasetName;
    answerKeyMap = {};
    userAnswerMap = {};

    items.forEach((item, i) => {
      const idx = item.index || i + 1;
      if (item.answer && LETTERS.includes(String(item.answer).toUpperCase())) {
        answerKeyMap[idx] = String(item.answer).toUpperCase();
      }
    });

    benchEmpty.classList.add("hidden");
    benchResults.classList.add("hidden");
    benchSourcePaste.classList.add("hidden");
    benchWorkspace.classList.remove("hidden");

    benchFileBadge.textContent = `${items.length} Soru Hazır`;
    benchFileBadge.classList.remove("hidden");
    benchQuestionsTitle.textContent = `Sorular (${items.length})`;

    renderBenchWorkspace();
  }

  function renderBenchWorkspace() {
    const activeMap = opticalMode === "truth" ? answerKeyMap : userAnswerMap;
    const total = benchItems.length;
    const truthFilled = Object.keys(answerKeyMap).length;
    const userFilled = Object.keys(userAnswerMap).length;

    opticalCountPill.textContent =
      opticalMode === "truth" ? `${truthFilled} / ${total} Anahtar` : `${userFilled} / ${total} Senin Şıkkın`;

    benchQuestionList.innerHTML = "";
    opticalGrid.innerHTML = "";

    benchItems.forEach((item, i) => {
      const idx = item.index || i + 1;
      const truthVal = answerKeyMap[idx] || null;
      const userVal = userAnswerMap[idx] || null;
      const selected = activeMap[idx] || null;

      // Left column: Question card
      const qCard = document.createElement("div");
      qCard.className = "bench-q-card";
      const badges = [];
      if (truthVal) badges.push(`<span class="mini-tag mini-tag--truth">Anahtar: ${truthVal}</span>`);
      if (userVal) badges.push(`<span class="mini-tag mini-tag--user">Sen: ${userVal}</span>`);

      qCard.innerHTML = `
        <div class="bench-q-head">
          <span class="bench-q-num">Soru ${idx}${item.topic ? ` • ${escapeHtml(item.topic)}` : ""}</span>
          <div class="bench-q-badges">${badges.join("")}</div>
        </div>
        <div class="bench-q-text">${escapeHtml(formatBenchQuestionCardText(item))}</div>
      `;
      benchQuestionList.appendChild(qCard);

      // Right column: Optical row
      const cell = document.createElement("div");
      cell.className = "optical-item";

      const numSpan = document.createElement("span");
      numSpan.className = "optical-num";
      numSpan.textContent = `${idx}.`;

      const bubbles = document.createElement("div");
      bubbles.className = "optical-bubbles";

      LETTERS.forEach((letter) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "opt-bubble";
        if (selected === letter) {
          b.classList.add(opticalMode === "truth" ? "selected-truth" : "selected-user");
        }
        b.textContent = letter;
        b.addEventListener("click", () => {
          if (activeMap[idx] === letter) {
            delete activeMap[idx];
          } else {
            activeMap[idx] = letter;
          }
          renderBenchWorkspace();
        });
        bubbles.appendChild(b);
      });

      const meta = document.createElement("div");
      meta.className = "optical-row-meta";
      if (truthVal) meta.innerHTML += `<span class="mini-tag mini-tag--truth">${truthVal}</span>`;
      if (userVal) meta.innerHTML += `<span class="mini-tag mini-tag--user">${userVal}</span>`;

      cell.appendChild(numSpan);
      cell.appendChild(bubbles);
      cell.appendChild(meta);
      opticalGrid.appendChild(cell);
    });

    runBenchBtn.disabled = truthFilled === 0;
  }

  function applyQuickKeyString() {
    const raw = quickKeyInput.value.trim();
    if (!raw || benchItems.length === 0) return;

    const targetMap = opticalMode === "truth" ? answerKeyMap : userAnswerMap;
    const pairMatches = [...raw.matchAll(/(\d{1,3})\s*[\-\:\.\)]\s*([A-Ea-e])/g)];

    if (pairMatches.length > 0) {
      pairMatches.forEach((m) => {
        const idx = Number(m[1]);
        if (idx >= 1 && idx <= benchItems.length) {
          targetMap[idx] = m[2].toUpperCase();
        }
      });
    } else {
      const letters = raw.toUpperCase().match(/[A-E]/g) || [];
      letters.slice(0, benchItems.length).forEach((letter, i) => {
        const idx = benchItems[i].index || i + 1;
        targetMap[idx] = letter;
      });
    }
    renderBenchWorkspace();
  }

  async function loadSampleBenchmark() {
    loadSampleBtn.disabled = true;
    emptyLoadSampleBtn.disabled = true;
    try {
      const res = await fetch("/api/benchmark/sample");
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Örnek test yüklenemedi.");

      const normalized = (data.items || []).map((item, i) => ({
        index: item.id || i + 1,
        topic: item.topic || "Tarih",
        question: item.question,
        choices: item.choices,
        question_preview: item.question,
        answer: item.answer,
      }));

      loadItemsIntoOpticalForm(normalized, data.filename);
      benchStatusText.textContent = `${data.title} (${data.question_count} soru) yüklendi. Hazırsa sağ üstten "Testi Başlat" butonuna basın.`;
      benchStatusBar.classList.remove("hidden");
    } catch (err) {
      benchStatusBar.classList.remove("hidden");
      benchStatusText.textContent = `Hata: ${err.message}`;
    } finally {
      loadSampleBtn.disabled = false;
      emptyLoadSampleBtn.disabled = false;
    }
  }

  async function prepareBenchmarkFromFile(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);

    benchStatusBar.classList.remove("hidden");
    benchStatusText.textContent = `${file.name} ayrıştırılıyor...`;

    try {
      const res = await fetch("/api/benchmark/prepare", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Dosya ayrıştırılamadı.");

      loadItemsIntoOpticalForm(data.items, data.filename);
      benchStatusText.textContent = `${data.filename} (${data.question_count} soru) yüklendi.`;
    } catch (err) {
      benchStatusText.textContent = `Hata: ${err.message}`;
    }
  }

  async function prepareBenchmarkFromPaste() {
    const rawText = benchPasteInput.value.trim();
    if (!rawText) {
      benchPasteInput.focus();
      return;
    }

    parsePasteBtn.disabled = true;
    benchStatusBar.classList.remove("hidden");
    benchStatusText.textContent = "Sorular ayrıştırılıyor...";

    try {
      const res = await fetch("/api/benchmark/prepare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: rawText }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Sorular ayrıştırılamadı.");

      loadItemsIntoOpticalForm(data.items, `${data.question_count} Soruluk Test`);
      benchStatusText.textContent = `${data.question_count} soru listelendi. Sağdaki Optik Cevap Anahtarından doğru şıkları girip Testi Başlat'a basın.`;
    } catch (err) {
      benchStatusText.textContent = `Hata: ${err.message}`;
    } finally {
      parsePasteBtn.disabled = false;
    }
  }

  async function runBenchmark() {
    if (!benchItems.length) return;

    runBenchBtn.disabled = true;
    loadSampleBtn.disabled = true;
    benchBtnText.textContent = "Test Çalışıyor...";
    benchSpinner.classList.remove("hidden");

    try {
      const cloud = getStoredCloudConfig();
      const res = await fetch("/api/benchmark", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_name: benchDatasetName,
          items: benchItems,
          answer_key: answerKeyMap,
          user_answers: Object.keys(userAnswerMap).length ? userAnswerMap : null,
          max_new_tokens: 64,
          temperature: 0.0,
          hf_token: cloud.token || null,
          hf_endpoint_url: cloud.endpointUrl || null,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Benchmark başarısız oldu.");

      renderBenchmarkResults(data);
    } catch (err) {
      benchStatusBar.classList.remove("hidden");
      benchStatusText.textContent = `Hata: ${err.message}`;
    } finally {
      runBenchBtn.disabled = Object.keys(answerKeyMap).length === 0;
      loadSampleBtn.disabled = false;
      benchBtnText.textContent = "Testi Başlat";
      benchSpinner.classList.add("hidden");
    }
  }

  function renderBenchmarkResults(data) {
    const s = data.summary;
    benchEmpty.classList.add("hidden");
    benchResults.classList.remove("hidden");

    kpiAccuracy.textContent = `%${s.accuracy_percent}`;
    kpiBarFill.style.width = `${Math.min(100, Math.max(0, s.accuracy_percent))}%`;
    kpiCorrect.textContent = String(s.correct_count);
    kpiWrong.textContent = String(s.wrong_count);
    kpiLatency.textContent = `${s.avg_latency_ms} ms`;

    const hasUser = Boolean(s.user_answered_count && s.user_answered_count > 0);
    thUserChoice.classList.toggle("hidden", !hasUser);

    if (hasUser) {
      userVsModelBar.innerHTML = `
        <span>Senin Başarın: <strong>%${s.user_accuracy_percent}</strong> (${s.user_correct_count} / ${s.user_answered_count} Doğru)</span>
        <span>Model Başarısı: <strong>%${s.accuracy_percent}</strong> (${s.correct_count} / ${s.total_questions} Doğru)</span>
      `;
      userVsModelBar.classList.remove("hidden");
    } else {
      userVsModelBar.classList.add("hidden");
    }

    benchDatasetTitle.textContent = `${data.dataset_name} — Sonuçlar (${s.total_questions} Soru)`;

    if (data.notice) {
      benchNotice.textContent = data.notice;
      benchNotice.classList.remove("hidden");
    } else {
      benchNotice.classList.add("hidden");
    }

    lastBenchmarkRows = data.results || [];
    currentFilter = "all";
    filterBtns.forEach((b) => b.classList.toggle("active", b.dataset.filter === "all"));
    renderBenchmarkTable(hasUser);
    benchResults.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderBenchmarkTable(hasUserArg) {
    const hasUser =
      typeof hasUserArg === "boolean"
        ? hasUserArg
        : lastBenchmarkRows.some((r) => Boolean(r.user_choice));

    const filtered = lastBenchmarkRows.filter((row) => {
      if (currentFilter === "correct") return row.is_correct;
      if (currentFilter === "wrong") return !row.is_correct;
      return true;
    });

    const colCount = hasUser ? 8 : 7;
    benchTableBody.innerHTML = "";
    filtered.forEach((row) => {
      const tr = document.createElement("tr");
      const badgeClass = row.is_correct ? "status-badge--ok" : "status-badge--err";
      const badgeLabel = row.is_correct ? "Doğru" : "Yanlış";
      const userCell = hasUser
        ? `<td><span class="choice-chip choice-chip--user">${escapeHtml(row.user_choice || "-")}</span></td>`
        : "";

      tr.innerHTML = `
        <td><strong>${row.index}</strong></td>
        <td>${escapeHtml(row.question_preview)}</td>
        <td><span class="choice-chip">${escapeHtml(row.predicted_choice)}</span></td>
        ${userCell}
        <td><span class="choice-chip">${escapeHtml(row.correct_choice)}</span></td>
        <td><span class="status-badge ${badgeClass}">${badgeLabel}</span></td>
        <td><button type="button" class="btn btn-xs bench-detail-toggle">Detay</button></td>
      `;

      const detailTr = document.createElement("tr");
      detailTr.className = "bench-detail-row hidden";
      detailTr.innerHTML = `
        <td colspan="${colCount}">
          <div class="bench-detail-box">
            <div class="bench-detail-panel">
              <div class="bench-detail-title">Soru (${escapeHtml(row.topic)})</div>
              <div>${escapeHtml(row.full_question || row.question_preview)}</div>
            </div>
            <div class="bench-detail-panel">
              <div class="bench-detail-title">Modelin Ham Yanıtı • Süre: ${row.latency_ms} ms</div>
              <div>${escapeHtml(row.model_answer || row.predicted_choice)}</div>
            </div>
          </div>
        </td>
      `;

      tr.querySelector(".bench-detail-toggle").addEventListener("click", () => {
        detailTr.classList.toggle("hidden");
      });

      benchTableBody.appendChild(tr);
      benchTableBody.appendChild(detailTr);
    });
  }

  // Event bindings — Single
  maxTokensSlider.addEventListener("input", () => (maxTokensVal.textContent = maxTokensSlider.value));
  tempSlider.addEventListener("input", () => (tempVal.textContent = Number(tempSlider.value).toFixed(2)));
  topPSlider.addEventListener("input", () => (topPVal.textContent = Number(topPSlider.value).toFixed(2)));

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer?.files?.length) handleSingleUpload(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files?.length) {
      handleSingleUpload(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  prevQBtn.addEventListener("click", () => {
    if (uploadedIndex > 0) {
      uploadedIndex -= 1;
      questionInput.value = uploadedQuestions[uploadedIndex];
      selectedCorrectChoice = uploadedAnswers[uploadedIndex] || null;
      setLetterPill(correctChoicePills, selectedCorrectChoice);
      updateMultiNav();
    }
  });
  nextQBtn.addEventListener("click", () => {
    if (uploadedIndex < uploadedQuestions.length - 1) {
      uploadedIndex += 1;
      questionInput.value = uploadedQuestions[uploadedIndex];
      selectedCorrectChoice = uploadedAnswers[uploadedIndex] || null;
      setLetterPill(correctChoicePills, selectedCorrectChoice);
      updateMultiNav();
    }
  });

  solveBtn.addEventListener("click", solveSingle);
  questionInput.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      solveSingle();
    }
  });

  clearBtn.addEventListener("click", () => {
    questionInput.value = "";
    uploadedQuestions = [];
    uploadedAnswers = [];
    selectedUserChoice = null;
    selectedCorrectChoice = null;
    setLetterPill(userChoicePills, null);
    setLetterPill(correctChoicePills, null);
    uploadFeedback.classList.add("hidden");
    resultContent.classList.add("hidden");
    comparisonCard.classList.add("hidden");
    resultEmpty.classList.remove("hidden");
    copyBtn.classList.add("hidden");
    document.querySelectorAll(".example-pill").forEach((el) => el.classList.remove("active"));
    questionInput.focus();
  });

  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(answerText.textContent || "");
      copyBtn.textContent = "Kopyalandı";
      setTimeout(() => (copyBtn.textContent = "Kopyala"), 1400);
    } catch (_err) {}
  });

  // Event bindings — Benchmark & Optical
  benchUploadBtn.addEventListener("click", () => benchFileInput.click());
  benchFileInput.addEventListener("change", () => {
    if (benchFileInput.files?.length) {
      prepareBenchmarkFromFile(benchFileInput.files[0]);
      benchFileInput.value = "";
    }
  });

  togglePasteBtn.addEventListener("click", () => {
    benchSourcePaste.classList.toggle("hidden");
    if (!benchSourcePaste.classList.contains("hidden")) {
      benchPasteInput.focus();
    }
  });
  closePasteBtn.addEventListener("click", () => benchSourcePaste.classList.add("hidden"));

  loadSampleBtn.addEventListener("click", loadSampleBenchmark);
  emptyLoadSampleBtn.addEventListener("click", loadSampleBenchmark);
  parsePasteBtn.addEventListener("click", prepareBenchmarkFromPaste);
  runBenchBtn.addEventListener("click", runBenchmark);

  optModeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      opticalMode = btn.dataset.optmode;
      optModeBtns.forEach((b) => b.classList.toggle("active", b.dataset.optmode === opticalMode));
      renderBenchWorkspace();
    });
  });

  applyQuickKeyBtn.addEventListener("click", applyQuickKeyString);
  quickKeyInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      applyQuickKeyString();
    }
  });

  clearOpticalBtn.addEventListener("click", () => {
    if (opticalMode === "truth") {
      answerKeyMap = {};
    } else {
      userAnswerMap = {};
    }
    quickKeyInput.value = "";
    renderBenchWorkspace();
  });

  filterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentFilter = btn.dataset.filter;
      filterBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderBenchmarkTable();
    });
  });

  // API Settings Modal
  function openApiModal() {
    const cloud = getStoredCloudConfig();
    hfTokenInput.value = cloud.token;
    hfEndpointInput.value = cloud.endpointUrl;
    apiModalMsg.classList.add("hidden");
    presetCards.forEach((c) => c.classList.remove("active"));
    refreshRuntimePill();
    apiModalBackdrop.classList.remove("hidden");
    hfEndpointInput.focus();
  }

  function closeApiModal() {
    apiModalBackdrop.classList.add("hidden");
  }

  openApiModalBtn.addEventListener("click", openApiModal);
  closeApiModalBtn.addEventListener("click", closeApiModal);
  apiModalBackdrop.addEventListener("click", (e) => {
    if (e.target === apiModalBackdrop) closeApiModal();
  });

  toggleTokenVisBtn.addEventListener("click", () => {
    const isPass = hfTokenInput.type === "password";
    hfTokenInput.type = isPass ? "text" : "password";
    toggleTokenVisBtn.textContent = isPass ? "Gizle" : "Göster";
  });

  presetCards.forEach((card) => {
    card.addEventListener("click", () => {
      presetCards.forEach((c) => c.classList.remove("active"));
      card.classList.add("active");
      const preset = card.dataset.preset;
      if (preset === "colab") {
        hfTokenInput.value = "";
        hfEndpointInput.placeholder = "https://....trycloudflare.com/api/inference";
        hfEndpointInput.focus();
      } else if (preset === "hf") {
        hfEndpointInput.placeholder = "https://xxxxx.endpoints.huggingface.cloud";
        hfTokenInput.focus();
      } else if (preset === "demo") {
        sessionStorage.removeItem("bilge_hf_token");
        sessionStorage.removeItem("bilge_hf_endpoint_url");
        hfTokenInput.value = "";
        hfEndpointInput.value = "";
        refreshRuntimePill();
        apiModalMsg.textContent = "Demo Modu aktif edildi.";
        apiModalMsg.classList.remove("hidden");
      }
    });
  });

  saveApiBtn.addEventListener("click", async () => {
    const token = hfTokenInput.value.trim();
    const endpointUrl = hfEndpointInput.value.trim();
    if (!token && !endpointUrl) {
      apiModalMsg.textContent = "Lütfen bir Colab / Endpoint URL veya HF_TOKEN girin.";
      apiModalMsg.classList.remove("hidden");
      return;
    }

    saveApiBtn.disabled = true;
    saveApiText.textContent = "Test Ediliyor...";
    saveApiSpinner.classList.remove("hidden");
    apiModalMsg.classList.add("hidden");

    try {
      const res = await fetch("/api/connection/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ hf_token: token || null, hf_endpoint_url: endpointUrl || null }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Bağlantı doğrulanamadı.");

      if (token) {
        sessionStorage.setItem("bilge_hf_token", token);
      } else {
        sessionStorage.removeItem("bilge_hf_token");
      }
      if (endpointUrl) {
        sessionStorage.setItem("bilge_hf_endpoint_url", endpointUrl);
      } else {
        sessionStorage.removeItem("bilge_hf_endpoint_url");
      }
      refreshRuntimePill();
      apiModalMsg.textContent = data.message;
      apiModalMsg.classList.remove("hidden");
      setTimeout(closeApiModal, 900);
    } catch (err) {
      apiModalMsg.textContent = `Hata: ${err.message}`;
      apiModalMsg.classList.remove("hidden");
    } finally {
      saveApiBtn.disabled = false;
      saveApiText.textContent = "Test Et ve Bağlan";
      saveApiSpinner.classList.add("hidden");
    }
  });

  resetApiBtn.addEventListener("click", () => {
    sessionStorage.removeItem("bilge_hf_token");
    sessionStorage.removeItem("bilge_hf_endpoint_url");
    hfTokenInput.value = "";
    hfEndpointInput.value = "";
    refreshRuntimePill();
    apiModalMsg.textContent = "Demo Modu'na geçildi.";
    apiModalMsg.classList.remove("hidden");
  });

  loadHealth();
  loadExamples();
})();
