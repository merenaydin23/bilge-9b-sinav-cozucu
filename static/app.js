(() => {
  // Tabs
  const tabBtns = document.querySelectorAll(".tab-btn");
  const tabPanels = document.querySelectorAll(".tab-panel");

  // Shared Status
  const runtimePill = document.getElementById("runtime-pill");
  const runtimePillText = document.getElementById("runtime-pill-text");

  // API Modal
  const openApiModalBtn = document.getElementById("open-api-modal-btn");
  const closeApiModalBtn = document.getElementById("close-api-modal-btn");
  const apiModalBackdrop = document.getElementById("api-modal-backdrop");
  const apiEnvNote = document.getElementById("api-env-note");
  const hfTokenInput = document.getElementById("hf-token-input");
  const hfEndpointInput = document.getElementById("hf-endpoint-input");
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
  const userChoicePills = document.getElementById("user-choice-pills");
  const correctChoicePills = document.getElementById("correct-choice-pills");

  // Benchmark Tab
  const benchDropzone = document.getElementById("bench-dropzone");
  const benchFileInput = document.getElementById("bench-file-input");
  const benchFileLabel = document.getElementById("bench-file-label");
  const loadSampleBtn = document.getElementById("load-sample-btn");
  const runBenchBtn = document.getElementById("run-bench-btn");
  const benchBtnText = document.getElementById("bench-btn-text");
  const benchSpinner = document.getElementById("bench-spinner");
  const benchStatusBar = document.getElementById("bench-status-bar");
  const benchStatusText = document.getElementById("bench-status-text");
  const benchEmpty = document.getElementById("bench-empty");
  const benchResults = document.getElementById("bench-results");
  const benchNotice = document.getElementById("bench-notice");
  const benchDatasetTitle = document.getElementById("bench-dataset-title");
  const benchTableBody = document.getElementById("bench-table-body");
  const filterBtns = document.querySelectorAll(".filter-btn");

  const kpiAccuracy = document.getElementById("kpi-accuracy");
  const kpiBarFill = document.getElementById("kpi-bar-fill");
  const kpiTotal = document.getElementById("kpi-total");
  const kpiCorrect = document.getElementById("kpi-correct");
  const kpiWrong = document.getElementById("kpi-wrong");
  const kpiLatency = document.getElementById("kpi-latency");

  let uploadedQuestions = [];
  let uploadedAnswers = [];
  let uploadedIndex = 0;
  let selectedUserChoice = null;
  let selectedCorrectChoice = null;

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

  let benchmarkSource = null; // { type: "sample" } | { type: "file", file: File }
  let lastBenchmarkRows = [];
  let currentFilter = "all";
  let serverHealth = { has_env_token: false, is_ready: false, device_label: "CPU • Demo Modu" };

  function getStoredCloudConfig() {
    return {
      token: (sessionStorage.getItem("bilge_hf_token") || "").trim(),
      endpointUrl: (sessionStorage.getItem("bilge_hf_endpoint_url") || "").trim(),
    };
  }

  function refreshRuntimePill() {
    const { token, endpointUrl } = getStoredCloudConfig();
    if (token || endpointUrl) {
      runtimePillText.textContent = endpointUrl && !token ? "Bulut Endpoint • Aktif" : "HF Bulut API • Aktif";
      runtimePill.classList.remove("status-pill--demo");
      runtimePill.classList.add("status-pill--live");
      return;
    }
    runtimePillText.textContent = serverHealth.device_label;
    runtimePill.classList.toggle("status-pill--live", Boolean(serverHealth.is_ready));
    runtimePill.classList.toggle("status-pill--demo", !serverHealth.is_ready);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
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
      tabPanels.forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
    });
  });

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error();
      const data = await res.json();
      serverHealth = data;
      if (data.has_env_token) {
        apiEnvNote.textContent = "Sunucudaki (.env) HF_TOKEN otomatik algılandı. İsterseniz buradan geçersiz kılabilirsiniz.";
      } else {
        apiEnvNote.textContent = "Yerel GPU olmadan canlı model çalıştırmak için Hugging Face API anahtarınızı girin.";
      }
      if (!hfEndpointInput.value && data.default_endpoint_url) {
        hfEndpointInput.placeholder = data.default_endpoint_url;
      }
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
          ? "HF Bulut API"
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
      choicesPreview.classList.add("hidden");
      resultNotice.classList.add("hidden");
      answerText.textContent = `Hata: ${err.message}`;
    } finally {
      solveBtn.disabled = false;
      solveBtnText.textContent = "Soruyu Çöz";
      solveSpinner.classList.add("hidden");
    }
  }

  // Benchmark functions
  async function loadSampleBenchmark() {
    loadSampleBtn.disabled = true;
    try {
      const res = await fetch("/api/benchmark/sample");
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Örnek test yüklenemedi.");

      benchmarkSource = { type: "sample" };
      benchFileLabel.innerHTML = `Seçili: <strong>${escapeHtml(data.filename)}</strong>`;
      benchStatusText.textContent = `${data.title} (${data.question_count} soru) teste hazır.`;
      benchStatusBar.classList.remove("hidden");
      runBenchBtn.disabled = false;
    } catch (err) {
      benchStatusBar.classList.remove("hidden");
      benchStatusText.textContent = `Hata: ${err.message}`;
    } finally {
      loadSampleBtn.disabled = false;
    }
  }

  function selectBenchmarkFile(file) {
    if (!file) return;
    benchmarkSource = { type: "file", file };
    benchFileLabel.innerHTML = `Seçili: <strong>${escapeHtml(file.name)}</strong>`;
    benchStatusText.textContent = `${file.name} seçildi. Başlatmak için "Testi Başlat" butonuna basın.`;
    benchStatusBar.classList.remove("hidden");
    runBenchBtn.disabled = false;
  }

  async function runBenchmark() {
    if (!benchmarkSource) return;

    runBenchBtn.disabled = true;
    loadSampleBtn.disabled = true;
    benchBtnText.textContent = "Test Çalışıyor...";
    benchSpinner.classList.remove("hidden");

    try {
      const cloud = getStoredCloudConfig();
      let res;
      if (benchmarkSource.type === "sample") {
        res = await fetch("/api/benchmark", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            use_sample: true,
            max_new_tokens: 64,
            temperature: 0.0,
            hf_token: cloud.token || null,
            hf_endpoint_url: cloud.endpointUrl || null,
          }),
        });
      } else {
        const formData = new FormData();
        formData.append("file", benchmarkSource.file);
        if (cloud.token) formData.append("hf_token", cloud.token);
        if (cloud.endpointUrl) formData.append("hf_endpoint_url", cloud.endpointUrl);
        res = await fetch("/api/benchmark", { method: "POST", body: formData });
      }

      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Benchmark başarısız oldu.");

      renderBenchmarkResults(data);
    } catch (err) {
      benchStatusBar.classList.remove("hidden");
      benchStatusText.textContent = `Hata: ${err.message}`;
    } finally {
      runBenchBtn.disabled = false;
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
    kpiTotal.textContent = String(s.total_questions);
    kpiCorrect.textContent = String(s.correct_count);
    kpiWrong.textContent = String(s.wrong_count);
    kpiLatency.textContent = `${s.avg_latency_ms} ms`;

    benchDatasetTitle.textContent = `${data.dataset_name} — Soru Bazlı Analiz`;

    if (data.notice) {
      benchNotice.textContent = data.notice;
      benchNotice.classList.remove("hidden");
    } else {
      benchNotice.classList.add("hidden");
    }

    lastBenchmarkRows = data.results || [];
    currentFilter = "all";
    filterBtns.forEach((b) => b.classList.toggle("active", b.dataset.filter === "all"));
    renderBenchmarkTable();
  }

  function renderBenchmarkTable() {
    const filtered = lastBenchmarkRows.filter((row) => {
      if (currentFilter === "correct") return row.is_correct;
      if (currentFilter === "wrong") return !row.is_correct;
      return true;
    });

    benchTableBody.innerHTML = "";
    filtered.forEach((row) => {
      const tr = document.createElement("tr");
      const badgeClass = row.is_correct ? "status-badge--ok" : "status-badge--err";
      const badgeLabel = row.is_correct ? "Doğru" : "Yanlış";
      tr.innerHTML = `
        <td><strong>${row.index}</strong></td>
        <td>${escapeHtml(row.topic)}</td>
        <td>${escapeHtml(row.question_preview)}</td>
        <td><span class="choice-chip">${escapeHtml(row.predicted_choice)}</span></td>
        <td><span class="choice-chip">${escapeHtml(row.correct_choice)}</span></td>
        <td>${row.latency_ms} ms</td>
        <td><span class="status-badge ${badgeClass}">${badgeLabel}</span></td>
        <td><button type="button" class="btn btn-xs bench-detail-toggle">Detay</button></td>
      `;

      const detailTr = document.createElement("tr");
      detailTr.className = "bench-detail-row hidden";
      detailTr.innerHTML = `
        <td colspan="8">
          <div class="bench-detail-box">
            <div class="bench-detail-panel">
              <div class="bench-detail-title">Soru ve Seçenekler</div>
              <div>${escapeHtml(row.full_question || row.question_preview)}</div>
            </div>
            <div class="bench-detail-panel">
              <div class="bench-detail-title">Modelin Ham Yanıtı vs Cevap Anahtarı (${escapeHtml(row.correct_choice)})</div>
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

  // Event bindings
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

  // Benchmark events
  benchDropzone.addEventListener("click", () => benchFileInput.click());
  benchDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    benchDropzone.classList.add("dragover");
  });
  benchDropzone.addEventListener("dragleave", () => benchDropzone.classList.remove("dragover"));
  benchDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    benchDropzone.classList.remove("dragover");
    if (e.dataTransfer?.files?.length) selectBenchmarkFile(e.dataTransfer.files[0]);
  });
  benchFileInput.addEventListener("change", () => {
    if (benchFileInput.files?.length) {
      selectBenchmarkFile(benchFileInput.files[0]);
      benchFileInput.value = "";
    }
  });

  loadSampleBtn.addEventListener("click", loadSampleBenchmark);
  runBenchBtn.addEventListener("click", runBenchmark);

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
    apiModalBackdrop.classList.remove("hidden");
    hfTokenInput.focus();
  }

  function closeApiModal() {
    apiModalBackdrop.classList.add("hidden");
  }

  openApiModalBtn.addEventListener("click", openApiModal);
  closeApiModalBtn.addEventListener("click", closeApiModal);
  apiModalBackdrop.addEventListener("click", (e) => {
    if (e.target === apiModalBackdrop) closeApiModal();
  });

  saveApiBtn.addEventListener("click", async () => {
    const token = hfTokenInput.value.trim();
    const endpointUrl = hfEndpointInput.value.trim();
    if (!token && !endpointUrl) {
      apiModalMsg.textContent = "Lütfen bir HF_TOKEN veya özel Endpoint URL girin.";
      apiModalMsg.classList.remove("hidden");
      return;
    }

    if (!token && endpointUrl) {
      sessionStorage.removeItem("bilge_hf_token");
      sessionStorage.setItem("bilge_hf_endpoint_url", endpointUrl);
      refreshRuntimePill();
      apiModalMsg.textContent = "Özel Bulut Endpoint URL kaydedildi. Canlı mod aktif.";
      apiModalMsg.classList.remove("hidden");
      setTimeout(closeApiModal, 800);
      return;
    }

    saveApiBtn.disabled = true;
    saveApiText.textContent = "Doğrulanıyor...";
    saveApiSpinner.classList.remove("hidden");
    apiModalMsg.classList.add("hidden");

    try {
      const res = await fetch("/api/connection/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ hf_token: token, hf_endpoint_url: endpointUrl || null }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Token doğrulanamadı.");

      sessionStorage.setItem("bilge_hf_token", token);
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
      saveApiText.textContent = "Doğrula ve Bağlan";
      saveApiSpinner.classList.add("hidden");
    }
  });

  resetApiBtn.addEventListener("click", () => {
    sessionStorage.removeItem("bilge_hf_token");
    sessionStorage.removeItem("bilge_hf_endpoint_url");
    hfTokenInput.value = "";
    hfEndpointInput.value = "";
    refreshRuntimePill();
    apiModalMsg.textContent = "Tarayıcı token'ı temizlendi.";
    apiModalMsg.classList.remove("hidden");
  });

  loadHealth();
  loadExamples();
})();
