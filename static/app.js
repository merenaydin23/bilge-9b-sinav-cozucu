(() => {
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

  const runtimePill = document.getElementById("runtime-pill");
  const runtimePillText = document.getElementById("runtime-pill-text");
  const hardwareBanner = document.getElementById("hardware-banner");

  const resultEmpty = document.getElementById("result-empty");
  const resultContent = document.getElementById("result-content");
  const resultModeBadge = document.getElementById("result-mode-badge");
  const resultLatency = document.getElementById("result-latency");
  const resultNotice = document.getElementById("result-notice");
  const predictedBox = document.getElementById("predicted-box");
  const predictedLetter = document.getElementById("predicted-letter");
  const answerText = document.getElementById("answer-text");
  const choicesPreview = document.getElementById("choices-preview");
  const choicesList = document.getElementById("choices-list");
  const promptPreview = document.getElementById("prompt-preview");
  const examplesGrid = document.getElementById("examples-grid");

  let uploadedQuestions = [];
  let uploadedIndex = 0;

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("Health endpoint failed");
      const data = await res.json();

      runtimePillText.textContent = data.device_label;
      runtimePill.classList.remove("status-pill--demo", "status-pill--live");
      runtimePill.classList.add(data.is_ready ? "status-pill--live" : "status-pill--demo");
      hardwareBanner.textContent = data.status_detail;
    } catch (_err) {
      runtimePillText.textContent = "Sunucu bağlantısı bekleniyor";
      hardwareBanner.textContent = "API durum bilgisi alınamadı.";
    }
  }

  async function loadExamples() {
    try {
      const res = await fetch("/api/examples");
      if (!res.ok) throw new Error("Examples endpoint failed");
      const data = await res.json();
      renderExamples(data.examples || []);
    } catch (_err) {
      examplesGrid.innerHTML = "<p class='panel-desc'>Hazır örnekler yüklenemedi.</p>";
    }
  }

  function renderExamples(examples) {
    examplesGrid.innerHTML = "";
    examples.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "example-card";
      btn.innerHTML = `
        <span class="example-tag">${escapeHtml(item.category)}</span>
        <div class="example-title">${escapeHtml(item.title)}</div>
        <div class="example-snippet">${escapeHtml(item.question)}</div>
      `;
      btn.addEventListener("click", () => {
        document.querySelectorAll(".example-card").forEach((el) => el.classList.remove("active"));
        btn.classList.add("active");
        questionInput.value = item.question;
        uploadedQuestions = [];
        uploadFeedback.classList.add("hidden");
        questionInput.focus();
      });
      examplesGrid.appendChild(btn);
    });
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function setSolving(isBusy) {
    solveBtn.disabled = isBusy;
    solveBtnText.textContent = isBusy ? "Çözümleniyor..." : "Soruyu Çöz";
    solveSpinner.classList.toggle("hidden", !isBusy);
  }

  async function handleUpload(file) {
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);

    uploadFeedback.classList.remove("hidden");
    uploadMessage.textContent = `${file.name} yükleniyor...`;
    multiNav.classList.add("hidden");

    try {
      const res = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Dosya yükleme başarısız.");
      }

      uploadedQuestions = data.questions || [data.question_text];
      uploadedIndex = 0;
      questionInput.value = uploadedQuestions[0] || "";
      uploadMessage.textContent = data.message;

      if (uploadedQuestions.length > 1) {
        multiNav.classList.remove("hidden");
        updateMultiNav();
      }

      document.querySelectorAll(".example-card").forEach((el) => el.classList.remove("active"));
    } catch (err) {
      uploadMessage.textContent = `Hata: ${err.message}`;
    }
  }

  function updateMultiNav() {
    multiQCounter.textContent = `${uploadedIndex + 1} / ${uploadedQuestions.length}`;
    prevQBtn.disabled = uploadedIndex <= 0;
    nextQBtn.disabled = uploadedIndex >= uploadedQuestions.length - 1;
  }

  async function solveQuestion() {
    const question = questionInput.value.trim();
    if (!question) {
      questionInput.focus();
      uploadFeedback.classList.remove("hidden");
      uploadMessage.textContent = "Lütfen önce bir soru yazın veya hazır örneklerden birini seçin.";
      multiNav.classList.add("hidden");
      return;
    }

    setSolving(true);
    try {
      const res = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          max_new_tokens: Number(maxTokensSlider.value),
          temperature: Number(tempSlider.value),
          top_p: Number(topPSlider.value),
        }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Çözüm isteği başarısız oldu.");
      }

      renderResult(data);
    } catch (err) {
      resultEmpty.classList.add("hidden");
      resultContent.classList.remove("hidden");
      resultModeBadge.textContent = "Hata";
      resultModeBadge.classList.remove("mode-badge--live");
      predictedBox.classList.add("hidden");
      resultNotice.classList.add("hidden");
      choicesPreview.classList.add("hidden");
      answerText.textContent = `İstek sırasında bir hata oluştu: ${err.message}`;
      promptPreview.textContent = "";
    } finally {
      setSolving(false);
    }
  }

  function renderResult(data) {
    resultEmpty.classList.add("hidden");
    resultContent.classList.remove("hidden");
    copyBtn.classList.remove("hidden");

    const isLive = data.mode === "live";
    resultModeBadge.textContent = isLive ? `Canlı Model (${data.backend})` : "Demo / Önizleme Modu";
    resultModeBadge.classList.toggle("mode-badge--live", isLive);
    resultLatency.textContent = `${data.latency_ms ?? 0} ms`;

    if (data.notice) {
      resultNotice.textContent = data.notice;
      resultNotice.classList.remove("hidden");
    } else {
      resultNotice.classList.add("hidden");
    }

    if (data.predicted_choice) {
      predictedLetter.textContent = data.predicted_choice;
      predictedBox.classList.remove("hidden");
    } else {
      predictedBox.classList.add("hidden");
    }

    answerText.textContent = data.answer || "";
    promptPreview.textContent = data.prompt || "";

    const choices = data.parsed_choices || {};
    const entries = Object.entries(choices);
    if (entries.length > 0) {
      choicesList.innerHTML = "";
      entries.forEach(([key, text]) => {
        const row = document.createElement("div");
        row.className = "choice-row";
        if (data.predicted_choice && data.predicted_choice === key) {
          row.classList.add("choice-row--active");
        }
        row.innerHTML = `<span class="choice-key">${escapeHtml(key)})</span><span>${escapeHtml(text)}</span>`;
        choicesList.appendChild(row);
      });
      choicesPreview.classList.remove("hidden");
    } else {
      choicesPreview.classList.add("hidden");
    }
  }

  // Event Listeners
  maxTokensSlider.addEventListener("input", () => {
    maxTokensVal.textContent = maxTokensSlider.value;
  });
  tempSlider.addEventListener("input", () => {
    tempVal.textContent = Number(tempSlider.value).toFixed(2);
  });
  topPSlider.addEventListener("input", () => {
    topPVal.textContent = Number(topPSlider.value).toFixed(2);
  });

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer && e.dataTransfer.files.length > 0) {
      handleUpload(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files.length > 0) {
      handleUpload(fileInput.files[0]);
      fileInput.value = "";
    }
  });

  prevQBtn.addEventListener("click", () => {
    if (uploadedIndex > 0) {
      uploadedIndex -= 1;
      questionInput.value = uploadedQuestions[uploadedIndex];
      updateMultiNav();
    }
  });

  nextQBtn.addEventListener("click", () => {
    if (uploadedIndex < uploadedQuestions.length - 1) {
      uploadedIndex += 1;
      questionInput.value = uploadedQuestions[uploadedIndex];
      updateMultiNav();
    }
  });

  solveBtn.addEventListener("click", solveQuestion);
  questionInput.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      solveQuestion();
    }
  });

  clearBtn.addEventListener("click", () => {
    questionInput.value = "";
    uploadedQuestions = [];
    uploadFeedback.classList.add("hidden");
    resultContent.classList.add("hidden");
    resultEmpty.classList.remove("hidden");
    copyBtn.classList.add("hidden");
    document.querySelectorAll(".example-card").forEach((el) => el.classList.remove("active"));
    questionInput.focus();
  });

  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(answerText.textContent || "");
      const old = copyBtn.textContent;
      copyBtn.textContent = "Kopyalandı";
      setTimeout(() => {
        copyBtn.textContent = old;
      }, 1500);
    } catch (_err) {
      // Clipboard fallback ignored silently
    }
  });

  loadHealth();
  loadExamples();
})();
