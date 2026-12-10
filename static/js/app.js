document.addEventListener("DOMContentLoaded", () => {
  // Menu mobile
  const navToggle = document.getElementById("navToggle");
  const mainNav = document.getElementById("mainNav");
  if (navToggle && mainNav) {
    navToggle.addEventListener("click", () => {
      const isOpen = mainNav.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", String(isOpen));
    });
  }

  // --- Laboratório de Previsões ---
  const predictForm = document.getElementById("predictForm");
  if (predictForm) {
    initLaboratory();
  }

  // --- Estudos de Bilheteria ---
  const applyStudyBtn = document.getElementById("applyStudyFilterBtn");
  if (applyStudyBtn) {
    initBoxOfficeStudies(applyStudyBtn);
  }
});

function formatUSD(value) {
  return "US$ " + Math.round(Number(value)).toLocaleString("pt-BR");
}

function getFormValue(form, name) {
  const field = form.elements.namedItem(name);
  return field ? field.value : "";
}

function buildPredictionPayload(form) {
  return {
    budget: getFormValue(form, "budget"),
    primary_genre: getFormValue(form, "primary_genre"),
    runtime: getFormValue(form, "runtime"),
    original_language: getFormValue(form, "original_language"),
    production_country: getFormValue(form, "production_country"),
    release_month: getFormValue(form, "release_month"),
    release_year: getFormValue(form, "release_year"),
    genre_count: getFormValue(form, "genre_count"),
    cast_count: getFormValue(form, "cast_count"),
    crew_count: getFormValue(form, "crew_count"),
    production_company_count: getFormValue(form, "production_company_count"),
    model: getFormValue(form, "model") || "compare",
  };
}

function validatePredictionPayload(payload) {
  const errors = [];
  const budget = Number(payload.budget);
  const runtime = Number(payload.runtime);
  const releaseMonth = Number(payload.release_month);
  const releaseYear = Number(payload.release_year);

  if (!payload.budget || budget < 1000 || budget > 1000000000) {
    errors.push("Informe um orçamento válido entre US$ 1.000 e US$ 1.000.000.000.");
  }
  if (!payload.primary_genre) errors.push("Selecione o gênero principal.");
  if (!payload.runtime || runtime < 20 || runtime > 400) {
    errors.push("Informe uma duração válida entre 20 e 400 minutos.");
  }
  if (!payload.original_language) errors.push("Selecione o idioma original.");
  if (!payload.production_country) errors.push("Selecione o país de produção.");
  if (!payload.release_month || releaseMonth < 1 || releaseMonth > 12) {
    errors.push("Selecione um mês de lançamento válido.");
  }
  if (!payload.release_year || releaseYear < 1915 || releaseYear > 2035) {
    errors.push("Informe um ano de lançamento entre 1915 e 2035.");
  }
  return errors;
}

async function requestPrediction(form, errorBox, submitBtn, statusEl, idleText, loadingText) {
  errorBox.style.display = "none";
  errorBox.textContent = "";
  const payload = buildPredictionPayload(form);
  const clientErrors = validatePredictionPayload(payload);

  if (clientErrors.length > 0) {
    errorBox.style.display = "block";
    errorBox.textContent = "Verifique os campos:\n" + clientErrors.join("\n");
    return null;
  }

  submitBtn.disabled = true;
  submitBtn.textContent = loadingText;
  form.setAttribute("aria-busy", "true");
  if (statusEl) statusEl.style.display = "block";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();

    if (!response.ok) {
      const messages = Array.isArray(data.errors)
        ? data.errors.join("\n")
        : (data.error || "O servidor não conseguiu analisar os dados informados.");
      errorBox.style.display = "block";
      errorBox.textContent = messages;
      return null;
    }

    if (!data.predictions || !data.consensus) {
      errorBox.style.display = "block";
      errorBox.textContent = "A resposta recebida não contém os resultados esperados. Tente novamente.";
      return null;
    }
    return data;
  } catch (error) {
    errorBox.style.display = "block";
    errorBox.textContent = "Não foi possível comunicar com o servidor. Verifique a conexão e tente novamente.";
    return null;
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = idleText;
    form.removeAttribute("aria-busy");
    if (statusEl) statusEl.style.display = "none";
  }
}

function initLaboratory() {
  const form = document.getElementById("predictForm");
  const errorBox = document.getElementById("formErrors");
  const placeholder = document.getElementById("predictionPlaceholder");
  const outputWrap = document.getElementById("predictionOutput");
  const consensusBox = document.getElementById("consensusBox");
  const cardsWrap = document.getElementById("predictionCards");
  const profileBody = document.getElementById("profileTableBody");
  const exampleBanner = document.getElementById("exampleBanner");
  const clearBtn = document.getElementById("clearFormBtn");
  const pinScenarioBtn = document.getElementById("pinScenarioBtn");
  const scenarioCard = document.getElementById("scenarioComparisonCard");
  const scenarioBody = document.getElementById("scenarioTableBody");
  const scenarioDiffNote = document.getElementById("scenarioDiffNote");
  const clearScenarioBtn = document.getElementById("clearScenarioBtn");

  let lastResult = null;
  let scenarioA = null;

  document.querySelectorAll(".example-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ex = JSON.parse(btn.dataset.example);
      document.getElementById("budget").value = ex.budget;
      document.getElementById("primary_genre").value = ex.primary_genre;
      document.getElementById("runtime").value = ex.runtime;
      document.getElementById("original_language").value = ex.original_language;
      document.getElementById("production_country").value = ex.production_country;
      document.getElementById("release_month").value = ex.release_month;
      document.getElementById("release_year").value = ex.release_year;
      document.getElementById("genre_count").value = ex.genre_count;
      document.getElementById("cast_count").value = ex.cast_count;
      document.getElementById("crew_count").value = ex.crew_count;
      document.getElementById("production_company_count").value = ex.production_company_count;

      exampleBanner.style.display = "block";
      exampleBanner.className = "alert-box";
      exampleBanner.innerHTML =
        `<strong>Exemplo real carregado:</strong> ${ex.title} (${ex.release_year}) — ` +
        `Orçamento: ${formatUSD(ex.budget)} | Receita histórica: ${formatUSD(ex.revenue)} | ` +
        `ROI real: <strong>${ex.roi}x (${ex.actual_label})</strong>.`;
      errorBox.style.display = "none";
    });
  });

  clearBtn.addEventListener("click", () => {
    form.reset();
    exampleBanner.style.display = "none";
    errorBox.style.display = "none";
    outputWrap.style.display = "none";
    placeholder.style.display = "block";
    pinScenarioBtn.disabled = true;
    lastResult = null;
  });

  pinScenarioBtn.addEventListener("click", () => {
    if (!lastResult) return;
    scenarioA = JSON.parse(JSON.stringify(lastResult));
    renderScenarioComparison(scenarioA, lastResult, scenarioCard, scenarioBody, scenarioDiffNote);
  });

  clearScenarioBtn.addEventListener("click", () => {
    scenarioA = null;
    scenarioCard.style.display = "none";
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const submitBtn = document.getElementById("submitPredictBtn");
    const data = await requestPrediction(
      form,
      errorBox,
      submitBtn,
      null,
      "Classificar filme",
      "Classificando..."
    );
    if (!data) return;

    lastResult = data;
    pinScenarioBtn.disabled = false;
    placeholder.style.display = "none";
    outputWrap.style.display = "block";

    // Consenso
    consensusBox.textContent = data.consensus.summary;
    consensusBox.className = "alert-box " + (
      data.consensus.status === "unanimous_success"
        ? "success"
        : (data.consensus.status === "unanimous_low" ? "error" : "")
    );

    // Cartões de cada modelo
    cardsWrap.innerHTML = "";
    Object.values(data.predictions).forEach((pred) => {
      const isSuccess = pred.predicted_class === 1;
      const badgeClass = isSuccess ? "badge-success" : "badge-low";
      const fillClass = isSuccess ? "" : "low";
      const successProb = pred.probabilities.commercial_success;
      const lowProb = pred.probabilities.low_return;
      const detailsList = pred.explanation.details
        .map((item) => `<li>${item}</li>`)
        .join("");

      const card = document.createElement("article");
      card.className = "editorial-card " + (isSuccess ? "highlight-olive" : "highlight-wine");
      card.innerHTML = `
          <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; margin-bottom:0.4rem;">
            <span class="kicker" style="margin:0;">${pred.is_extra ? "Algoritmo Adicional" : "Modelo"}</span>
            <span class="badge ${badgeClass}">${pred.predicted_label}</span>
          </div>
          <h3 style="margin-bottom:0.6rem;">${pred.model_name}</h3>
          <div style="font-size:0.86rem;">
            <div style="display:flex; justify-content:space-between;">
              <span>Prob. Sucesso comercial</span>
              <strong>${successProb.toFixed(1)}%</strong>
            </div>
            <div class="prob-bar-track">
              <div class="prob-bar-fill ${fillClass}" style="width:${successProb}%;"></div>
            </div>
            <div style="display:flex; justify-content:space-between; color:var(--ink-muted); font-size:0.8rem;">
              <span>Prob. Baixo retorno</span>
              <span>${lowProb.toFixed(1)}%</span>
            </div>
          </div>
          <hr style="border:0; border-top:1px solid var(--border); margin:0.8rem 0;">
          <div style="font-size:0.84rem;">
            <strong>${pred.explanation.mechanism}</strong>
            <p style="margin:0.35rem 0; color:var(--ink-muted);">${pred.explanation.summary}</p>
            <ul style="margin:0.35rem 0 0; padding-left:1.1rem; color:var(--ink-muted); font-size:0.8rem;">
              ${detailsList}
            </ul>
          </div>
      `;
      cardsWrap.appendChild(card);
    });

    // Perfil de produção
    profileBody.innerHTML = "";
    (data.production_profile || []).forEach((row) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
          <td><strong>${row.attribute}</strong></td>
          <td>${row.user_value}</td>
          <td>${row.reference}</td>
          <td>${row.position}</td>
      `;
      profileBody.appendChild(tr);
    });

    if (scenarioA) {
      renderScenarioComparison(scenarioA, data, scenarioCard, scenarioBody, scenarioDiffNote);
    }
  });
}

function renderScenarioComparison(scenA, scenB, card, tbody, noteEl) {
  card.style.display = "block";
  noteEl.textContent =
    `Cenário A: ${scenA.input.primary_genre}, ${formatUSD(scenA.input.budget)}, ${scenA.input.runtime} min ` +
    `| Cenário B: ${scenB.input.primary_genre}, ${formatUSD(scenB.input.budget)}, ${scenB.input.runtime} min.`;

  tbody.innerHTML = "";
  const keys = Object.keys(scenB.predictions);
  keys.forEach((key) => {
    const pA = scenA.predictions[key];
    const pB = scenB.predictions[key];
    if (!pA || !pB) return;
    const diff = pB.probabilities.commercial_success - pA.probabilities.commercial_success;
    const sign = diff >= 0 ? "+" : "";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${pB.short_name}</strong></td>
      <td>${pA.predicted_label} (${pA.probabilities.commercial_success.toFixed(1)}%)</td>
      <td>${pB.predicted_label} (${pB.probabilities.commercial_success.toFixed(1)}%)</td>
      <td><strong>${sign}${diff.toFixed(2)} p.p.</strong></td>
    `;
    tbody.appendChild(tr);
  });
}

function initBoxOfficeStudies(applyBtn) {
  const genreEl = document.getElementById("studyGenre");
  const decadeEl = document.getElementById("studyDecade");
  const statusEl = document.getElementById("studyStatus");

  async function refreshStats() {
    const params = new URLSearchParams({
      genre: genreEl.value,
      decade: decadeEl.value,
      status: statusEl.value,
    });
    const res = await fetch("/api/boxoffice-stats?" + params.toString());
    if (!res.ok) return;
    const data = await res.json();

    document.getElementById("studyCount").textContent = data.count;
    document.getElementById("studySuccessRate").textContent = data.success_rate_pct.toFixed(1) + "%";
    document.getElementById("studyMedBudget").textContent = data.count ? formatUSD(data.median_budget) : "—";
    document.getElementById("studyMedRevenue").textContent = data.count
      ? `${formatUSD(data.median_revenue)} (${data.median_roi}x)`
      : "—";

    const wrap = document.getElementById("studyTopMoviesWrap");
    const tbody = document.getElementById("studyTopMoviesBody");
    if (data.top_movies && data.top_movies.length > 0) {
      wrap.style.display = "block";
      tbody.innerHTML = data.top_movies
        .map(
          (m) => `
          <tr>
            <td><strong>${m.title}</strong></td>
            <td>${m.year}</td>
            <td>${m.genre}</td>
            <td>${formatUSD(m.budget)}</td>
            <td>${formatUSD(m.revenue)}</td>
            <td><strong>${m.roi}x</strong></td>
          </tr>`
        )
        .join("");
    } else {
      wrap.style.display = "none";
    }
  }

  applyBtn.addEventListener("click", refreshStats);
  refreshStats();
}
