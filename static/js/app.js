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
    errorBox.style.display = "none";

    const payload = {
      budget: document.getElementById("budget").value,
      primary_genre: document.getElementById("primary_genre").value,
      runtime: document.getElementById("runtime").value,
      original_language: document.getElementById("original_language").value,
      production_country: document.getElementById("production_country").value,
      release_month: document.getElementById("release_month").value,
      release_year: document.getElementById("release_year").value,
      genre_count: document.getElementById("genre_count").value,
      cast_count: document.getElementById("cast_count").value,
      crew_count: document.getElementById("crew_count").value,
      production_company_count: document.getElementById("production_company_count").value,
      model: document.getElementById("model_select").value,
    };

    const clientErrors = [];
    if (!payload.budget || Number(payload.budget) < 1000) {
      clientErrors.push("Informe um orçamento válido (mínimo US$ 1.000).");
    }
    if (!payload.primary_genre) clientErrors.push("Selecione o gênero principal.");
    if (!payload.runtime || Number(payload.runtime) < 20 || Number(payload.runtime) > 400) {
      clientErrors.push("Informe uma duração válida entre 20 e 400 minutos.");
    }
    if (!payload.original_language) clientErrors.push("Selecione o idioma original.");
    if (!payload.production_country) clientErrors.push("Selecione o país de produção.");
    if (!payload.release_month) clientErrors.push("Selecione o mês de lançamento.");
    if (!payload.release_year || Number(payload.release_year) < 1915 || Number(payload.release_year) > 2035) {
      clientErrors.push("Informe um ano de lançamento entre 1915 e 2035.");
    }

    if (clientErrors.length > 0) {
      errorBox.style.display = "block";
      errorBox.innerHTML = "<strong>Verifique os campos:</strong><br>" + clientErrors.join("<br>");
      return;
    }

    const submitBtn = document.getElementById("submitPredictBtn");
    submitBtn.disabled = true;
    submitBtn.textContent = "Classificando...";

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();

      if (!response.ok) {
        const msgs = data.errors ? data.errors.join("<br>") : (data.error || "Erro ao classificar.");
        errorBox.style.display = "block";
        errorBox.innerHTML = msgs;
        return;
      }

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
    } catch (err) {
      errorBox.style.display = "block";
      errorBox.textContent = "Falha de comunicação com o servidor Flask.";
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Classificar filme";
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
