const $ = (id) => document.getElementById(id);
const API_KEY = "shopfast-dev-key-2026";
const state = { user: "", metricsLoaded: false };

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

async function api(path) {
  const response = await fetch("/api" + path, {
    headers: { "X-API-Key": API_KEY }
  });
  if (response.status === 401) throw new Error("Acceso denegado (401): API Key inválida.");
  if (response.status === 429) throw new Error("Demasiadas solicitudes (429): Rate limit activado por Nginx.");
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error("El servidor devolvió una respuesta no JSON.");
  }
  if (!response.ok) throw new Error(data.detail ?? "Error HTTP " + response.status);
  return data;
}

const fmt = (p) =>
  p === null || p === undefined
    ? "Sin precio registrado"
    : "Precio observado: " + Number(p).toFixed(2) + " (moneda no indicada)";

const fmtInt = (n) => (n === null || n === undefined ? "–" : Number(n).toLocaleString("es-CL"));
const fmtMetric = (n) => (n === null || n === undefined ? "–" : Number(n).toFixed(4));

function message(text) {
  $("error").textContent = text;
  $("error").hidden = !text;
}

function choose(uid) {
  $("userId").value = uid;
  state.user = uid;
  recommend();
}

function renderResults(data) {
  $("counter").textContent = data.recommendations.length;
  $("summary").textContent =
    "Cliente " + data.user_id + " · " + data.observed_products + " productos observados" +
    (data.warning ? " · Historial escaso" : "");
  $("results").classList.remove("empty");
  $("results").innerHTML =
    data.recommendations.map((item) => `
      <div class="item" data-product="${esc(item.product_id)}" tabindex="0" role="button" aria-label="Consultar producto ${esc(item.product_id)}">
        <span class="rank">${item.rank}</span>
        <div>
          <div class="product-title">Producto ${esc(item.product_id)} · ${esc(item.brand || "Marca no registrada")}</div>
          <div class="product-meta">${esc(item.category || "Categoría no registrada")} · ${esc(fmt(item.price_recorded))}</div>
          ${item.reason ? `<div class="reason-badge">💡 ${esc(item.reason)}</div>` : ""}
        </div>
        <div class="score">
          ${item.estimated_score.toFixed(3)}
          <div class="bar"><div class="fill" style="width:${Math.max(0, Math.min(100, ((item.estimated_score - 1) / 2) * 100))}%"></div></div>
        </div>
      </div>`).join("") || "<p>No quedan productos nuevos para recomendar.</p>";

  document.querySelectorAll(".item[data-product]").forEach((el) => {
    const act = () => { $("productId").value = el.dataset.product; predict(); };
    el.addEventListener("click", act);
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); act(); }
    });
  });
}

function renderHistory(data) {
  $("history").classList.remove("empty");
  $("history").innerHTML =
    `<div class="micro">Se muestran ${data.items.length} de ${data.total} productos observados.</div>` +
    data.items.map((item) => `
      <div class="history-row">
        <div>
          <b>Producto ${esc(item.product_id)}</b>
          <small>${esc(item.brand || "Sin marca")} · ${esc(item.category || "Sin categoría")}</small>
        </div>
        <span class="pill">${esc(item.event)} · ${item.observed_score}</span>
      </div>`).join("");
}

async function recommend() {
  const uid = $("userId").value.trim();
  if (!uid) {
    message("Selecciona un cliente de ejemplo o escribe un user_id.");
    return;
  }
  state.user = uid;
  message("");
  $("recommendBtn").disabled = true;
  $("recommendBtn").textContent = "Calculando...";
  try {
    const [rec, hist] = await Promise.all([
      api("/users/" + encodeURIComponent(uid) + "/recommendations?top_n=" + $("topN").value),
      api("/users/" + encodeURIComponent(uid) + "/history?limit=20")
    ]);
    renderResults(rec);
    renderHistory(hist);
  } catch (error) {
    message(error.message);
    $("results").innerHTML = "No hay ranking disponible para este cliente.";
    $("history").innerHTML = "Sin historial recuperable.";
    $("counter").textContent = "–";
  } finally {
    $("recommendBtn").disabled = false;
    $("recommendBtn").textContent = "Generar recomendaciones";
  }
}

async function predict() {
  const uid = $("userId").value.trim();
  const pid = $("productId").value.trim();
  if (!uid || !pid) {
    $("prediction").textContent = "Escribe un usuario y un producto.";
    return;
  }
  $("predictBtn").disabled = true;
  $("prediction").classList.remove("empty");
  $("prediction").textContent = "Consultando modelo...";
  try {
    const data = await api("/users/" + encodeURIComponent(uid) + "/products/" + encodeURIComponent(pid) + "/prediction");
    $("prediction").innerHTML = `
      <strong>${data.estimated_score.toFixed(4)} / 3</strong>
      <p>Producto ${esc(pid)} · ${esc(data.product.brand || "Marca no registrada")}</p>
      <p class="${data.previously_observed ? "observed" : ""}">
        ${data.previously_observed
          ? "Ya observado por este cliente (valor histórico " + data.observed_score + ")."
          : "Sin interacción previa registrada para este par."}
      </p>
      <p class="micro">${esc(data.meaning)}</p>`;
  } catch (error) {
    $("prediction").textContent = error.message;
  } finally {
    $("predictBtn").disabled = false;
  }
}

async function loadMetrics() {
  if (state.metricsLoaded) return;
  $("metricsError").hidden = true;
  try {
    const info = await api("/model/info");
    const m = info.metrics_holdout_20pct || {};
    const cm = m.confusion_matrix || {};
    const hp = info.hyperparameters || {};
    const ds = info.dataset || {};

    $("m-rmse").textContent = fmtMetric(m.rmse);
    $("m-mae").textContent = fmtMetric(m.mae);
    $("m-acc").textContent = fmtMetric(m.accuracy);
    $("m-prec").textContent = fmtMetric(m.precision);
    $("m-rec").textContent = fmtMetric(m.recall);
    $("m-f1").textContent = fmtMetric(m.f1_score);
    $("m-p10").textContent = fmtMetric(m.precision_at_10);
    $("m-r10").textContent = fmtMetric(m.recall_at_10);
    $("m-f10").textContent = fmtMetric(m.f1_at_10);

    $("cm-tp").textContent = fmtInt(cm.tp);
    $("cm-fp").textContent = fmtInt(cm.fp);
    $("cm-fn").textContent = fmtInt(cm.fn);
    $("cm-tn").textContent = fmtInt(cm.tn);

    $("modelMeta").innerHTML = `
      <div class="meta-item">Algoritmo<b>${esc(info.algorithm || "Surprise SVD")}</b></div>
      <div class="meta-item">Factores latentes<b>${esc(hp.n_factors ?? "50")}</b></div>
      <div class="meta-item">Épocas / Semilla<b>${esc(hp.n_epochs ?? "20")} / ${esc(hp.seed ?? "42")}</b></div>
      <div class="meta-item">Pares entrenados<b>${fmtInt(ds.total_pairs)}</b></div>
      <div class="meta-item">Clientes únicos<b>${fmtInt(ds.total_users)}</b></div>
      <div class="meta-item">Productos únicos<b>${fmtInt(ds.total_products)}</b></div>
      <div class="meta-item">Fecha entrenamiento (UTC)<b>${esc(info.created_utc ? info.created_utc.replace("T", " ").slice(0, 19) : "–")}</b></div>
    `;
    state.metricsLoaded = true;
  } catch (error) {
    $("metricsError").textContent = "No se pudieron cargar las métricas: " + error.message;
    $("metricsError").hidden = false;
  }
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-content").forEach((panel) => {
        panel.hidden = true;
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      $(btn.dataset.tab).hidden = false;
      if (btn.dataset.tab === "tab-metrics") loadMetrics();
    });
  });
}

async function init() {
  setupTabs();
  try {
    const health = await api("/health");
    $("status").textContent = health.model_loaded ? "API + SVD disponibles" : "Modelo sin cargar";
    $("status").className = health.model_loaded ? "status ok" : "status fail";
    const data = await api("/users/examples");
    $("examples").innerHTML = "";
    data.users.slice(0, 8).forEach(({ user_id, observed_products }, i) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      b.textContent = "Cliente " + (i + 1) + " (" + observed_products + ")";
      b.title = user_id;
      b.addEventListener("click", () => choose(user_id));
      $("examples").appendChild(b);
    });
  } catch (error) {
    $("status").textContent = "API no disponible";
    $("status").className = "status fail";
    message(error.message);
  }
}

$("recommendBtn").addEventListener("click", recommend);
$("predictBtn").addEventListener("click", predict);
$("userId").addEventListener("keydown", (e) => { if (e.key === "Enter") recommend(); });
$("productId").addEventListener("keydown", (e) => { if (e.key === "Enter") predict(); });
init();