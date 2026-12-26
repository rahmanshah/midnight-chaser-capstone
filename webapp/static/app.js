"use strict";
const $ = (sel, root = document) => root.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const COLORS = { GO: "#3ddc97", BACKUP: "#ffb454", NO_GO: "#ff6b6b" };
const fmtNum = (v, d = 1) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
const fmtTime = (iso) => (iso ? new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "–");

async function api(path, options) {
  const res = await fetch(path, options);
  let data = {};
  try { data = await res.json(); } catch (e) { /* non-JSON error page */ }
  if (!res.ok) { const err = new Error(data.error || data.message || `Request failed (${res.status})`); err.data = data; throw err; }
  return data;
}

/* ---------- countdowns: first and last midnight of 2027 ---------- */
const FIRST = Date.UTC(2026, 11, 31, 10, 0, 0);   // 00:00 Jan 1 in UTC+14 (Kiritimati)
const LAST = Date.UTC(2027, 0, 1, 11, 0, 0);      // 00:00 Jan 1 in UTC-11 (Pago Pago)
function countdown(target) {
  const ms = target - Date.now();
  if (ms <= 0) return "midnight has passed";
  const s = Math.floor(ms / 1000), d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  return `${d}d ${String(h).padStart(2, "0")}h ${String(m).padStart(2, "0")}m ${String(s % 60).padStart(2, "0")}s`;
}
function tick() { $("#cd-first").textContent = countdown(FIRST); $("#cd-last").textContent = countdown(LAST); }
tick(); setInterval(tick, 1000);

/* ---------- state ---------- */
let cities = [];
let sort = { key: "risk_score", dir: 1 };
let map, markers = {};

/* ---------- map (Leaflet; plain SVG fallback if the CDN is blocked) ---------- */
function drawMap() {
  if (typeof L === "undefined") return drawFallbackMap();
  if (!map) {
    map = L.map("map", { minZoom: 0, maxZoom: 6, zoomSnap: 0.25 });
    map.fitBounds([[-50, -175], [65, 180]]);
    map.attributionControl.addAttribution("Land: Natural Earth");
    drawLand();
  }
  Object.values(markers).forEach((m) => m.remove());
  markers = {};
  cities.forEach((c) => {
    if (c.latitude == null || c.longitude == null) return;
    const m = L.circleMarker([c.latitude, c.longitude], { radius: 8, color: "#0b1020", weight: 1.5, fillColor: COLORS[c.risk_band], fillOpacity: 0.95 }).addTo(map);
    m.bindTooltip(`${c.city}: ${fmtNum(c.risk_score)} (${c.risk_band.replace("_", " ")})`);
    m.on("click", () => openCity(c.city));
    markers[c.city] = m;
  });
}
// Land outlines are served by the app itself: no map tile provider, so no API key or usage limit. Drawn in their own
// pane so that they stay under the city dots however late the file arrives.
function drawLand() {
  map.createPane("land").style.zIndex = 250;
  fetch("/static/land.geo.json")
    .then((r) => r.json())
    .then((land) => L.geoJSON(land, { pane: "land", interactive: false, style: { color: "#3a4a7d", weight: 1, fillColor: "#1d2a52", fillOpacity: 1 } }).addTo(map))
    .catch(() => {});  // the dots still work without the outlines
}
function drawFallbackMap() {
  const W = 720, H = 360, el = $("#map");
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="100%" role="img" aria-label="Cities by longitude and latitude">`;
  for (let lon = -180; lon <= 180; lon += 30) svg += `<line x1="${(lon + 180) / 360 * W}" y1="0" x2="${(lon + 180) / 360 * W}" y2="${H}" stroke="#223" />`;
  for (let lat = -90; lat <= 90; lat += 30) svg += `<line x1="0" y1="${(90 - lat) / 180 * H}" x2="${W}" y2="${(90 - lat) / 180 * H}" stroke="#223" />`;
  cities.forEach((c) => {
    if (c.latitude == null) return;
    svg += `<circle cx="${(c.longitude + 180) / 360 * W}" cy="${(90 - c.latitude) / 180 * H}" r="6" fill="${COLORS[c.risk_band]}" stroke="#0b1020" style="cursor:pointer" data-city="${esc(c.city)}"><title>${esc(c.city)}: ${fmtNum(c.risk_score)}</title></circle>`;
  });
  el.innerHTML = svg + "</svg>";
  el.querySelectorAll("circle").forEach((n) => n.addEventListener("click", () => openCity(n.dataset.city)));
}

/* ---------- KPIs, table, impact ---------- */
function renderKpis(data) {
  $("#k-go").textContent = data.counts.GO; $("#k-backup").textContent = data.counts.BACKUP; $("#k-nogo").textContent = data.counts.NO_GO;
  $("#k-snap").textContent = `${fmtTime(data.latest_snapshot)} · ${data.snapshots} snapshot${data.snapshots === 1 ? "" : "s"} collected`;
}
function renderTable() {
  const text = $("#filter-text").value.trim().toLowerCase(), band = $("#filter-band").value;
  const rows = cities.filter((c) => (!band || c.risk_band === band) && (!text || `${c.city} ${c.country}`.toLowerCase().includes(text)));
  rows.sort((a, b) => {
    const x = a[sort.key], y = b[sort.key];
    if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
    return (typeof x === "number" ? x - y : String(x).localeCompare(String(y))) * sort.dir;
  });
  $("#city-table tbody").innerHTML = rows.map((c) => {
    const ch = c.n_snapshots >= 2 && c.score_change != null ? c.score_change : null;
    const change = ch === null ? '<span class="muted">–</span>' : `<span class="${ch > 0 ? "up" : ch < 0 ? "down" : "muted"}">${ch > 0 ? "▲" : ch < 0 ? "▼" : "•"} ${fmtNum(Math.abs(ch))}</span>`;
    return `<tr data-city="${esc(c.city)}"><td>${esc(c.city)} <span class="sub">${esc(c.country)}</span></td><td class="num">${fmtNum(c.risk_score)}</td>` +
      `<td><span class="band ${esc(c.risk_band)}">${esc(c.risk_band.replace("_", " "))}</span></td><td>${esc(c.main_driver)}</td><td class="num">${change}</td></tr>`;
  }).join("") || '<tr><td colspan="5" class="muted">No cities match.</td></tr>';
}
function renderImpact() {
  const budget = Math.max(0, Number($("#budget").value) || 0);
  const n = (b) => cities.filter((c) => c.risk_band === b).length;
  const money = (v) => new Intl.NumberFormat("en", { style: "currency", currency: "EUR", maximumFractionDigits: 0 }).format(v);
  $("#impact-out").innerHTML = ["NO_GO", "BACKUP", "GO"].map((b) =>
    `<div><span class="band ${b}">${b.replace("_", " ")}</span><span class="big">${money(n(b) * budget)}</span>${n(b)} cities × ${money(budget)}</div>`).join("") +
    `<p class="muted" style="grid-column:1/-1">The NO GO and BACKUP rows are the budget where a plan B or a go/no-go call matters most right now.</p>`;
}
async function loadCities() {
  const data = await api("/api/cities");
  cities = data.cities; renderKpis(data); renderTable(); renderImpact(); drawMap();
}

/* ---------- city drawer ---------- */
async function openCity(name) {
  const body = $("#drawer-body"); body.innerHTML = '<p class="muted">Loading…</p>';
  const dlg = $("#drawer"); if (!dlg.open) dlg.showModal();
  try {
    const d = await api(`/api/city/${encodeURIComponent(name)}`);
    const r = d.risk, ch = d.change;
    const change = ch.found && ch.n_snapshots >= 2
      ? `Moved from ${fmtNum(ch.first_score)} to ${fmtNum(ch.latest_score)} over ${ch.n_snapshots} snapshots (swing ${fmtNum(ch.score_swing)}${ch.band_changed ? ", band changed" : ""}).`
      : "Only one snapshot so far, so no change to report yet.";
    const trad = d.traditions.found
      ? d.traditions.passages.map((p) => `<blockquote>${esc(p.text)}<div class="sub">${p.about.startsWith("the city") ? "About the city" : "About the country only"} · <a href="${esc(p.source_url)}" target="_blank" rel="noopener noreferrer">${esc(p.source_title)}</a> · ${esc(p.license)}</div></blockquote>`).join("")
      : '<p class="muted">No relevant tradition text found for this city. Nothing is made up here.</p>';
    const hist = d.decisions.decisions.length
      ? d.decisions.decisions.map((x) => `<div class="decision ${x.is_superseded ? "old" : ""}"><span class="band ${esc(x.decision)}">${esc(x.decision.replace("_", " "))}</span><span class="tagpill">${esc(x.decided_by)}</span>${x.is_superseded ? '<span class="tagpill">superseded</span>' : ""} <span class="sub">${esc(fmtTime(x.created_at))}</span><div>${esc(x.reasoning)}</div></div>`).join("")
      : '<p class="muted">No decision recorded yet.</p>';
    body.innerHTML = `<h3>${esc(r.city)} <span class="sub">${esc(r.country)} · ${esc(r.timezone)}</span></h3>
      <p><span class="band ${esc(r.risk_band)}">${esc(r.risk_band.replace("_", " "))}</span> score <b>${fmtNum(r.risk_score)}</b>, main driver <b>${esc(r.main_driver)}</b></p>
      <div class="facts"><div>Temperature<b>${fmtNum(r.midnight_temperature_c)} °C</b></div><div>Rain<b>${fmtNum(r.midnight_precipitation_mm)} mm</b></div><div>Cloud<b>${fmtNum(r.midnight_cloud_cover_pct, 0)} %</b></div>
      <div>Wind gusts<b>${fmtNum(r.midnight_wind_gusts_kmh, 0)} km/h</b></div><div>Visibility<b>${r.midnight_visibility_m == null ? "–" : fmtNum(r.midnight_visibility_m / 1000, 1) + " km"}</b></div><div>Snapshot<b>${esc(fmtTime(r.snapshot_ts))}</b></div></div>
      <h4>Forecast change</h4><p>${esc(change)}</p>
      <h4>New Year traditions</h4>${trad}
      <h4>Decisions</h4>${hist}
      <h4>Record your own decision</h4>
      <form class="decide" id="decide-form"><select name="decision"><option>GO</option><option>BACKUP</option><option>NO_GO</option></select>
      <textarea name="reasoning" placeholder="Why? (at least a sentence)" required minlength="25"></textarea><input name="backup_plan" placeholder="Backup plan (optional)">
      <button type="submit">Save decision</button><div id="decide-msg" class="sub"></div></form>`;
    $("#decide-form").addEventListener("submit", async (e) => {
      e.preventDefault(); const f = new FormData(e.target), msg = $("#decide-msg");
      try {
        const out = await api("/api/decision", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ city: r.city, decision: f.get("decision"), reasoning: f.get("reasoning"), backup_plan: f.get("backup_plan") }) });
        msg.textContent = out.override ? "Saved (this overrides the score's band)." : "Saved."; loadDecisions(); setTimeout(() => openCity(r.city), 700);
      } catch (err) { msg.innerHTML = `<span class="err">${esc(err.message)}</span>`; }
    });
  } catch (err) { body.innerHTML = `<p class="err">${esc(err.message)}</p>`; }
}

/* ---------- decision log ---------- */
async function loadDecisions() {
  const el = $("#decision-list");
  try {
    const { decisions } = await api("/api/decisions");
    el.innerHTML = decisions.length ? decisions.map((x) => `<div class="decision ${x.is_superseded ? "old" : ""}"><b>${esc(x.city)}</b> <span class="band ${esc(x.decision)}">${esc(x.decision.replace("_", " "))}</span>` +
      `<span class="tagpill">${esc(x.decided_by)}</span>${x.decision !== x.risk_band ? '<span class="tagpill">override of ' + esc(x.risk_band) + "</span>" : ""}${x.is_superseded ? '<span class="tagpill">superseded</span>' : ""}` +
      ` <span class="sub">score ${fmtNum(x.risk_score)} · ${esc(fmtTime(x.created_at))}</span><div>${esc(x.reasoning)}</div>${x.backup_plan ? `<div class="sub">Backup plan: ${esc(x.backup_plan)}</div>` : ""}</div>`).join("")
      : '<p class="muted">No decisions yet. Ask the agent to decide one, or open a city and record your own.</p>';
  } catch (err) { el.innerHTML = `<p class="err">${esc(err.message)}</p>`; }
}

/* ---------- chat ---------- */
const history = [];
// The model sometimes writes **bold** or *italic*. Build real elements for those two; everything else stays plain text
// (text nodes only, so a reply can never inject HTML).
function addFormatted(div, text) {
  text = text.replace(/^(\s*)[*-] /gm, "$1• ");  // list markers
  text.split(/(\*\*[^*\n]+\*\*|\*[^*\s][^*\n]*\*)/).forEach((part, i) => {
    if (i % 2 === 0) return div.appendChild(document.createTextNode(part));
    const bold = part.startsWith("**"), el = document.createElement(bold ? "strong" : "em");
    el.textContent = part.slice(bold ? 2 : 1, bold ? -2 : -1);
    div.appendChild(el);
  });
}
function addMsg(role, text, used, sources) {
  const div = document.createElement("div"); div.className = `msg ${role}`;
  if (role === "bot") addFormatted(div, text); else div.textContent = text;
  if (used && used.length) {
    const u = document.createElement("div"); u.className = "used";
    used.forEach((t) => { const s = document.createElement("span"); s.textContent = t.name + (t.ok ? "" : " (error)");
      if (t.name === "record_decision") s.className = "write"; if (!t.ok) s.className = "bad"; u.appendChild(s); });
    div.appendChild(u);
  }
  if (sources && sources.length) {   // the passages the answer was built from, so a reader can check it
    const s = document.createElement("div"); s.className = "sources"; s.append("Sources: ");
    sources.filter((x) => /^https:\/\//.test(x.url || "")).forEach((x, i) => {
      if (i) s.append(" · ");
      const a = document.createElement("a"); a.href = x.url; a.target = "_blank"; a.rel = "noopener noreferrer"; a.textContent = x.title || x.url; s.appendChild(a);
      s.append(x.about && x.about.startsWith("the country") ? " (country only)" : "");
    });
    div.appendChild(s);
  }
  $("#log").appendChild(div); $("#log").scrollTop = $("#log").scrollHeight; return div;
}
async function ask(text) {
  if (!text.trim()) return;
  addMsg("user", text); history.push({ role: "user", content: text });
  const pending = addMsg("bot", "Thinking…"), btn = $("#chat-send"); btn.disabled = true;
  try {
    const out = await api("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ messages: history }) });
    pending.remove(); addMsg("bot", out.reply, out.tools_used, out.sources); history.push({ role: "assistant", content: out.reply });
    if (out.tools_used.some((t) => t.name === "record_decision")) loadDecisions();
  } catch (err) { pending.remove(); addMsg("bot", err.message); history.pop(); }
  finally { btn.disabled = false; }
}
$("#chat-form").addEventListener("submit", (e) => { e.preventDefault(); const i = $("#chat-input"); const t = i.value; i.value = ""; ask(t); });
["Which 5 cities have the best midnight weather?", "How did Helsinki's forecast change?", "What are the New Year traditions in Edinburgh?", "Which cities moved the most since the first forecast?"]
  .forEach((q) => { const b = document.createElement("button"); b.type = "button"; b.textContent = q; b.addEventListener("click", () => ask(q)); $("#suggestions").appendChild(b); });
addMsg("bot", "Hi! I can look up any of the 64 cities, compare forecasts, share New Year traditions and save a go / backup / no-go decision with a reason. What would you like to know?");

/* ---------- wiring ---------- */
document.querySelectorAll("[data-sort]").forEach((th) => th.addEventListener("click", () => {
  sort = { key: th.dataset.sort, dir: sort.key === th.dataset.sort ? -sort.dir : 1 }; renderTable(); }));
$("#filter-text").addEventListener("input", renderTable); $("#filter-band").addEventListener("change", renderTable);
$("#city-table tbody").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-city]"); if (tr) openCity(tr.dataset.city); });
$("#budget").addEventListener("input", renderImpact);
document.querySelectorAll(".tabbar button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tabbar button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
  document.querySelectorAll(".tabpane").forEach((p) => { p.hidden = p.id !== `tab-${b.dataset.tab}`; });
  if (b.dataset.tab === "decisions") loadDecisions();
}));
loadCities().catch((err) => { $("#k-snap").textContent = err.message; });
setInterval(() => loadCities().catch(() => {}), 5 * 60 * 1000);
