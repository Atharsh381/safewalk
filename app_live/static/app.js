(() => {
"use strict";
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const store = { get(k, d) { try { return JSON.parse(localStorage.getItem("ps_" + k)) ?? d; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("ps_" + k, JSON.stringify(v)); } catch (e) {} } };
const S = { skipAsk: new Set(), cfg: null, map: null, me: null, from: null, to: null, when: null, res: null, sel: 0, nav: null, share: null,
  pick: null, reports: {}, showReports: true, layers: Object.assign({ hot: true, reports: true, lights: false, help: false, cctv: false }, store.get("layers", {}), { demo: false }), checkin: null, settings: store.get("settings", { myName: "", caller: "Amma" }),
  contacts: store.get("contacts", []) };
const STATIC = !!window.PEDSAFE_STATIC;   // GitHub Pages build: no server (no shared reports / live links)
const isDesk = () => matchMedia("(min-width:900px)").matches;
const km = m => m >= 1000 ? (m / 1000).toFixed(1) + " km" : Math.round(m) + " m";
const mins = s => Math.max(1, Math.round(s / 60)) + " min";
const ago = t => { const s = Date.now() / 1000 - t; return s < 90 ? "just now" : s < 3600 ? Math.round(s / 60) + " min ago" : s < 86400 ? Math.round(s / 3600) + " h ago" : Math.round(s / 86400) + " days ago"; };
const BAND = { good: "#16a34a", ok: "#f59e0b", poor: "#e11d48" };
const ICON = {
  share: '<svg viewBox="0 0 24 24" width="24" height="24"><circle cx="12" cy="10" r="3" fill="currentColor"/><path d="M12 21s7-6.2 7-11a7 7 0 1 0-14 0c0 4.8 7 11 7 11z" fill="none" stroke="currentColor" stroke-width="2"/></svg>',
  timer: '<svg viewBox="0 0 24 24" width="24" height="24"><circle cx="12" cy="13" r="8" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 9v4l3 2M9 2h6" stroke="currentColor" stroke-width="2" fill="none" stroke-linecap="round"/></svg>',
  call: '<svg viewBox="0 0 24 24" width="24" height="24"><path d="M6 3l3 1 1 4-2 1c1 2 3 4 5 5l1-2 4 1 1 3-2 3C10 19 5 14 3 6z" fill="currentColor"/></svg>',
  help: '<svg viewBox="0 0 24 24" width="24" height="24"><path d="M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6z" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 8v6M9 11h6" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
  flag: '<svg viewBox="0 0 24 24" width="24" height="24"><path d="M12 3 22 20H2z" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/><path d="M12 9v5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><circle cx="12" cy="17" r="1.2" fill="currentColor"/></svg>',
  people: '<svg viewBox="0 0 24 24" width="24" height="24"><circle cx="9" cy="8" r="3.5" fill="none" stroke="currentColor" stroke-width="2"/><path d="M2 20c1-4 4-6 7-6s6 2 7 6M16 4a3.5 3.5 0 0 1 0 7M18 14c2 1 3.5 3 4 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>',
};

// ================================================================== install as app
let installEvt = null;
addEventListener("beforeinstallprompt", e => { e.preventDefault(); installEvt = e; if (!S.nav && S.cfg) home(); });
const standalone = () => matchMedia("(display-mode: standalone)").matches || navigator.standalone;
if ("serviceWorker" in navigator) addEventListener("load", () => navigator.serviceWorker.register("sw.js").catch(() => {}));
function installTile() {
  if (standalone()) return "";
  const ios = /iphone|ipad|ipod/i.test(navigator.userAgent);
  if (installEvt) return `<button class="btn brand block" id="install" style="margin-top:12px">Install PedSafe app</button>`;
  if (ios) return `<p class="note">Install on iPhone: tap Share, then “Add to Home Screen”.</p>`;
  return "";
}

// ================================================================== boot
async function boot() {
  try { S.cfg = await (await fetch("/api/config")).json(); }
  catch (e) { S.cfg = { center: { lat: 12.9716, lng: 77.5946 }, helplines: [{ number: "112", label: "Emergency" }], report_categories: {} }; }
  S.map = await PMap.create($("map"), S.cfg.center);
  S.map.onClick(onMapClick);
  let t; S.map.onMoveEnd(() => { clearTimeout(t); t = setTimeout(() => { loadReports(); loadLayers(); }, 400); });
  wireChips(); $("howLink").onclick = e => { e.preventDefault(); howItWorks(); };
  new ResizeObserver(() => document.documentElement.style.setProperty("--sheetH", ($("sheet").offsetHeight) + "px")).observe($("sheet"));
  const placeSheet = () => { $("sheet").style.top = isDesk() ? Math.round($("top").getBoundingClientRect().bottom + 12) + "px" : ""; };
  new ResizeObserver(placeSheet).observe($("top")); addEventListener("resize", placeSheet);
  $("handle").onclick = () => { const s = $("sheet"); if (s.classList.contains("half")) { s.classList.remove("half"); s.classList.add("full"); return; } if (s.classList.contains("collapsed")) s.classList.remove("collapsed"); else if (s.classList.contains("full")) { s.classList.remove("full"); s.classList.add("collapsed"); } else s.classList.add("full"); };
  home(); locate(false, false); loadReports(); loadLayers();
  const q = new URLSearchParams(location.search);
  if (q.get("sos")) setTimeout(sos, 400); else if (q.get("share")) setTimeout(() => startShare("walking"), 400);
  wireSearch(); wireSOS();
  $("locate").onclick = () => locate(true, true);
  $("layersBtn").onclick = layers;
}

// ================================================================== location
let watchId = null;
function locate(center, ask) {
  if (!navigator.geolocation) { if (ask) toast("This browser cannot share location."); return; }
  if (watchId == null) {
    watchId = navigator.geolocation.watchPosition(p => onPos({ lat: p.coords.latitude, lng: p.coords.longitude, acc: p.coords.accuracy }, false),
      err => { if (ask || (S.nav && !S.nav.sim)) toast(err.code === 1 ? "Location permission is off. Allow it in your browser settings, or type your start point." : "Could not get your location (" + err.message + ")."); },
      { enableHighAccuracy: true, maximumAge: 5000, timeout: 20000 });
  }
  if (center && S.me) S.map.center(S.me, 16);
  else if (center) S._centerOnFix = true;
}
function onPos(p, simulated) {
  if (S.nav && S.nav.sim && !simulated) return;        // during a demo walk ignore real GPS
  const first = !S.me; S.me = p;
  S.map.marker("me", p, "me", { title: simulated ? "Simulated position" : "You" });
  if (first && !S.from && !S.res && $("areaBox")) loadArea({ lat: p.lat, lng: p.lng, name: "your location" });
  if (S._centerOnFix) { S._centerOnFix = false; S.map.center(p, 16); }
  if (!$("from").value && !S.from) $("from").placeholder = "Your location";
  if (S.nav) navUpdate(p);
  if (S.share) shareSend(false);
}

// ================================================================== search
function wireSearch() {
  for (const f of ["from", "to"]) {
    const el = $(f); let t;
    el.addEventListener("focus", () => { S.field = f; suggest(f, el.value); if (f === "to" && !S.res) showRange(); });
    el.addEventListener("input", () => { S[f] = null; clearTimeout(t); t = setTimeout(() => suggest(f, el.value), 220); });
    el.addEventListener("keydown", e => { if (e.key === "Enter") { const li = $("sugg").querySelector("li[data-i]"); if (li) li.click(); } if (e.key === "Escape") hideSugg(); });
  }
  $("useMe").onclick = () => { S.from = null; $("from").value = ""; $("from").placeholder = "Your location"; locate(true, true); hideSugg(); if (S.to) plan(); };
  $("swap").onclick = () => { const a = S.from || (S.me ? { ...S.me, name: "Your location" } : null), b = S.to;
    S.from = b; S.to = a; $("from").value = b ? b.name : ""; $("to").value = a ? a.name : ""; if (S.from && S.to) plan(); };
  $("whenBtn").onclick = () => { const i = $("whenInput"); i.classList.toggle("hidden"); if (!i.value) { const d = new Date(Date.now() + 30 * 60000); d.setSeconds(0, 0); i.value = new Date(d - d.getTimezoneOffset() * 60000).toISOString().slice(0, 16); } };
  $("whenInput").onchange = e => { S.when = e.target.value || null; setTimeout(loadLayers, 0); $("whenLbl").textContent = S.when ? "Leaving " + new Date(S.when).toLocaleString([], { weekday: "short", hour: "numeric", minute: "2-digit" }) : "Leaving now"; $("whenBtn").classList.toggle("on", !!S.when); if (S.to) plan(); };
  $("pickMap").onclick = () => startPick(S.field === "from" ? "from" : "to");
  document.addEventListener("click", e => { if (!$("search").contains(e.target)) hideSugg(); });
}
function hideSugg() { $("sugg").classList.add("hidden"); }
async function suggest(f, q) {
  const ul = $("sugg"); const items = [];
  if (f === "from") items.push({ me: true, name: "Your location", detail: S.me ? "GPS" : "Allow location access" });
  items.push({ pick: true, name: "Choose on map", detail: "Move the map to place the pin" });
  let res = [];
  if (q && q.trim().length >= 2) {
    ul.innerHTML = items.map(rowHTML).join("") + '<li aria-disabled="true"><small>Searching…</small></li>'; ul.classList.remove("hidden");
    try {
      const c = (f === "to" && (S.from || S.me)) || S.map.getCenter(); const r = await fetch(`/api/search?q=${encodeURIComponent(q)}&lat=${c.lat}&lng=${c.lng}`);
      const d = await r.json(); if (!r.ok) throw new Error(d.detail); res = d.results;
    } catch (e) { res = []; items.push({ err: true, name: "Search unavailable", detail: e.message || "Try again or pick on map" }); }
  }
  const all = items.concat(res);
  ul.innerHTML = all.map(rowHTML).join("") || "";
  ul.classList.remove("hidden");
  ul.querySelectorAll("li[data-i]").forEach(li => li.onclick = () => {
    const it = all[+li.dataset.i]; hideSugg();
    if (it.me) { S.from = null; $("from").value = ""; locate(false, true); if (S.to) plan(); return; }
    if (it.pick) return startPick(f);
    if (it.err) return;
    setPlace(f, { lat: it.lat, lng: it.lng, name: it.name });
  });
  function rowHTML(it, i) { return `<li data-i="${i}" role="option"><span>${it.me ? "◎" : it.pick ? "⌖" : "•"}</span><span><b>${esc(it.name)}</b><small>${esc(it.detail || "")}</small></span></li>`; }
}
function setPlace(f, p) {
  const other = f === "to" ? (S.from || S.me) : S.to;
  if (other && dist([p.lat, p.lng], [other.lat, other.lng]) > MAX_RANGE_M) {
    toast(`That's ${(dist([p.lat, p.lng], [other.lat, other.lng]) / 1000).toFixed(1)} km away. PedSafe plans walks within 10 km of the start.`, true);
    if (f === "to") showRange(); return;
  }
  S[f] = p; $(f).value = p.name;
  S.map.marker(f === "from" ? "pFrom" : "pTo", p, f === "from" ? "start" : "end");
  if (S.to && (S.from || S.me)) plan();
  else { S.map.center(p, 16); if (S.layers.demo) assignAround(p); else if (f === "from") loadArea(p); }
}
async function named(p) { try { const r = await (await fetch(`/api/reverse?lat=${p.lat}&lng=${p.lng}`)).json(); return r.name; } catch (e) { return `${p.lat.toFixed(5)}, ${p.lng.toFixed(5)}`; } }

// ================================================================== pick on map
function startPick(f) {
  hideSugg(); S.pick = f; if (f === "to") showRange(); $("crosshair").classList.remove("hidden"); $("sheet").classList.remove("collapsed");
  sheet(`<h2>Set ${f === "from" ? "start" : "destination"}</h2><p class="sub">Move the map so the cross is on the spot, or tap the map.</p>
    <div class="row" style="margin-top:14px"><button class="btn pri" id="pickOk">Set here</button><button class="btn" id="pickNo">Cancel</button></div>`);
  $("pickOk").onclick = () => finishPick(S.map.getCenter());
  $("pickNo").onclick = () => { endPick(); home(); };
}
function endPick() { S.map.remove("range"); S.pick = null; $("crosshair").classList.add("hidden"); }
async function finishPick(ll) { const f = S.pick; endPick(); setPlace(f, { ...ll, name: "Dropped pin" }); const n = await named(ll); if (S[f]) { S[f].name = n; $(f).value = n; } }
function onMapClick(ll) {
  if (S.pick) return finishPick(ll);
  if (S.reporting) { S.map.center(ll); return; }
  if (S.nav) return;
  setPlace("to", { ...ll, name: "Dropped pin" }); named(ll).then(n => { if (S.to && S.to.lat === ll.lat) { S.to.name = n; $("to").value = n; } });
}

// ================================================================== sheet helpers
function sheet(html) { $("sheetBody").innerHTML = html; $("sheetBody").scrollTop = 0; }
function overlay(html) { $("ocard").innerHTML = html; $("overlay").classList.remove("hidden"); }
function closeOverlay() { $("overlay").classList.add("hidden"); }
$("overlay").addEventListener("click", e => { if (e.target.id === "overlay") closeOverlay(); });
let toastT;
function toast(msg, alert) { const t = $("toast"); t.textContent = msg; t.className = alert ? "alert" : ""; clearTimeout(toastT); toastT = setTimeout(() => t.classList.add("hidden"), alert ? 7000 : 4500); }
function speak(t) { if (!S.settings.voice) return; try { speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(t); u.lang = "en-IN"; speechSynthesis.speak(u); } catch (e) {} }
function vibrate(p) { try { navigator.vibrate && navigator.vibrate(p); } catch (e) {} }

// ================================================================== home
function home() {
  const hr = new Date().getHours(), night = hr >= 19 || hr < 6;
  const lines = (S.cfg.helplines || []).map(h => `<a class="line" href="tel:${h.number}"><b>${h.number}</b>${esc(h.label)}</a>`).join("");
  sheet(`<h2>${night ? "Getting home tonight?" : "Where are you walking?"}</h2>
   <p class="sub">Routes are scored from real street-lighting, footpath and open-shop data (OpenStreetMap), plus unverified reports from other walkers.</p>
   <div id="areaBox"></div>
   <button class="btn brand block" id="runDemo" style="margin-top:12px">Run demo: dangerous fastest route vs safest route</button>
   ${S.checkin ? `<div class="warnbox">Check-in timer running: <b id="ciLeft"></b> left. <button class="chip" id="ciDone">I'm safe</button></div>` : ""}
   <div class="grid">
    <button class="tile" id="tShare">${ICON.share}${STATIC ? "Send my location" : S.share ? "Sharing live…" : "Share live location"}</button>
    <button class="tile" id="tTimer">${ICON.timer}Check-in timer</button>
    <button class="tile" id="tFake">${ICON.call}Fake call</button>
    <button class="tile" id="tHelp">${ICON.help}Police &amp; hospitals near me</button>
    ${STATIC ? "" : `<button class="tile warn" id="tReport">${ICON.flag}Report unsafe spot</button>`}
    <button class="tile" id="tContacts">${ICON.people}Trusted contacts${S.contacts.length ? ` (${S.contacts.length})` : ""}</button>
   </div>
   <h3>Helplines (India)</h3><div class="lines">${lines}</div>
   ${installTile()}
   <p class="note"><a href="#" id="how">How PedSafe works</a> · <a href="#" id="about">Data sources</a> · <a href="privacy.html">Privacy</a></p>`);
  if ($("install")) $("install").onclick = async () => { installEvt.prompt(); await installEvt.userChoice; installEvt = null; home(); };
  const here = S.from || (S.me ? { lat: S.me.lat, lng: S.me.lng, name: "your location" } : null);
  if (here) loadArea(here); else $("areaBox").innerHTML = `<div class="dash"><p class="sub"><b>Safety score:</b> choose a start point (or allow location) to see how safe the streets around it are.</p></div>`;
  $("tShare").onclick = () => STATIC ? sendLocation() : S.share ? shareSheet() : startShare("walking");
  $("tTimer").onclick = checkinSheet; $("tFake").onclick = fakeSheet;
  $("tHelp").onclick = () => helpSheet(S.me || S.map.getCenter());
  if ($("tReport")) $("tReport").onclick = reportSheet; $("tContacts").onclick = contactsSheet;
  $("about").onclick = e => { e.preventDefault(); about(); };
  $("how").onclick = e => { e.preventDefault(); howItWorks(); };
  $("runDemo").onclick = runDemo;
  if (S.checkin) { $("ciDone").onclick = checkinStop; tickCheckin(); }
}

// ================================================================== planning
let planSeq = 0;
const MAX_RANGE_M = 10000;
async function plan() {
  const from = S.from || (S.me ? { lat: S.me.lat, lng: S.me.lng, name: "Your location" } : null);
  if (!from) { toast("Choose a start point, or allow location access."); $("from").focus(); return; }
  if (!S.to) return;
  const far = dist([from.lat, from.lng], [S.to.lat, S.to.lng]);
  if (far > MAX_RANGE_M) { toast(`That's ${(far / 1000).toFixed(1)} km from the start. Choose a destination within 10 km.`, true); showRange(); return; }
  const seq = ++planSeq; hideSugg(); S.map.remove("range"); $("sheet").classList.remove("collapsed");
  sheet(`<h2>Finding routes…</h2><p class="sub">Walking routes first, then street lighting, footpaths, open shops, CCTV${S.layers.demo ? " and incidents" : ""} along each.</p>
    <div style="height:6px;background:var(--soft);border-radius:3px;margin-top:16px;overflow:hidden"><i style="display:block;height:100%;width:40%;background:var(--brand);animation:ld 1.1s infinite ease-in-out"></i></div>`);
  S.map.marker("pFrom", from, "start"); S.map.marker("pTo", S.to, "end");
  if (S.layers.demo) { S.audits = null; S.map.remove("demo-audits"); }    // re-placed along the routes below
  const base = { origin: from, destination: S.to, when: S.when, max_detour: 0.35, demo: !!S.layers.demo, observations: obsList() };
  const post = (q, body) => fetch("/api/route" + q, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then(async r => { const d = await r.json(); if (!r.ok) throw new Error(d.detail || "Routing failed"); return d; });
  const fullFirst = S.layers.demo ? null : post("", base).catch(() => null);   // start scoring early when no demo assignment is needed
  let sites, shown = false;
  try {                                                        // 1) quick: routes on the map in about a second
    const q = await post("?phase=quick", base);
    if (seq !== planSeq) return;
    S.res = Object.assign(q, { from, quick: true }); S.sel = 0; showResults(true); shown = true;
    if (S.layers.demo) { await ensureDataset(); sites = PedSafeAssign.alongRoutes(demoData.sites, q.routes, from, S.to); S.demoSites = sites; drawDemoSites(); }
  } catch (e) { /* fall through to the full request */ }
  try {                                                        // 2) full: scored and compared
    let d = sites ? await post("", Object.assign({}, base, { incidents: sites })) : (fullFirst && await fullFirst) || await post("", base);
    if (seq !== planSeq) return;
    S.res = Object.assign(d, { from, auditing: !!S.layers.demo }); S.sel = 0; showResults(!shown);
    if (S.layers.demo) {                                       // 3) street-audit points (real ratings), placed knowing the safest route
      try {
        const ds = await ensureAudits();
        for (let k = 0; k < 2; k++) {                          // re-place once if the recommended route changes
          const audits = PedSafeAssign.auditsAlong(ds.audits, d.routes, d.routes[0], from, S.to);
          const d2 = await post("", Object.assign({}, base, { incidents: sites, audits }));
          if (seq !== planSeq) return;
          S.audits = audits; const same = d2.routes[0].distance === d.routes[0].distance && d2.routes[0].coords.length === d.routes[0].coords.length; d = d2;
          if (same) break;
        }
        drawAudits(); S.res = Object.assign(d, { from }); results(); drawRoutes(false);
      } catch (e) { S.res.auditing = false; results(); }
    }
  } catch (e) {
    if (seq !== planSeq) return;
    if (shown) { toast("Safety scoring is unavailable right now; routes are shown without scores."); return; }
    sheet(`<h2>Couldn't plan this walk</h2><p class="sub">${esc(e.message)}</p><div class="row" style="margin-top:14px"><button class="btn pri" id="retry">Try again</button><button class="btn" id="back">Back</button></div>`);
    $("retry").onclick = plan; $("back").onclick = home;
  }
}
function showResults(fit) {
  document.body.classList.add("results"); $("sheet").classList.remove("full"); if (!isDesk()) $("sheet").classList.add("half");
  $("hint").classList.add("hidden"); results(); requestAnimationFrame(() => drawRoutes(fit));
}
function showRange() {
  const c = S.from || S.me; if (!c) return;
  const ring = []; for (let i = 0; i <= 72; i++) { const t = i / 72 * 2 * Math.PI;
    ring.push([c.lat + (MAX_RANGE_M / 111000) * Math.sin(t), c.lng + (MAX_RANGE_M / (111000 * Math.cos(c.lat * Math.PI / 180))) * Math.cos(t)]); }
  S.map.line("range", ring, { color: "#0f766e", weight: 2, opacity: 0.7, dash: true, back: true });
}
function padding() { if (isDesk()) return { t: 40, l: 470, r: 90, b: 40 };
  const top = ($("top").classList.contains("hidden") ? $("navTop") : $("top")).getBoundingClientRect().bottom + 16;
  const res = document.body.classList.contains("results");
  return { t: top, l: res ? 24 : 80, r: res ? 90 : 96, b: innerHeight - $("sheet").getBoundingClientRect().top + 16 }; }
function drawRoutes(fit) {
  S.map.removePrefix("r-");
  const rs = S.res.routes;
  const danger = r => r.safety && r.safety.incidents && r.safety.incidents.count > Math.min(...rs.map(x => x.safety && x.safety.incidents ? x.safety.incidents.count : 1e9));
  rs.forEach((r, i) => { if (i !== S.sel) S.map.line("r-alt" + i, r.coords, { color: danger(r) ? "#ef4444" : "#8b95a3", weight: 6, opacity: danger(r) ? .6 : .75, dash: danger(r), back: true, onClick: () => { S.sel = i; drawRoutes(false); results(); } }); });
  const r = rs[S.sel];
  S.map.line("r-case", r.coords, { color: "#ffffff", weight: 11, z: 6 });
  if (r.safety && r.safety.incidents) S.map.line("r-p0", r.coords, { color: danger(r) ? "#dc2626" : "#16a34a", weight: 7, z: 7 });
  else if (r.safety) r.safety.pieces.forEach((p, k) => S.map.line("r-p" + k, p.coords, { color: BAND[p.band], weight: 7, z: 7 }));
  else S.map.line("r-p0", r.coords, { color: "#2563eb", weight: 7, z: 7 });
  if (r.safety) r.safety.dark_stretches.forEach((d, k) => S.map.marker("r-d" + k, d, "alert", { popup: `<b>Poorly lit stretch</b><br>${d.length_m} m with no mapped street lighting.` }));
  if (r.safety && r.safety.unsafe_stretches) r.safety.unsafe_stretches.forEach((d, k) => S.map.marker("r-u" + k, d, "alert", { popup: `<b>Risky stretch</b><br>${d.length_m} m: underpass, isolated land after dark, or busy road without footpath.` }));
  if (r.safety && r.safety.hotspots) r.safety.hotspots.forEach((h, k) => S.map.marker("r-h" + k, h, "alert", { popup: `<b>${h.level === "high" ? "High-risk" : "Risk"} hotspot on this route</b><br>${h.reasons.map(esc).join("<br>")}` }));
  if (r.safety && r.safety.incidents && r.label && r.label.startsWith("Safest")) r.safety.incidents.sites.filter(q => q.level !== "low").forEach((q, k) => S.map.marker("r-i" + k, q, "alert", { popup: `<b>Unavoidable demo incident site</b><br>${q.n} simulated incident${q.n > 1 ? "s" : ""}: no street around it within the detour limit.` }));
  if (S.audits) drawAudits();                                  // audit points stay visible on top of the route lines
  const asks = !S.res.quick && S.sel === 0 ? (rs[0].ask || []).filter(q => !S.skipAsk.has(askKey(q))).slice(0, 2) : [];
  if (asks.length) S.map.dots("ask-pts", asks, { color: () => "#2563eb", radius: () => 8, opacity: 1, stroke: 3, above: true,
    popup: q => `<div class="pop"><b style="color:#2563eb">${esc(q.question)}</b><small>${esc(q.effect)}</small><br><small>Answer in the panel below.</small></div>` });
  else S.map.remove("ask-pts");
  if (fit) S.map.fit(rs.flatMap(x => x.coords), padding());
}
// ================================================================== safety dashboard
const bandOf = v => v >= 62 ? "good" : v >= 45 ? "ok" : "poor", BANDLBL = { good: "Safer", ok: "Mixed", poor: "Risky" };
const DASHF = ["light", "walk", "people", "open", "traffic", "cctv"];
function dashBars(f) { return `<div class="dbars">${DASHF.map(k => `<div><span>${FNAME[k]}</span><i><s style="width:${f[k]}%;background:${BAND[bandOf(f[k])]}"></s></i><em>${f[k]}</em></div>`).join("")}</div>`; }
function dashboard(s, title, extra = "") {
  const b = bandOf(s.score);
  return `<div class="dash"><div class="dhead">${ring(s.score)}<div><small>${esc(title)}</small><b style="color:${BAND[b]}">${BANDLBL[b]} · ${s.score}/100</b>
      <span class="conf ${s.confidence}">${s.confidence} confidence · range ${s.score_range[0]}–${s.score_range[1]}</span></div></div>
    <div class="dtiles"><div><b>${s.score_mean}</b><small>average</small></div><div><b>${s.score_worst20}</b><small>worst 20%</small></div>${extra}</div>
    ${dashBars(s.factors)}</div>`;
}
// ---- decision-aware questions: the walker's own answers, kept only on this device (90 days)
const OBS_DAYS = 90;
function obsList() { const cut = Date.now() - OBS_DAYS * 864e5; return (store.get("obs", []) || []).filter(o => o.t > cut); }
function answerAsk(q, value) {
  const t = Date.now(), list = obsList().filter(o => !(o.factor === q.factor && q.points.some(p => dist(p, [o.lat, o.lng]) < 30)));
  q.points.forEach((p, i) => list.push({ id: `u${t}_${i}`, lat: p[0], lng: p[1], factor: q.factor, value, t }));
  store.set("obs", list.slice(-300));
  toast("Thanks! Re-checking the routes with your answer…");
  plan();
}
const askKey = q => `${q.factor}:${q.lat.toFixed(4)},${q.lng.toFixed(4)}`;
function askBox(d, r) {
  if (d.quick || d.auditing || r !== d.routes[0]) return "";
  const qs = (r.ask || []).filter(q => !S.skipAsk.has(askKey(q))).slice(0, 2);
  const n = obsList().length;
  if (!qs.length) return n ? `<p class="note">Using ${n} answer${n > 1 ? "s" : ""} you gave about streets near your walks. <a href="#" id="obsClear">Clear my answers</a></p>` : "";
  return `<div class="askbox"><h3>Help pick the safest route <small>1 tap</small></h3>
    <p class="note" style="margin:0 0 6px">Street data is missing here, and your answer would change which route we recommend.</p>
    ${qs.map((q, i) => { const other = d.routes.find(x => x.id === q.route_id);
      return `<div class="askq"><b>${esc(q.question)}</b>
      <small>${q.length_m} m stretch ${q.on === "recommended" ? "on the recommended route" : `on the ${esc((other && other.label || "other").toLowerCase())} route`}, ${q.from_m < 50 ? "right at the start" : km(q.from_m) + " from the start"}. <a href="#" data-askshow="${i}">Show on map</a></small>
      <small>${esc(q.effect)}</small>
      <div class="row"><button class="btn" data-ask="${i}" data-v="1">Yes</button><button class="btn" data-ask="${i}" data-v="0">No</button><button class="btn" data-ask="${i}" data-v="skip">Not sure</button></div></div>`; }).join("")}
    <p class="note" style="margin-top:6px">Answers stay on this phone and only change your own routes.${n ? ` ${n} saved · <a href="#" id="obsClear">clear</a>` : ""}</p></div>`;
}
function wireAsk(d, r) {
  const qs = (r.ask || []).filter(q => !S.skipAsk.has(askKey(q))).slice(0, 2), body = $("sheetBody");
  body.querySelectorAll("[data-ask]").forEach(b => b.onclick = () => { const q = qs[+b.dataset.ask]; if (!q) return;
    if (b.dataset.v === "skip") { S.skipAsk.add(askKey(q)); results(); drawRoutes(false); } else answerAsk(q, +b.dataset.v); });
  body.querySelectorAll("[data-askshow]").forEach(a => a.onclick = e => { e.preventDefault(); const q = qs[+a.dataset.askshow]; if (q) S.map.center({ lat: q.lat, lng: q.lng }, 17); });
  if ($("obsClear")) $("obsClear").onclick = e => { e.preventDefault(); store.set("obs", []); toast("Your answers were cleared."); plan(); };
}
let areaSeq = 0;
async function loadArea(p) {
  const box = $("areaBox"); if (!box || !p) return;
  const seq = ++areaSeq; box.innerHTML = `<div class="dash"><p class="sub"><span class="spin"></span> Scoring streets within 300 m of ${esc(p.name || "here")}…</p></div>`;
  try {
    const r = await fetch("/api/area", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lat: p.lat, lng: p.lng, when: S.when, radius: 300, incidents: S.layers.demo ? S.demoSites : null, audits: S.layers.demo ? S.audits : null, observations: obsList() }) });
    const d = await r.json(); if (seq !== areaSeq || !$("areaBox")) return; if (!r.ok) throw new Error(d.detail);
    $("areaBox").innerHTML = dashboard(d, `Area safety · 300 m around ${p.name || "here"}${d.night ? " · night" : ""}`,
      `<div><b>${d.hotspots}</b><small>risk spots</small></div>`) + `<p class="note">${d.points} street points scored (40 m grid)${S.layers.demo && (S.audits || S.demoSites) ? " · includes demo data" : ""}. Plan a walk to compare routes.</p>`;
  } catch (e) { if (seq === areaSeq && $("areaBox")) $("areaBox").innerHTML = `<div class="dash"><p class="sub">Area safety score unavailable here: ${esc(e.message || "")}</p></div>`; }
}
function ring(score) {
  const c = score >= 62 ? BAND.good : score >= 45 ? BAND.ok : BAND.poor, L = 2 * Math.PI * 24;
  return `<div class="ringS"><svg width="56" height="56"><circle cx="28" cy="28" r="24" fill="none" stroke="#eef0f3" stroke-width="6"/><circle cx="28" cy="28" r="24" fill="none" stroke="${c}" stroke-width="6" stroke-linecap="round" stroke-dasharray="${L}" stroke-dashoffset="${L * (1 - score / 100)}"/></svg><b>${score}</b></div>`;
}
function results() {
  const d = S.res, r = d.routes[S.sel], fast = d.routes.reduce((a, b) => a.distance < b.distance ? a : b);
  const cards = d.routes.map((x, i) => {
    const s = x.safety, tags = [];
    if (s) { tags.push(`${s.lit_share}% lit`, `${s.footpath_share}% footpath`, `${s.busy_share}% busy`);
      if (s.dark_stretches.length) tags.push(`<span class="tag bad">${s.dark_stretches.length} dark stretch${s.dark_stretches.length > 1 ? "es" : ""}</span>`);
      if (s.unsafe_stretches && s.unsafe_stretches.length) tags.push(`<span class="tag bad">${s.unsafe_stretches.length} risky stretch${s.unsafe_stretches.length > 1 ? "es" : ""}</span>`);
      if (s.incidents && s.incidents.sites.length) tags.push(`<span class="tag bad">${s.incidents.sites.length} incident site${s.incidents.sites.length > 1 ? "s" : ""} · ${s.incidents.count} incidents</span>`);
      else if (s.incidents) tags.push(`<span class="tag">no incident sites</span>`);
      if (s.audits && s.audits.points) tags.push(s.audits.poor ? `<span class="tag bad">${s.audits.poor} poor audit point${s.audits.poor > 1 ? "s" : ""}</span>` : `<span class="tag">${s.audits.points} audit points, none poor</span>`);
      if (s.hotspots && s.hotspots.length) tags.push(`<span class="tag bad">${s.hotspots.length} risk hotspot${s.hotspots.length > 1 ? "s" : ""}</span>`);
      else if (s.hotspots) tags.push(`<span class="tag">no risk hotspots</span>`);
      if (s.reports_on_route.length) tags.push(`<span class="tag bad">${s.reports_on_route.length} report${s.reports_on_route.length > 1 ? "s" : ""}</span>`); }
    const extra = Math.round((x.duration - fast.duration) / 60);
    return `<button class="rcard" aria-pressed="${i === S.sel}" data-i="${i}">${s ? ring(s.score) : '<div class="ringS"><b>–</b></div>'}
      <div><div class="rtop"><b>${mins(x.duration)} · ${km(x.distance)}</b><span class="lab ${esc((x.label || "").split(" ")[0])}">${esc(x.label || "")}</span></div>
      <div class="sub">${extra > 0 ? `+${extra} min vs fastest` : "Quickest option"}${x.offline ? " · offline map" : ""}</div>
      ${s && s.score_range ? `<div class="sub conf ${s.confidence}">Range ${s.score_range[0]}–${s.score_range[1]} · ${s.confidence} confidence</div>` : ""}
      <div class="tags">${tags.map(t => t.startsWith("<") ? t : `<span class="tag">${t}</span>`).join("")}</div></div></button>`;
  }).join("");
  const s = r.safety;
  const bars = s ? Object.keys(FNAME).map(k => [FNAME[k], s.factors[k]])
    .map(([k, v]) => `<div class="bar"><span>${k}</span><i><s style="width:${v}%"></s></i><em>${v}</em></div>`).join("") : "";
  const warn = [];
  if (d.scoring_error) warn.push(esc(d.scoring_error));
  const sp = r.still_passes;
  if (sp && (sp.incidents || sp.hotspots)) warn.push(`<b>No way around ${sp.incidents + sp.hotspots === 1 ? "one spot" : `${sp.incidents + sp.hotspots} spots`}.</b> Every street option within the detour limit passes ${[sp.incidents ? `${sp.incidents} incident site${sp.incidents > 1 ? "s" : ""}` : "", sp.hotspots ? `${sp.hotspots} risk hotspot${sp.hotspots > 1 ? "s" : ""}` : ""].filter(Boolean).join(" and ")} (⚠ on the map). This route passes the fewest; stay alert there.`);
  else if (sp && r.label === "Safest" && d.routes.some(x => x.safety && ((x.safety.incidents && x.safety.incidents.high) || x.safety.hotspots_high))) warn.push(`<b>Goes around every high-risk spot</b> on the faster routes${d.rerouted_candidates ? ` (checked ${d.rerouted_candidates} extra go-around route${d.rerouted_candidates > 1 ? "s" : ""})` : ""}.`);
  if (s && s.coverage.light < 40) warn.push(`Lighting is mapped for only ${s.coverage.light}% of this route. Unknown stretches are scored as neutral, not safe.`);
  if (s && s.unsafe_stretches && s.unsafe_stretches.length) warn.push(`${s.unsafe_stretches.length} stretch${s.unsafe_stretches.length > 1 ? "es" : ""} through an underpass, isolated land after dark, or a busy road with no footpath.`);
  if (s && s.dark_stretches.length) warn.push(`${s.dark_stretches.length} stretch${s.dark_stretches.length > 1 ? "es" : ""} with no mapped lighting (red dots). Keep to the lit side, stay alert.`);
  sheet(`${d.quick ? `<div class="warnbox" style="margin-top:0"><span class="spin"></span> Scoring safety along each route…</div>` : d.auditing ? `<div class="warnbox" style="margin-top:0"><span class="spin"></span> Adding street-audit points (lighting, footpath, people)…</div>` : ""}<h2>To ${esc(S.to.name)}</h2>
    <p class="sub">${d.quick ? "Walking routes found." : (d.night ? "Night-time scoring: lighting and open shops weigh more." : "Daytime scoring: footpaths and activity weigh more.") + " " + new Date(d.when).toLocaleString([], { weekday: "short", hour: "numeric", minute: "2-digit" })}</p>
    ${s && s.score_range ? dashboard(s, `${r.label || "Route"} · ${mins(r.duration)} · ${km(r.distance)}`, r !== fast && fast.safety ? `<div><b style="color:${s.score >= fast.safety.score ? BAND.good : BAND.poor}">${s.score >= fast.safety.score ? "+" : ""}${s.score - fast.safety.score}</b><small>vs fastest (${fast.safety.score})</small></div>` : `<div><b>${(s.hotspots || []).length}</b><small>risk spots on route</small></div>`) : ""}
    ${demoCompare(d)}
    ${askBox(d, r)}
    ${cards}
    ${r.reasons && r.reasons.length ? `<h3>Why this route</h3><ul class="why">${r.reasons.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
    ${warn.map(w => `<div class="warnbox">${w}</div>`).join("")}
    <div class="row" style="margin-top:14px"><button class="btn pri" id="go">Start walking</button><a class="btn" href="${esc(r.google_maps_url)}" target="_blank" rel="noopener">Open in Google Maps</a></div>
    <button class="btn block" id="shareRoute" style="margin-top:8px">Send route to a contact</button>
    ${s && s.score_range ? `<p class="note">Safety score = ½ average + ½ worst 20% of the route, so one dangerous stretch can't hide behind a long safe one. The range shows how much it could move if unmapped streets turn out better or worse.</p>` : ""}
    ${s ? `<h3>All safety factors (0–100)</h3><div class="bars">${bars}</div>
      <p class="note">Data coverage: lighting known for ${s.coverage.light}% of the route, footpath for ${s.coverage.walk}%, road type for ${s.coverage.traffic}%. ${s.cctv_share}% of the route is within 40 m of a mapped CCTV camera.</p>` : ""}
    <p class="note"><a href="#" id="how2">How is this calculated?</a></p>
    <div class="legend">${d.routes.some(x => x.safety && x.safety.incidents)
      ? `<span><i style="background:#16a34a"></i>Selected route</span><span><i style="background:#ef4444"></i>Passes more incidents</span><span><i style="background:#991b1b;border-radius:50%;width:10px;height:10px"></i>Incident site (demo)</span><span><i style="background:#16a34a;border-radius:50%;width:8px;height:8px"></i><i style="background:#f59e0b;border-radius:50%;width:8px;height:8px"></i><i style="background:#dc2626;border-radius:50%;width:8px;height:8px"></i>Street audit good / fair / poor (demo)</span><span><i style="background:#8b95a3"></i>Other option</span>`
      : `<span><i style="background:${BAND.good}"></i>Better</span><span><i style="background:${BAND.ok}"></i>Mixed</span><span><i style="background:${BAND.poor}"></i>Poor</span><span><i style="background:#8b95a3"></i>Other option</span>`}</div>
    <details class="note"><summary>Where these numbers come from</summary>
      <p>Route: ${esc(d.provenance.router)}.<br>Safety: ${esc(d.provenance.features || "unavailable")}${d.provenance.feature_counts && d.provenance.feature_counts.lamps != null ? ` (${d.provenance.feature_counts.lamps} street lamps, ${d.provenance.feature_counts.pois} shops/eateries, ${d.provenance.feature_counts.transit} transit stops mapped near these routes)` : ""}.<br>
      ${esc(d.provenance.reports)}: ${d.reports_considered} near these routes.<br>${esc(d.provenance.not_used)}</p></details>
    <p class="note"><a href="#" id="back">← New search</a></p>`);
  $("sheetBody").querySelectorAll(".rcard").forEach(b => b.onclick = () => { S.sel = +b.dataset.i; drawRoutes(false); results(); });
  wireAsk(d, r);
  $("go").onclick = () => startNav(false);
  $("shareRoute").onclick = () => shareText(`I'm walking to ${S.to.name}. My route (${mins(r.duration)}): ${r.google_maps_url}`);
  $("back").onclick = e => { e.preventDefault(); clearRoute(); home(); };
  $("how2").onclick = e => { e.preventDefault(); howItWorks(); };
  document.querySelectorAll(".howlnk").forEach(x => x.onclick = e => { e.preventDefault(); howItWorks(); });
}
function demoCompare(d) {
  const withInc = d.routes.filter(r => r.safety && r.safety.incidents); if (!withInc.length) return "";
  const fast = d.routes.reduce((a, b) => a.distance < b.distance ? a : b), safe = d.routes[0];
  if (!fast.safety || !fast.safety.incidents) return "";
  const fi = fast.safety.incidents, si = safe.safety.incidents, extra = Math.max(0, Math.round((safe.duration - fast.duration) / 60));
  const cut = fi.count ? Math.round(100 * (1 - si.count / fi.count)) : 0, plural = n => n === 1 ? "" : "s";
  const box = (cls, title, r, inc, line) => `<div class="${cls}"><small>${title}</small><b>${r.safety.score}<span class="of">/100</span></b><small class="what">safety score</small>
    <small><b class="n">${inc.count}</b> simulated incident${plural(inc.count)}${inc.sites.length ? ` at ${inc.sites.length} site${plural(inc.sites.length)}${inc.high ? `, ${inc.high} high-risk` : ""}` : ""}</small>${line ? `<small>${line}</small>` : ""}</div>`;
  return `<div class="cmpbox">${box("bad", "Fastest route", fast, fi, "")}
    ${safe === fast ? box("good", "Same route", safe, si, si.count ? "no street around these spots within +1 km" : "already avoids every site")
      : box("good", "Safest route", safe, si, `${cut}% fewer incidents, +${extra} min walk`)}</div>
    <p class="note" style="margin-top:6px"><b style="color:#991b1b">DEMO DATA:</b> incident counts are simulated from the research dataset, not real events. <a href="#" onclick="return false" class="howlnk">How it works</a></p>`;
}
function clearRoute() { document.body.classList.remove("results"); $("sheet").classList.remove("half"); S.res = null; S.map.removePrefix("r-"); S.map.remove("ask-pts"); S.map.remove("pTo"); S.map.remove("pFrom"); S.to = null; $("to").value = ""; }

// ================================================================== navigation
function prep(route) {
  const c = route.coords, cum = [0];
  for (let i = 1; i < c.length; i++) cum.push(cum[i - 1] + dist(c[i - 1], c[i]));
  const along = ll => project(ll, c, cum).along;
  const steps = (route.steps || []).map(s => ({ ...s, pos: along({ lat: s.loc[0], lng: s.loc[1] }) }));
  const alerts = [];
  if (route.safety) {
    route.safety.dark_stretches.forEach(d => alerts.push({ at: d.from_m, text: `Poorly lit stretch ahead, about ${d.length_m} metres. Stay on the busier side and keep your phone out of sight.` }));
    if (route.safety.incidents) route.safety.incidents.sites.forEach(q => alerts.push({ at: q.at_m, text: `Incident hotspot ahead (demo data): ${q.n} recorded incident${q.n > 1 ? "s" : ""} near here. Stay alert.` }));
    (route.safety.unsafe_stretches || []).forEach(d => alerts.push({ at: d.from_m, text: `Risky stretch ahead: underpass, isolated land or a busy road without footpath. Stay alert for about ${d.length_m} metres.` }));
    route.safety.isolated_stretches.forEach(d => alerts.push({ at: d.from_m, text: `Quiet stretch ahead with few people or open shops for about ${d.length_m} metres.` }));
    route.safety.reports_on_route.forEach(id => { const r = S.reports[id]; if (r) alerts.push({ at: along(r), text: `Unverified community report ahead: ${r.label}.` }); });
  }
  return { route, cum, total: cum[cum.length - 1], steps, alerts, said: new Set(), off: 0 };
}
function dist(a, b) { const R = 6371000, la1 = a[0] * Math.PI / 180, la2 = b[0] * Math.PI / 180, dl = (b[1] - a[1]) * Math.PI / 180, dp = la2 - la1;
  const h = Math.sin(dp / 2) ** 2 + Math.cos(la1) * Math.cos(la2) * Math.sin(dl / 2) ** 2; return 2 * R * Math.asin(Math.min(1, Math.sqrt(h))); }
function project(ll, c, cum) {
  const kx = Math.cos(ll.lat * Math.PI / 180) * 111320, ky = 110540; let best = { d: 1e12, along: 0 };
  for (let i = 0; i < c.length - 1; i++) {
    const ax = (c[i][1] - ll.lng) * kx, ay = (c[i][0] - ll.lat) * ky, bx = (c[i + 1][1] - ll.lng) * kx, by = (c[i + 1][0] - ll.lat) * ky;
    const dx = bx - ax, dy = by - ay, L = dx * dx + dy * dy, t = L ? Math.max(0, Math.min(1, -(ax * dx + ay * dy) / L)) : 0;
    const px = ax + t * dx, py = ay + t * dy, d = Math.hypot(px, py);
    if (d < best.d) best = { d, along: cum[i] + t * (cum[i + 1] - cum[i]) };
  }
  return best;
}
function instr(s) {
  const m = s.modifier || "", n = s.name ? ` onto ${s.name}` : "";
  switch (s.type) {
    case "depart": return `Head ${s.name ? "along " + s.name : "out"}`;
    case "arrive": return "Arrive at your destination";
    case "turn": case "end of road": return `Turn ${m}${n}`;
    case "fork": return `Keep ${m}${n}`;
    case "roundabout": case "rotary": return `At the roundabout, continue${n}`;
    case "new name": case "continue": return `Continue${n}`;
    default: return m ? `Go ${m}${n}` : `Continue${n}`;
  }
}
function arrow(m) {
  const rot = { left: -90, "sharp left": -135, "slight left": -45, right: 90, "sharp right": 135, "slight right": 45, uturn: 180 }[m] || 0;
  return `<svg viewBox="0 0 24 24" width="30" height="30" style="transform:rotate(${rot}deg)"><path d="M12 3l6 7h-4v11h-4V10H6z" fill="#fff"/></svg>`;
}
async function startNav(sim) {
  const r = S.res.routes[S.sel];
  S.nav = prep(r); S.nav.sim = sim; S.nav.start = Date.now();
  $("top").classList.add("hidden"); $("navTop").classList.remove("hidden"); $("sheet").classList.add("collapsed");
  try { S.wake = await navigator.wakeLock.request("screen"); } catch (e) {}
  if (!S.settings.voiceAsked) { S.settings.voice = true; S.settings.voiceAsked = true; store.set("settings", S.settings); }
  navSheet(); speak("Starting your walk. " + (S.nav.steps[0] ? instr(S.nav.steps[0]) : "Follow the highlighted route."));
  if (sim) simulate(); else { locate(false, true); if (S.me) navUpdate(S.me); }
  if (S.share) shareSend(true, "walking");
}
function navSheet() {
  const n = S.nav; if (!n) return;
  sheet(`<div class="stat"><div><b id="nLeft">${km(n.total)}</b><span>left</span></div><div><b id="nEta">${mins(n.total / 1.3)}</b><span>walking</span></div><div><b id="nSafe">–</b><span>this stretch</span></div></div>
    ${n.sim ? `<div class="warnbox">Simulated walk (demo). Your real GPS is ignored until you end it.</div>` : ""}
    <div class="row"><button class="btn ${S.share ? "" : "brand"}" id="nShare">${STATIC ? "Send my location" : S.share ? "Sharing live ✓" : "Share live location"}</button>
    <button class="btn" id="nVoice">${S.settings.voice ? "Voice on" : "Voice off"}</button></div>
    <div class="row" style="margin-top:8px">${n.sim ? "" : `<button class="btn" id="nSim">Simulate (demo)</button>`}<a class="btn" href="${esc(n.route.google_maps_url)}" target="_blank" rel="noopener">Google Maps</a><button class="btn red" id="nEnd">End walk</button></div>
    <p class="note">Alerts warn you before poorly lit or reported stretches. Hold the red SOS button any time.</p>`);
  $("nShare").onclick = () => STATIC ? sendLocation() : S.share ? shareSheet() : startShare("walking");
  $("nVoice").onclick = () => { S.settings.voice = !S.settings.voice; store.set("settings", S.settings); navSheet(); };
  if ($("nSim")) $("nSim").onclick = () => { S.nav.sim = true; navSheet(); simulate(); };
  $("nEnd").onclick = () => endNav(false);
}
function navUpdate(p) {
  const n = S.nav, pr = project(p, n.route.coords, n.cum), along = pr.along, left = Math.max(0, n.total - along);
  if (pr.d > 45) { n.off++; if (n.off === 3) { toast("You're off the route. Re-planning from here…"); speak("You are off the route. Finding a new route."); reroute(p); return; } }
  else n.off = 0;
  const next = n.steps.find(s => s.pos > along + 4) || null;
  $("navIcon").innerHTML = arrow(next ? next.modifier : "");
  $("navText").textContent = next ? instr(next) : "Follow the highlighted route";
  $("navSub").textContent = next ? `in ${km(Math.max(0, next.pos - along))}` : `${km(left)} to go`;
  if (next && next.pos - along < 30 && !n.said.has("s" + next.pos)) { n.said.add("s" + next.pos); speak(instr(next)); vibrate(80); }
  for (const a of n.alerts) if (a.at - along < 90 && a.at - along > -20 && !n.said.has("a" + a.at)) { n.said.add("a" + a.at); toast(a.text, true); speak(a.text); vibrate([200, 100, 200]); }
  if ($("nLeft")) { $("nLeft").textContent = km(left); $("nEta").textContent = mins(left / 1.3);
    const smp = n.route.safety && n.route.safety.samples.reduce((b, x) => Math.abs(x.d - along) < Math.abs(b.d - along) ? x : b, n.route.safety.samples[0]);
    $("nSafe").textContent = smp ? smp.score : "–"; }
  if (left < 25) arrived();
}
async function reroute(p) {
  S.from = { lat: p.lat, lng: p.lng, name: "Your location" }; const was = !!S.nav; S.nav = null;
  await plan(); if (was && S.res) startNav(false);
}
function arrived() {
  const n = S.nav; endNav(true);
  speak("You have arrived."); vibrate([100, 50, 100]);
  if (S.share) shareSend(true, "arrived");
  sheet(`<h2>You've arrived</h2><p class="sub">${Math.round((Date.now() - n.start) / 60000)} min walk.</p>
   <div class="row" style="margin-top:14px">${S.share ? `<button class="btn brand" id="aShare">Tell contacts & stop sharing</button>` : ""}<button class="btn" id="aDone">Done</button></div>`);
  if ($("aShare")) $("aShare").onclick = () => { shareText(`I've reached ${S.to ? S.to.name : "my destination"} safely.`); stopShare(); home(); };
  $("aDone").onclick = () => { clearRoute(); home(); };
}
function endNav(silent) {
  if (S.simT) clearInterval(S.simT); S.simT = null;
  S.nav = null; $("navTop").classList.add("hidden"); $("top").classList.remove("hidden"); $("sheet").classList.remove("collapsed");
  try { S.wake && S.wake.release(); } catch (e) {}
  if (!silent) { results(); }
}
function simulate() {
  const n = S.nav; let d = 0;
  if (S.simT) clearInterval(S.simT);
  S.simT = setInterval(() => {
    if (!S.nav) return clearInterval(S.simT);
    d += 1.4 * 8 * 0.5;                                // 8x walking speed, 2 updates per second
    let i = n.cum.findIndex(x => x >= d); if (i < 0) i = n.cum.length - 1; if (i === 0) i = 1;
    const a = n.route.coords[i - 1], b = n.route.coords[i], f = n.cum[i] > n.cum[i - 1] ? (d - n.cum[i - 1]) / (n.cum[i] - n.cum[i - 1]) : 1;
    onPos({ lat: a[0] + (b[0] - a[0]) * Math.min(1, f), lng: a[1] + (b[1] - a[1]) * Math.min(1, f), acc: 5 }, true);
  }, 500);
}

// ================================================================== live share
async function startShare(status) {
  try {
    const r = await (await fetch("/api/share", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: S.settings.myName || "" }) })).json();
    S.share = { ...r, url: location.origin + "/s/" + r.id, last: 0, status };
    locate(false, true); shareSend(true, status);
    if (status !== "sos") shareSheet();
    if (!S.nav) home(); else navSheet();
    return S.share;
  } catch (e) { toast("Could not start live sharing. Check your internet."); }
}
async function shareSend(force, status) {
  const s = S.share; if (!s || !S.me) return;
  if (status) s.status = status;
  if (!force && Date.now() - s.last < 8000) return;
  s.last = Date.now();
  try { await fetch("/api/share/" + s.id, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: s.token, lat: S.me.lat, lng: S.me.lng, acc: S.me.acc || 0, status: s.status, dest: S.to || null }) }); } catch (e) {}
}
function stopShare() { if (S.share) { shareSend(true, "stopped"); S.share = null; toast("Live sharing stopped."); } }
function shareSheet() {
  const s = S.share; const msg = `Follow my walk live on PedSafe: ${s.url}`;
  overlay(`<h2>Live location is on</h2><p class="sub">Anyone with this link sees your position for up to 8 hours, until you stop sharing.</p>
    <input class="field" readonly value="${esc(s.url)}" aria-label="Share link">
    ${contactLinks(msg)}
    <div class="row" style="margin-top:10px"><button class="btn" id="cp">Copy link</button><button class="btn" id="ns">Share…</button></div>
    <button class="btn red block" id="stop" style="margin-top:10px">Stop sharing</button><button class="btn block" id="cl" style="margin-top:8px">Close</button>`);
  $("cp").onclick = async () => { try { await navigator.clipboard.writeText(s.url); toast("Link copied"); } catch (e) { toast("Copy the link from the box"); } };
  $("ns").onclick = () => shareText(msg);
  $("stop").onclick = () => { stopShare(); closeOverlay(); S.nav ? navSheet() : home(); };
  $("cl").onclick = closeOverlay;
}
function phoneDigits(p) { let d = String(p).replace(/\D/g, ""); if (d.length === 11 && d[0] === "0") d = d.slice(1); if (d.length === 10) d = "91" + d; return d; }
function contactLinks(msg) {
  if (!S.contacts.length) return `<p class="note">Add trusted contacts to message them in one tap. <a href="#" onclick="return false" id="addC">Add contacts</a></p>`;
  const list = [...S.contacts].sort((a, b) => (b.primary ? 1 : 0) - (a.primary ? 1 : 0));
  return list.map(c => { const d = phoneDigits(c.phone); return `<div class="item"><div class="grow"><b>${esc(c.name)}</b>${c.primary ? " ★" : ""}<br><small>+${d}</small></div>
    <a class="btn" href="https://wa.me/${d}?text=${encodeURIComponent(msg)}" target="_blank" rel="noopener">WhatsApp</a><a class="btn" href="sms:+${d}?&body=${encodeURIComponent(msg)}">SMS</a></div>`; }).join("");
}
document.addEventListener("click", e => { if (e.target.id === "addC") { closeOverlay(); contactsSheet(); } });
async function shareText(text) {
  if (navigator.share) { try { await navigator.share({ text }); return; } catch (e) { if (e.name === "AbortError") return; } }
  try { await navigator.clipboard.writeText(text); toast("Copied. Paste it into WhatsApp or SMS."); } catch (e) { overlay(`<h2>Copy this message</h2><textarea rows="4">${esc(text)}</textarea><button class="btn block" onclick="document.getElementById('overlay').classList.add('hidden')">Close</button>`); }
}

function sendLocation() {
  if (!S.me) { locate(false, true); return toast("Getting your location… tap again in a moment."); }
  const dest = S.to ? ` I'm walking to ${S.to.name}.` : "";
  shareText(`My location right now: https://maps.google.com/?q=${S.me.lat.toFixed(6)},${S.me.lng.toFixed(6)} (${new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}).${dest}`);
}

// ================================================================== SOS
function wireSOS() {
  const b = $("sos"); let t = null;
  const start = e => { e.preventDefault(); b.classList.add("holding"); vibrate(30); t = setTimeout(() => { b.classList.remove("holding"); t = null; sos(); }, 1200); };
  const cancel = () => { if (t) { clearTimeout(t); t = null; b.classList.remove("holding"); toast("Press and hold SOS for 1 second."); } };
  b.addEventListener("pointerdown", start); b.addEventListener("pointerup", cancel); b.addEventListener("pointerleave", cancel);
  b.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); sos(); } });
}
async function sos() {
  vibrate([300, 100, 300]);
  if (!STATIC) { if (!S.share) await startShare("sos"); else shareSend(true, "sos"); }
  const ll = S.me ? `https://maps.google.com/?q=${S.me.lat.toFixed(6)},${S.me.lng.toFixed(6)}` : "";
  const msg = `SOS! I need help. ${S.share ? "Live location: " + S.share.url : ""} ${ll ? "Last position: " + ll : ""} (sent from PedSafe at ${new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })})`;
  overlay(`<h2 style="color:var(--sos)">SOS</h2><p class="sub">Call emergency services, then alert your contacts. Messages open in WhatsApp or SMS: you tap Send.</p>
    <a class="btn red big" href="tel:112">Call 112 (emergency)</a>
    <div class="row" style="margin-top:8px"><a class="btn" href="tel:100">Police 100</a><a class="btn" href="tel:1091">Women 1091</a><a class="btn" href="tel:108">Ambulance 108</a></div>
    <h3>Alert trusted contacts</h3>${contactLinks(msg)}
    <div class="row" style="margin-top:8px"><button class="btn" id="sShare">Share SOS…</button><button class="btn" id="sAlarm">${siren ? "Stop alarm" : "Loud alarm"}</button></div>
    <button class="btn block" id="sHelp" style="margin-top:8px">Nearest police &amp; hospitals</button>
    <button class="btn block" id="sClose" style="margin-top:8px">I'm safe now</button>`);
  $("sShare").onclick = () => shareText(msg);
  $("sAlarm").onclick = () => { siren ? sirenOff() : sirenOn(); $("sAlarm").textContent = siren ? "Stop alarm" : "Loud alarm"; };
  $("sHelp").onclick = () => { closeOverlay(); helpSheet(S.me || S.map.getCenter()); };
  $("sClose").onclick = () => { sirenOff(); closeOverlay(); if (S.share) shareSend(true, "walking"); };
}
let actx = null, siren = null;
function sirenOn() { try { actx = actx || new AudioContext(); actx.resume(); const o = actx.createOscillator(), l = actx.createOscillator(), lg = actx.createGain(), g = actx.createGain();
  o.type = "sawtooth"; o.frequency.value = 950; l.frequency.value = 2.4; lg.gain.value = 400; l.connect(lg); lg.connect(o.frequency); g.gain.value = .5; o.connect(g); g.connect(actx.destination); o.start(); l.start(); siren = [o, l]; } catch (e) {} }
function sirenOff() { if (siren) { siren.forEach(x => { try { x.stop(); } catch (e) {} }); siren = null; } }

// ================================================================== check-in timer
function checkinSheet() {
  overlay(`<h2>Check-in timer</h2><p class="sub">If you don't tap “I'm safe” in time, your phone alarms and the SOS screen opens with your live location ready to send.</p>
    <div class="cat">${[["0.5", "30 s (demo)"], ["10", "10 min"], ["20", "20 min"], ["30", "30 min"], ["45", "45 min"], ["60", "1 hour"]].map(([v, l]) => `<button data-m="${v}">${l}</button>`).join("")}</div>
    <button class="btn block" id="cl" style="margin-top:12px">Cancel</button>`);
  $("ocard").querySelectorAll("[data-m]").forEach(b => b.onclick = () => { S.checkin = { end: Date.now() + (+b.dataset.m) * 60000 }; closeOverlay(); toast("Check-in timer started."); home(); tickCheckin(); });
  $("cl").onclick = closeOverlay;
}
function tickCheckin() {
  clearInterval(S.ciT);
  S.ciT = setInterval(() => {
    if (!S.checkin) return clearInterval(S.ciT);
    const left = S.checkin.end - Date.now();
    if ($("ciLeft")) $("ciLeft").textContent = left > 0 ? `${Math.floor(left / 60000)}:${String(Math.floor(left / 1000) % 60).padStart(2, "0")}` : "0:00";
    if (left <= 0) { clearInterval(S.ciT); checkinAlarm(); }
  }, 500);
}
function checkinStop() { S.checkin = null; clearInterval(S.ciT); sirenOff(); closeOverlay(); toast("Glad you're safe."); if (!S.nav) home(); }
function checkinAlarm() {
  sirenOn(); vibrate([500, 200, 500, 200, 500]); let n = 30;
  overlay(`<h2>Are you safe?</h2><p class="sub">Opening SOS in <b id="ciN">30</b> s.</p><button class="btn brand big" id="ok">I'm safe</button><button class="btn red big" id="go">Open SOS now</button>`);
  $("ok").onclick = checkinStop;
  $("go").onclick = () => { clearInterval(t); S.checkin = null; sirenOff(); sos(); };
  const t = setInterval(() => { n--; if ($("ciN")) $("ciN").textContent = n; if (n <= 0 || !S.checkin) { clearInterval(t); if (S.checkin) { S.checkin = null; sos(); } } }, 1000);
}

// ================================================================== fake call
function fakeSheet() {
  overlay(`<h2>Fake incoming call</h2><p class="sub">A realistic call screen to help you leave an uncomfortable situation.</p>
    <label class="note">Caller name</label><input class="field" id="fcN" value="${esc(S.settings.caller || "Amma")}">
    <div class="row" style="margin-top:12px"><button class="btn pri" data-d="0">Ring now</button><button class="btn" data-d="10">In 10 s</button><button class="btn" data-d="60">In 1 min</button></div>`);
  $("ocard").querySelectorAll("[data-d]").forEach(b => b.onclick = () => {
    S.settings.caller = $("fcN").value || "Amma"; store.set("settings", S.settings); closeOverlay();
    if (+b.dataset.d) toast(`Fake call in ${b.dataset.d} s.`);
    try { actx = actx || new AudioContext(); actx.resume(); } catch (e) {}
    setTimeout(fakeRing, +b.dataset.d * 1000);
  });
}
let ringT = null;
function fakeRing() {
  $("fcName").textContent = S.settings.caller || "Amma"; $("fcSub").textContent = "Incoming call…"; $("fakecall").classList.remove("hidden"); $("fcYes").classList.remove("hidden");
  const beep = () => { try { const o = actx.createOscillator(), g = actx.createGain(); o.frequency.value = 520; o.connect(g); g.connect(actx.destination); g.gain.setValueAtTime(.25, actx.currentTime);
    g.gain.setValueAtTime(0, actx.currentTime + .4); o.start(); o.stop(actx.currentTime + .45);
    setTimeout(() => { try { const o2 = actx.createOscillator(), g2 = actx.createGain(); o2.frequency.value = 660; o2.connect(g2); g2.connect(actx.destination); g2.gain.value = .25; o2.start(); o2.stop(actx.currentTime + .4); } catch (e) {} }, 500); } catch (e) {} vibrate([400, 200, 400]); };
  beep(); ringT = setInterval(beep, 2200);
}
$("fcNo").onclick = () => { clearInterval(ringT); $("fakecall").classList.add("hidden"); };
$("fcYes").onclick = () => { clearInterval(ringT); $("fcYes").classList.add("hidden"); let s = 0; $("fcSub").textContent = "00:00";
  const t = setInterval(() => { if ($("fakecall").classList.contains("hidden")) return clearInterval(t); s++; $("fcSub").textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; }, 1000); };

// ================================================================== nearby help
async function helpSheet(ll) {
  $("sheet").classList.remove("collapsed");
  sheet(`<h2>Help nearby</h2><p class="sub">Loading police stations and hospitals from OpenStreetMap…</p>`);
  let d; try { d = await (await fetch(`/api/help?lat=${ll.lat}&lng=${ll.lng}`)).json(); } catch (e) { d = { items: [], error: "No internet connection." }; }
  S.map.removePrefix("h-");
  const label = { police: "Police station", hospital: "Hospital", clinic: "Clinic", pharmacy: "Pharmacy", fuel: "Fuel station (usually staffed)" };
  d.items.forEach((it, i) => S.map.marker("h-" + i, it, it.kind === "police" ? "police" : it.kind === "hospital" || it.kind === "clinic" ? "hospital" : "help",
    { popup: `<b>${esc(it.name || label[it.kind])}</b><br>${esc(label[it.kind] || it.kind)} · ${km(it.distance)}` }));
  if (d.items.length) S.map.fit([[ll.lat, ll.lng], ...d.items.slice(0, 8).map(i => [i.lat, i.lng])], padding());
  sheet(`<h2>Help nearby</h2><p class="sub">${d.error ? esc(d.error) : "From OpenStreetMap. Names and phone numbers can be missing or out of date: in an emergency call 112."}</p>
   <div class="lines">${(S.cfg.helplines || []).map(h => `<a class="line" href="tel:${h.number}"><b>${h.number}</b>${esc(h.label)}</a>`).join("")}</div>
   ${d.items.map((it, i) => `<div class="item"><div class="grow"><b>${esc(it.name || label[it.kind])}</b><br><small>${esc(label[it.kind] || it.kind)} · ${km(it.distance)}${it.opening_hours ? " · " + esc(it.opening_hours) : ""}</small></div>
     ${it.phone ? `<a class="btn" href="tel:${esc(it.phone.split(";")[0].replace(/\s/g, ""))}">Call</a>` : ""}<button class="btn pri" data-w="${i}">Walk</button></div>`).join("") || (d.error ? "" : '<p class="note">Nothing mapped within 2 km.</p>')}
   <p class="note"><a href="#" id="back">← Back</a></p>`);
  $("sheetBody").querySelectorAll("[data-w]").forEach(b => b.onclick = () => { const it = d.items[+b.dataset.w]; S.map.removePrefix("h-"); setPlace("to", { lat: it.lat, lng: it.lng, name: it.name || label[it.kind] }); });
  $("back").onclick = e => { e.preventDefault(); S.map.removePrefix("h-"); home(); };
}

// ================================================================== community reports
async function loadReports() {
  if (STATIC && !S.cfg.api) return;
  if (!S.layers.reports || S.map.zoom() < 13) { S.map.removePrefix("rep-"); return; }
  const b = S.map.bounds(); if (!b) return;
  try {
    const d = await (await fetch(`/api/reports?s=${b.s}&w=${b.w}&n=${b.n}&e=${b.e}`)).json();
    S.map.removePrefix("rep-");
    d.reports.forEach(r => { S.reports[r.id] = r; S.map.marker("rep-" + r.id, r, "report", { popup: reportPopup(r) }); });
  } catch (e) {}
}
function reportPopup(r) {
  return `<b>${esc(r.label)}</b><br><small>Unverified community report · ${ago(r.created)}${r.last_seen - r.created > 3600 ? ` · last confirmed ${ago(r.last_seen)}` : ""}</small>
   ${r.note ? `<p style="margin:6px 0">“${esc(r.note)}”</p>` : ""}<small>${r.confirms} confirm · ${r.resolves} say it's fixed</small><br>
   <button class="chip" data-vote="confirm" data-id="${r.id}" style="margin-top:6px">Still a problem</button> <button class="chip" data-vote="resolve" data-id="${r.id}">Fixed / not true</button>`;
}
document.addEventListener("click", async e => {
  const b = e.target.closest("[data-vote]"); if (!b) return;
  try { const r = await (await fetch(`/api/reports/${b.dataset.id}/${b.dataset.vote}`, { method: "POST" })).json(); toast("Thanks, your vote is counted."); S.reports[r.id] = r; loadReports(); } catch (err) { toast("Could not send your vote."); }
});
function reportSheet() {
  S.reporting = true; $("crosshair").classList.remove("hidden"); $("sheet").classList.remove("collapsed");
  if (S.me) S.map.center(S.me, 17);
  const cats = S.cfg.report_categories || {}; let cat = null;
  sheet(`<h2>Report an unsafe spot</h2><p class="sub">Move the map so the cross marks the place. Reports are public, anonymous and labelled “unverified”.</p>
   <div class="cat">${Object.entries(cats).map(([k, v]) => `<button data-c="${k}" aria-pressed="false">${esc(v)}</button>`).join("")}</div>
   <textarea id="rNote" rows="2" maxlength="200" placeholder="Optional: what did you notice? (no names or phone numbers)"></textarea>
   <div class="row" style="margin-top:10px"><button class="btn pri" id="rSend" disabled>Submit report</button><button class="btn" id="rNo">Cancel</button></div>
   <p class="note">For crimes in progress call 112. Reports here do not reach the police.</p>`);
  $("sheetBody").querySelectorAll("[data-c]").forEach(b => b.onclick = () => { cat = b.dataset.c; $("sheetBody").querySelectorAll("[data-c]").forEach(x => x.setAttribute("aria-pressed", x === b)); $("rSend").disabled = false; });
  const done = () => { S.reporting = false; $("crosshair").classList.add("hidden"); home(); };
  $("rNo").onclick = done;
  $("rSend").onclick = async () => {
    const c = S.map.getCenter();
    try { const r = await fetch("/api/reports", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lat: c.lat, lng: c.lng, category: cat, note: $("rNote").value }) });
      const d = await r.json(); if (!r.ok) throw new Error(d.detail); toast("Thank you. Your report is on the map as unverified."); done(); loadReports();
    } catch (e) { toast(e.message || "Could not send the report."); }
  };
}
function layers() {
  overlay(`<h2>Map layers</h2>
   <p class="sub">Use the chips under the search box to turn layers on or off. Zoom in to street level to see them.</p>
   <div class="item"><span style="width:14px;height:14px;border-radius:50%;background:#e11d48;flex:none"></span><span class="grow"><b>Higher-risk spot</b><br><small>Known problem: unlit street at night, underpass, isolated land after dark, busy road with no footpath, or a report</small></span></div>
   <div class="item"><span style="width:12px;height:12px;border-radius:50%;background:#fb923c;flex:none"></span><span class="grow"><b>Caution spot</b><br><small>Same evidence, less severe overall</small></span></div>
   <p class="note">Spots are computed from OpenStreetMap at the selected hour. Streets with no data are never marked as risky or safe. These are not crime records.</p>
   <button class="btn block" id="lHelp" style="margin-top:10px">Show police &amp; hospitals here</button>
   <button class="btn block" id="lAbout" style="margin-top:8px">About the data</button>
   <button class="btn block" id="cl" style="margin-top:8px">Close</button>`);

  $("lHelp").onclick = () => { closeOverlay(); helpSheet(S.map.getCenter()); };
  $("lAbout").onclick = about; $("cl").onclick = closeOverlay;
}

// ================================================================== map layers: risk hotspots & safety points
const KIND = { police: ["Police station", "#1d4ed8", 7], hospital: ["Hospital", "#dc2626", 7], open247: ["Open 24×7", "#0f766e", 6],
  cctv: ["CCTV camera", "#7c3aed", 5], lamp: ["Street lamp", "#facc15", 3.5] };
function wireChips() {
  const noReports = STATIC && !S.cfg.api;
  document.querySelectorAll(".lchip").forEach(b => {
    if (b.dataset.l === "reports" && noReports) { b.remove(); return; }
    b.setAttribute("aria-pressed", !!S.layers[b.dataset.l]);
    b.onclick = () => { const k = b.dataset.l; S.layers[k] = !S.layers[k]; store.set("layers", S.layers); b.setAttribute("aria-pressed", S.layers[k]);
      if (k === "reports") loadReports(); else if (k === "demo") { S.demoSites = null; loadDemo(); if (S.res) plan(); } else loadLayers(); };
  });
}
let layerSeq = 0;
async function loadLayers() {
  const want = S.layers.hot || S.layers.lights || S.layers.help || S.layers.cctv, hint = $("hint");
  if (S.res) hint.classList.add("hidden");
  if (!want || S.map.zoom() < 15) {
    S.map.removePrefix("lay-");
    hint.classList.toggle("hidden", !want || !!S.res); hint.textContent = "Zoom in to see risk hotspots and safety points";
    return;
  }
  const b = S.map.bounds(), seq = ++layerSeq; if (!b) return;
  if (!S.res) hint.classList.remove("hidden"); hint.textContent = "Checking street lighting, footpaths and activity here…";
  let d;
  try { const r = await fetch(`/api/hotspots?s=${b.s}&w=${b.w}&n=${b.n}&e=${b.e}${S.when ? "&when=" + encodeURIComponent(S.when) : ""}`); d = await r.json(); if (!r.ok) throw new Error(d.detail); }
  catch (e) { if (seq === layerSeq) hint.textContent = "Couldn't load map safety data right now."; return; }
  if (seq !== layerSeq) return;
  if (d.zoom_in) { S.map.removePrefix("lay-"); hint.textContent = "Zoom in to see risk hotspots and safety points"; return; }
  S.map.removePrefix("lay-");
  const pts = k => d.points.filter(p => p.kind === k);
  const pointPopup = p => `<div class="pop"><b>${esc(p.name || KIND[p.kind][0])}</b><small>${esc(KIND[p.kind][0])} · OpenStreetMap</small></div>`;
  if (S.layers.lights) S.map.dots("lay-lamp", pts("lamp"), { color: () => KIND.lamp[1], radius: () => KIND.lamp[2], stroke: 0.6, popup: pointPopup });
  if (S.layers.cctv) S.map.dots("lay-cctv", pts("cctv"), { color: () => KIND.cctv[1], radius: () => KIND.cctv[2], popup: pointPopup });
  if (S.layers.help) S.map.dots("lay-help", d.points.filter(p => ["police", "hospital", "open247"].includes(p.kind)),
    { color: p => KIND[p.kind][1], radius: p => KIND[p.kind][2], stroke: 2, popup: pointPopup });
  if (S.layers.hot) S.map.dots("lay-hot", d.hotspots, { color: h => h.level === "high" ? "#e11d48" : "#fb923c", radius: h => h.level === "high" ? 8 : 6.5, opacity: 0.75, popup: hotPopup });
  const n = d.hotspots.length;
  if (S.res) hint.classList.add("hidden");
  hint.textContent = S.layers.hot ? (n ? `${n} risk spot${n > 1 ? "s" : ""} in view ${d.night ? "(night-time)" : "(daytime)"} · tap one for reasons` : `No known risk spots in view ${d.night ? "tonight" : "now"}`) + (d.incomplete ? " · partial data" : "") : "Safety points from OpenStreetMap";
}
const FNAME = { light: "Lighting", walk: "Footpath", people: "People around", open: "Openness", traffic: "Traffic safety", cctv: "CCTV", police: "Police nearby", help247: "24×7 help", transit: "Transit" };
function hotPopup(h) {
  const f = Object.entries(h.factors).filter(([k, v]) => v !== null && v < 50).map(([k]) => FNAME[k]).slice(0, 4);
  return `<div class="pop"><b style="color:${h.level === "high" ? "#be123c" : "#b45309"}">${h.level === "high" ? "Higher-risk spot" : "Caution spot"} · safety ${h.score}/100</b>
    <ul>${h.reasons.map(r => `<li>${esc(r)}</li>`).join("")}</ul>${f.length ? `<small>Weak here: ${f.map(esc).join(", ")}</small><br>` : ""}
    <small>From OpenStreetMap evidence${S.when ? "" : " at this hour"}, not crime records.</small></div>`;
}

// ================================================================== demo incidents (research dataset, simulated)
let demoData = null;
const DLEVEL = { high: "#991b1b", medium: "#dc2626", low: "#f87171" };
async function ensureDataset() { demoData = demoData || await (await fetch("/api/demo-incidents")).json(); return demoData; }
function drawDemoSites() {
  if (!S.layers.demo || !S.demoSites) { S.map.remove("demo-sites"); return; }
  S.map.dots("demo-sites", S.demoSites, { color: s => DLEVEL[s.level], radius: s => 5 + 2.3 * Math.log2(s.n + 1), opacity: 0.8, stroke: 2,
    popup: s => `<div class="pop"><b style="color:#991b1b">Incident site · ${s.n} incident${s.n > 1 ? "s" : ""} (demo)</b>
      <small>${esc(s.name || "")} · risk ${(+s.risk).toFixed(1)} (${esc(s.level)})</small>
      <ul>${Object.entries(s.types || {}).map(([t, n]) => `<li>${esc(t)}: ${n}</li>`).join("")}</ul>
      ${(s.incidents || []).length ? `<small>Top: ${s.incidents.slice(0, 2).map(i => `${esc(i.type)} (model confidence ${Math.round(i.confidence * 100)}%)`).join("; ")}</small><br>` : ""}
      <small><b>Simulated:</b> a record from the research dataset assigned to this street for the demo. Not a real event.</small></div>` });
}
let auditData = null;
const ALEVEL = { good: "#16a34a", fair: "#f59e0b", poor: "#dc2626" };
async function ensureAudits() { auditData = auditData || await (await fetch(new URL("static/demo_audits.json", document.baseURI))).json(); return auditData; }
function drawAudits() {
  if (!S.layers.demo || !S.audits) { S.map.remove("demo-audits"); return; }
  const pct = v => v === null || v === undefined ? "–" : Math.round(v * 100);
  S.map.dots("demo-audits", S.audits, { color: a => ALEVEL[a.level], radius: () => 5.5, opacity: 1, stroke: 2, above: true,
    popup: a => `<div class="pop"><b style="color:${ALEVEL[a.level]}">Street audit · ${a.level} (demo)</b>
      <small>Rated ${(1 + 4 * a.safety).toFixed(1)}/5 safe by ${a.raters} people</small>
      <ul><li>Lighting ${pct(a.f.light)}</li><li>Footpath ${pct(a.f.walk)}</li><li>People around ${pct(a.f.people)}</li><li>Openness ${pct(a.f.open)}</li><li>Traffic safety ${pct(a.f.traffic)}</li></ul>
      ${a.reasons && a.reasons.length ? `<small>“${esc(a.reasons[0])}”</small><br>` : ""}
      <small><b>Simulated placement:</b> a real rating of a real street (Streetception dataset, Frankfurt) assigned here ${esc(a.where || "")} for the demo.</small></div>` });
}
async function assignAround(p) {
  if (!S.layers.demo) return;
  try {
    await ensureDataset();
    const r = await fetch(`/api/streets?lat=${p.lat}&lng=${p.lng}&r=1000`), d = await r.json(); if (!r.ok) throw new Error(d.detail);
    if (!S.layers.demo || S.res) return;
    S.demoSites = PedSafeAssign.around(demoData.sites, p, d.points); drawDemoSites();
    try { const au = await ensureAudits(); if (!S.res) { S.audits = PedSafeAssign.auditsAround(au.audits, p, d.points); drawAudits(); } } catch (e) {}
    toast(`${S.demoSites.length} demo incident sites and ${S.audits ? S.audits.length : 0} street-audit points assigned near here (simulated).`);
    loadArea(p);
  } catch (e) { toast("Couldn't load streets here to place demo incidents. Try again in a moment."); }
}
async function loadDemo(skipAround) {
  $("demoBanner").classList.toggle("hidden", !S.layers.demo);
  document.querySelectorAll('.lchip[data-l="demo"]').forEach(b => b.setAttribute("aria-pressed", !!S.layers.demo));
  if (!S.layers.demo) { S.demoSites = null; S.audits = null; S.map.remove("demo-sites"); S.map.remove("demo-audits"); return; }
  if (S.demoSites) { drawAudits(); return drawDemoSites(); }
  if (!skipAround && !S.res) assignAround(S.from || S.me || S.map.getCenter());
}
async function runDemo() {
  const btn = $("runDemo"); if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spin"></span> Starting demo…'; }
  S.layers.demo = true; S.demoSites = null; S.audits = null; S.map.remove("demo-audits"); S.res = null; await loadDemo(true);
  const d = new Date(); d.setHours(22, 0, 0, 0); const v = new Date(d - d.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
  $("whenInput").value = v; S.when = v; $("whenLbl").textContent = "Leaving 10:00 PM (demo)"; $("whenBtn").classList.add("on");
  S.from = { lat: 12.96919, lng: 77.61826, name: "Demo start" }; $("from").value = S.from.name;
  S.to = { lat: 12.98088, lng: 77.59748, name: "Demo destination" }; $("to").value = S.to.name;
  toast("Demo: 10 pm walk across central Bengaluru with simulated incident data.");
  await plan();
  const isCoord = n => /^-?\d+\.\d+, -?\d+\.\d+$/.test(n);
  Promise.all([named(S.from), named(S.to)]).then(([a, b]) => { if (isCoord(a)) a = "Demo start"; if (isCoord(b)) b = "Demo destination"; if (S.from && S.from.name === "Demo start") { S.from.name = a; $("from").value = a; } if (S.to && S.to.name === "Demo destination") { S.to.name = b; $("to").value = b; } });
}
function howItWorks() {
  const m = demoData ? demoData.meta : null;
  overlay(`<h2>How PedSafe works</h2>
   <ol class="steps">
    <li><b>Candidate routes.</b> Walking routes from OpenStreetMap (OSRM foot profile), plus detours generated around incident sites near the direct line, so a safer alternative always exists to compare. Trips up to 10 km.</li>
    <li><b>Street evidence every 20 m.</b> Nine factors from OpenStreetMap: lighting, footpath, people around (open shops at this hour), openness, traffic safety, CCTV, police, 24×7 help, transit. Night and day use different weights, learned from 751 streets rated by people (see below).</li>
    <li><b>Incident risk field.</b> Each incident site spreads risk around it: severity of the crime × model confidence, fading with distance (Gaussian, σ = 120 m).</li>
    <li><b>Route score.</b> Each 20 m point is scaled down by nearby incidents and reports; the route score is half the average and half the worst 20% of the route (CVaR), with a range and confidence for missing data.</li>
    <li><b>Go around risk spots.</b> If the best route still passes within 60 m of a high/medium incident site or through a risk hotspot, PedSafe asks the router for routes that leave the route before the spot and pass 120–250 m to either side, then via a ring of points 150 m and 300 m around it, then 500 m to the side; it scores them and repeats (up to 4 rounds).</li>
    <li><b>Choose and explain.</b> Within a detour budget (35% or 300 m, whichever is more; 50% or 1 km when incidents are on), the safest route is the one that walks through the fewest high-risk spots, then medium ones, then has the best score. If no street goes around a spot, the app says so and marks it ⚠. Hotspots on the map use the same evidence.</li>
   </ol>
   <div class="formula">point safety  s = Σ wₖ·fₖ  (unknown fₖ = 0.5)<br>incident field E(p) = Σ riskᵢ · exp(−dᵢ² / 2σ²)<br>penalty       = 0.6 · (1 − e^(−E/2))<br>point score   = (s − reports) · (1 − penalty)<br>route score   = ½ · mean + ½ · CVaR₂₀  (mean of the worst 20% of route length)<br>range         = same score with unknown fₖ = 0.25 … 0.75<br>incident risk = Empirical Bayes: n̂ = w·μ + (1−w)·n,  w = 1/(1+μ/φ)</div>
   <h3>Weights learned from people (new)</h3>
   <p class="sub">The factor weights were fitted to <b>751 streets rated by 403 people</b> (Streetception): non-negative least squares on the factors people cited, blended 50/50 with the expert (Safetipin) weights. In 5-fold cross-validation repeated 5 times, the blend explains slightly more of people's ratings than the expert weights alone (R² 0.228 → 0.237, better in 20 of 25 folds). A small neural network (10→16→1) did <i>not</i> do better, so the app keeps the explainable weighted sum. People weighted <b>people around</b> and <b>openness</b> more, and footpaths less, than the experts.</p>
   <h3>Questions that change the decision (new)</h3>
   <p class="sub">Where street data is missing (lighting at night, footpaths), PedSafe works out, for each 60–250 m stretch, the route score if the answer were bad or good. It asks you <b>only</b> about stretches where your answer would change which route it recommends (the value of information), at most two at a time. Your yes/no answer replaces the unknown value within 50 m, stays on your phone, and the routes are re-checked straight away.</p>
   <h3>Research behind the score</h3>
   <ul class="why"><li><b>Risk-averse scoring (CVaR).</b> From risk-averse shortest-path routing (Gavriel, Hanasusanto &amp; Kuhn, IEEE CDC 2012; CVaR routing, IJCAI 2026): a walk is taken once, so the worst stretches matter more than the average.</li>
   <li><b>Empirical Bayes incident risk.</b> The Highway Safety Manual method for hotspot identification (Hauer et al.; recent comparisons favour it, e.g. Khattak et al., Sustainability 2024): blends a site's own count with the mean of similar sites to correct regression to the mean.</li>
   <li><b>Segment scoring from street features.</b> Same idea as recent safe-walk work scoring each street segment from lighting, crime and OSM/Mapillary data (UCL, 2025) and micro-scale walkability routing (ISPRS Annals 2026); factors follow the Safetipin audit.</li>
   <li><b>Uncertainty shown, not hidden.</b> The range and confidence come from how much of the route has mapped data.</li></ul>
   <h3>Demo street-audit data (lighting, footpath, people, openness, traffic)</h3>
   <p class="sub">${auditData ? `${auditData.meta.n_locations} street locations` : "751 street locations"} rated for perceived safety by 403 people in the <b>Streetception</b> study (Milias et al., AGILE GIScience 2023; open data, MIT licence). Their written reasons (“street lamps”, “wide pavement”, “dark”, “no sidewalk”…) are coded into factor values with a fixed keyword codebook: value = (pos + 0.5) / (pos + neg + 1).
   For the demo these real ratings are <b>assigned to streets</b> near the place you select and along your routes, every 80 m along the recommended route and about every 120 m elsewhere. Near an audit point (50 m), its observed values replace the map's guesses and its overall rating is blended in: s = ½·factors + ½·rating. Poor audits count as known risk evidence, so they form risk hotspots.
   <b>Placement rule:</b> the recommended route gets well-rated audits only; poor audits are placed at least 90 m away from it, so they never create a hotspot on it. They are simulated placements: real streets in Frankfurt, not audits of these streets.</p>
   <h3>Demo incident data</h3>
   <p class="sub">${m ? `${m.n_detections.toLocaleString()} detections from the project's 3D-CNN on UCF-Crime test videos, grouped into ${m.n_incidents} incidents (${m.n_sites} site records).` : "Detections from the project's 3D-CNN on UCF-Crime test videos."}
   For the demo these records are <b>assigned to real streets near the place you select</b>: around a selected point, or along the route corridor once you plan a walk (denser near the direct line, never at your start or destination, at least 120 m apart, highest-risk records at the busiest spots, same layout every time for the same trip). They are <b>simulated</b>. Plug in real geocoded incident data and the same scoring works unchanged.</p>
   <p class="note">Hotspot dots (red/orange) come only from known street evidence; incident sites (dark red circles, size = number of incidents) appear only when “Demo incidents” is on.</p>
   <button class="btn block" id="cl">Close</button>`);
  $("cl").onclick = closeOverlay;
}

// ================================================================== contacts & settings
function contactsSheet() {
  const list = S.contacts.map((c, i) => `<div class="item"><div class="grow"><b>${esc(c.name)}</b> ${c.primary ? "★" : ""}<br><small>+${phoneDigits(c.phone)}</small></div>
    <button class="btn" data-p="${i}">${c.primary ? "Primary" : "Make primary"}</button><button class="btn" data-x="${i}" aria-label="Remove ${esc(c.name)}">✕</button></div>`).join("");
  overlay(`<h2>Trusted contacts</h2><p class="sub">Stored only on this phone. SOS and live-sharing messages go to them via WhatsApp or SMS.</p>
   ${list || '<p class="note">No contacts yet.</p>'}
   <input class="field" id="cN" placeholder="Name" autocomplete="name"><input class="field" id="cP" placeholder="Mobile number (10 digits)" inputmode="tel" autocomplete="tel">
   <button class="btn pri block" id="cAdd" style="margin-top:10px">Add contact</button>
   <h3>Your name</h3><input class="field" id="me" value="${esc(S.settings.myName || "")}" placeholder="Shown to people following your live location">
   <button class="btn block" id="cl" style="margin-top:12px">Done</button>`);
  $("cAdd").onclick = () => { const n = $("cN").value.trim(), p = $("cP").value.trim(); if (!n || phoneDigits(p).length < 11) return toast("Enter a name and a valid mobile number.");
    S.contacts.push({ name: n, phone: p, primary: !S.contacts.length }); store.set("contacts", S.contacts); contactsSheet(); };
  $("ocard").querySelectorAll("[data-p]").forEach(b => b.onclick = () => { S.contacts.forEach((c, i) => c.primary = i === +b.dataset.p); store.set("contacts", S.contacts); contactsSheet(); });
  $("ocard").querySelectorAll("[data-x]").forEach(b => b.onclick = () => { S.contacts.splice(+b.dataset.x, 1); if (S.contacts.length && !S.contacts.some(c => c.primary)) S.contacts[0].primary = true; store.set("contacts", S.contacts); contactsSheet(); });
  $("cl").onclick = () => { S.settings.myName = $("me").value.trim(); store.set("settings", S.settings); closeOverlay(); if (!S.nav) home(); };
}
function about() {
  overlay(`<h2>How safety is measured</h2>
   <p class="sub">PedSafe scores the walking environment, not crime. Bengaluru police do not publish incident records with locations and times, so PedSafe does not show any “crime incidents”.</p>
   <h3>What goes into a route's score</h3>
   <ul class="why"><li><b>Lighting</b>: street lamps and lit=yes/no tags mapped in OpenStreetMap.</li>
   <li><b>Footpath</b>: mapped sidewalks and pedestrian ways; quiet residential streets.</li>
   <li><b>People around</b>: shops, eateries, banks within 50 m; at night only places open now (from their opening hours).</li>
   <li><b>Transit</b>: bus stops and metro entrances within 150 m.</li>
   <li><b>Police</b>: a police station within 600 m.</li>
   <li><b>CCTV</b>: surveillance cameras mapped within 40 m.</li>
   <li><b>Openness</b>: underpasses, and parks, woods or construction land after dark, lower the score.</li>
   <li><b>Traffic safety</b>: busy roads without a footpath, and high speed limits, lower the score.</li>
   <li><b>24×7 help</b>: a hospital or a place open 24/7 within 150 m.</li>
   <li><b>Community reports</b>: unsafe spots marked by other users, always shown as unverified; they expire after 60 days unless confirmed.</li></ul>
   <p class="note">These follow the factors of the Safetipin safety audit used by Indian cities (lighting, walk path, people, visibility, security, public transport).</p>
   <h3>How the route score is built</h3>
   <ul class="why"><li>Every 20 m along the route gets a score from the factors above.</li>
   <li>The route score is half the average and half the <b>worst 20% of the route</b> (CVaR, a risk-averse measure from routing research), so a short dark or isolated stretch is not averaged away.</li>
   <li>Each score comes with a <b>range and confidence</b>: high when most of the route has mapped lighting and footpaths, low when much of it is unmapped.</li></ul>
   <h3>Honest limits</h3>
   <ul class="why"><li>OpenStreetMap is volunteer-mapped: if lighting isn't mapped on a street, the app says “unknown” and scores it as neutral, never as safe.</li>
   <li>A higher score is better conditions, not a guarantee. Stay alert and use SOS if needed.</li>
   <li>Earlier versions of this project showed video-model “detections” placed on camera locations. They were not real Bengaluru events and are no longer shown.</li></ul>
   <p class="note">Walking routes: FOSSGIS OSRM (OpenStreetMap). Map: ${S.map.engine === "maplibre" ? "OpenFreeMap vector tiles (© OpenMapTiles, © OpenStreetMap contributors), drawn with MapLibre" : "© OpenStreetMap contributors"}. No API keys. Place search: Photon / Nominatim (OpenStreetMap).</p>
   <button class="btn block" id="cl">Close</button>`);
  $("cl").onclick = closeOverlay;
}

window.PedSafe = { setPlace, plan, sos };   // small hook for automated UI tests
boot();
})();
