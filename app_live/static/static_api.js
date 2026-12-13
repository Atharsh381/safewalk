/* PedSafe static mode (GitHub Pages): there is no Python server, so this file answers the app's
   /api/* requests in the browser. It is a line-by-line port of app_live/{geo,scoring,sources,server}.py
   and calls the same public services directly: FOSSGIS OSRM (walking routes), Overpass (OpenStreetMap
   features), Photon (search). Community reports and live-share links need a server and are not offered.
   Loaded only when window.PEDSAFE_STATIC is true. */
(function () {
  "use strict";
  const OSRM = "https://routing.openstreetmap.de/routed-foot/route/v1/foot";
  const OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"];
  const PHOTON = "https://photon.komoot.io";
  const CENTER = { lat: 12.9716, lng: 77.5946, name: "Bengaluru" };
  const HELPLINES = [{ number: "112", label: "Emergency (police, fire, ambulance)" }, { number: "100", label: "Police" },
    { number: "1091", label: "Women helpline" }, { number: "108", label: "Ambulance" }, { number: "1098", label: "Child helpline" }];

  // ------------------------------------------------------------------ geo.py
  const R = 6371000, rad = d => d * Math.PI / 180;
  function haversine(a, b) { const p1 = rad(a[0]), p2 = rad(b[0]), dp = p2 - p1, dl = rad(b[1] - a[1]);
    const h = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2; return 2 * R * Math.asin(Math.min(1, Math.sqrt(h))); }
  function Proj(lat0, lng0) { const kx = Math.cos(rad(lat0)) * Math.PI * R / 180, ky = Math.PI * R / 180;
    return { xy: p => [(p[1] - lng0) * kx, (p[0] - lat0) * ky], ll: (x, y) => [lat0 + y / ky, lng0 + x / kx] }; }
  const pathLength = pts => { let s = 0; for (let i = 0; i < pts.length - 1; i++) s += haversine(pts[i], pts[i + 1]); return s; };
  function samplePath(pts, step = 20) {
    const out = []; if (pts.length < 2) return pts.length ? [[pts[0], 0, 0]] : [];
    let total = 0, carry = 0; out.push([pts[0], 0, step / 2]);
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1], d = haversine(a, b); if (d === 0) continue;
      let pos = step - carry;
      while (pos <= d) { const f = pos / d; out.push([[a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f], total + pos, step]); pos += step; }
      carry = d - (pos - step); total += d;
    }
    out.push([pts[pts.length - 1], total, step / 2]); return out;
  }
  function segDist(px, py, ax, ay, bx, by) { const dx = bx - ax, dy = by - ay, L = dx * dx + dy * dy;
    const t = L === 0 ? 0 : Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / L)); return Math.hypot(px - (ax + t * dx), py - (ay + t * dy)); }
  function Grid(cell) { const b = new Map(), k = (x, y) => Math.floor(x / cell) + "," + Math.floor(y / cell);
    return {
      addPoint(x, y, item) { const key = k(x, y); (b.get(key) || b.set(key, []).get(key)).push([x, y, item]); },
      addSegment(ax, ay, bx, by, item) { const n = Math.max(1, Math.floor(Math.hypot(bx - ax, by - ay) / cell) + 1), seen = new Set();
        for (let i = 0; i <= n; i++) { const key = k(ax + (bx - ax) * i / n, ay + (by - ay) * i / n); if (!seen.has(key)) { seen.add(key); (b.get(key) || b.set(key, []).get(key)).push([ax, ay, bx, by, item]); } } },
      *near(x, y, r) { const i0 = Math.floor((x - r) / cell), i1 = Math.floor((x + r) / cell), j0 = Math.floor((y - r) / cell), j1 = Math.floor((y + r) / cell);
        for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) { const v = b.get(i + "," + j); if (v) yield* v; } } };
  }
  function simplify(pts, tol = 15) {
    if (pts.length < 3) return pts.slice(); const pr = Proj(pts[0][0], pts[0][1]), xy = pts.map(pr.xy), keep = pts.map(() => false);
    keep[0] = keep[pts.length - 1] = true; const st = [[0, pts.length - 1]];
    while (st.length) { const [i, j] = st.pop(); let best = 0, bi = -1;
      for (let k = i + 1; k < j; k++) { const d = segDist(...xy[k], ...xy[i], ...xy[j]); if (d > best) { best = d; bi = k; } }
      if (best > tol && bi > 0) { keep[bi] = true; st.push([i, bi], [bi, j]); } }
    return pts.filter((_, i) => keep[i]);
  }
  function overlapRatio(a, b, tol = 25) {
    if (a.length < 2 || b.length < 2) return 0; const pr = Proj(a[0][0], a[0][1]), g = Grid(60), bx = b.map(pr.xy);
    for (let i = 0; i < bx.length - 1; i++) g.addSegment(...bx[i], ...bx[i + 1], null);
    const s = samplePath(a, 25); let hit = 0;
    for (const [p] of s) { const [x, y] = pr.xy(p); for (const q of g.near(x, y, tol)) if (q.length === 5 && segDist(x, y, q[0], q[1], q[2], q[3]) <= tol) { hit++; break; } }
    return hit / Math.max(1, s.length);
  }

  // ------------------------------------------------------------------ scoring.py
  const COMMERCIAL = new Set(["restaurant", "cafe", "fast_food", "bank", "atm", "pharmacy", "fuel", "marketplace", "bus_station", "clinic", "hospital"]);
  const MAJOR = new Set(["trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link", "tertiary", "tertiary_link"]);
  const QUIET = new Set(["residential", "living_street", "unclassified"]), ISOLATED = new Set(["service", "track", "path", "steps", "bridleway", "cycleway"]);
  const PED = new Set(["footway", "pedestrian", "corridor"]);
  const ISO_LAND = [["leisure", "park"], ["leisure", "garden"], ["landuse", "construction"], ["landuse", "brownfield"], ["landuse", "greenfield"],
    ["landuse", "forest"], ["landuse", "grass"], ["landuse", "meadow"], ["natural", "wood"], ["natural", "scrub"]];
  const FACTORS = ["light", "walk", "people", "open", "traffic", "cctv", "police", "help247", "transit"];
  // learned from 751 human-rated streets, blended with the expert prior (tools/learn_weights.py; same as scoring.py)
  const W_DAY = { light: 0.03, walk: 0.0913, people: 0.2679, open: 0.1739, traffic: 0.1069, cctv: 0.08, police: 0.1, help247: 0.05, transit: 0.1 };
  const W_NIGHT = { light: 0.1983, walk: 0.0787, people: 0.2309, open: 0.1499, traffic: 0.0922, cctv: 0.08, police: 0.07, help247: 0.05, transit: 0.05 };
  const SIDEWALK = ["both", "left", "right", "yes", "separate"];
  const isNight = h => h >= 19 || h < 6;
  const DAYS = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"];
  function openAt(oh, when) {            // when = {wd: 0..6 (Mo=0), minute}
    if (!oh) return null; const s = oh.trim(); if (s === "24/7") return true;
    const day = DAYS[when.wd], minute = when.minute; let result = null, parsed = 0;
    for (let rule of s.split(";")) {
      rule = rule.trim(); if (!rule) continue;
      const m = rule.match(/^((?:[A-Z][a-z](?:-[A-Z][a-z])?,?)+)?\s*((?:\d{1,2}:\d{2}-\d{1,2}:\d{2}\+?,?\s*)+|off|closed)$/);
      if (!m) return null; parsed++;
      const days = m[1], times = m[2]; let applies = true;
      if (days) { applies = false;
        for (const part of days.replace(/,$/, "").split(",")) {
          if (part.includes("-")) { const [a, b] = part.split("-"); if (!DAYS.includes(a) || !DAYS.includes(b)) return null;
            const ia = DAYS.indexOf(a), ib = DAYS.indexOf(b), di = DAYS.indexOf(day); applies = applies || (ia <= ib ? di >= ia && di <= ib : di >= ia || di <= ib); }
          else if (DAYS.includes(part)) applies = applies || part === day; else return null; } }
      if (!applies) continue;
      if (times === "off" || times === "closed") { result = false; continue; }
      result = false;
      for (const sp of times.matchAll(/(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})/g)) {
        const a = +sp[1] * 60 + +sp[2]; let b = +sp[3] * 60 + +sp[4]; if (b <= a) b += 1440;
        if ((a <= minute && minute < b) || (a <= minute + 1440 && minute + 1440 < b)) result = true; }
    }
    if (result === null && parsed) return false; return result;
  }
  const speed = t => { const m = String(t.maxspeed || "").match(/^\d+/); return m ? +m[0] : null; };
  function pip(x, y, poly) { let inside = false; for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) { const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-12) + xi) inside = !inside; } return inside; }
  function Features(osm, pr) {
    const F = { pr, ways: Grid(40), lamps: Grid(40), pois: Grid(60), transit: Grid(100), cctv: Grid(60), help: Grid(100), police: [], areas: [], points: [],
      counts: { lamps: 0, ways: 0, pois: 0, transit: 0, police: 0, cctv: 0, areas: 0 } }, seen = new Set();
    function point(x, y, t, ll) {
      let kind = null;
      if (t.highway === "street_lamp") { F.lamps.addPoint(x, y, t); F.counts.lamps++; kind = "lamp"; }
      else if (t.highway === "bus_stop" || t.railway === "station" || t.railway === "subway_entrance" || t.public_transport === "station" || t.amenity === "bus_station") { F.transit.addPoint(x, y, t); F.counts.transit++; }
      if (t.man_made === "surveillance") { F.cctv.addPoint(x, y, t); F.counts.cctv++; kind = "cctv"; }
      if (t.amenity === "police") { F.police.push([x, y, t]); F.counts.police++; kind = "police"; }
      if (t.amenity === "hospital" || t.opening_hours === "24/7") { F.help.addPoint(x, y, t); kind = kind || (t.amenity === "hospital" ? "hospital" : "open247"); }
      if ("shop" in t || COMMERCIAL.has(t.amenity)) { F.pois.addPoint(x, y, t); F.counts.pois++; }
      if (kind) F.points.push({ kind, lat: ll[0], lng: ll[1], name: t.name || "" });
    }
    for (const e of osm.elements || []) {
      const key = e.type + e.id; if (seen.has(key)) continue; seen.add(key); const t = e.tags || {};
      if (e.type === "node") { const [x, y] = pr.xy([e.lat, e.lon]); point(x, y, t, [e.lat, e.lon]); }
      else if (e.type === "way" && e.geometry) {
        const lls = e.geometry.map(p => [p.lat, p.lon]), g = lls.map(pr.xy);
        if (t.highway) { F.counts.ways++; for (let i = 0; i < g.length - 1; i++) F.ways.addSegment(...g[i], ...g[i + 1], t); continue; }
        const lab = ISO_LAND.find(([a, b]) => t[a] === b);
        if (lab && g.length >= 4 && g[0][0] === g[g.length - 1][0] && g[0][1] === g[g.length - 1][1]) {
          const xs = g.map(p => p[0]), ys = g.map(p => p[1]);
          F.areas.push([Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys), g, t.name || lab[0] + "=" + lab[1]]); F.counts.areas++; }
        else if (t.amenity === "police" || t.amenity === "hospital") {
          const c = [g.reduce((s, p) => s + p[0], 0) / g.length, g.reduce((s, p) => s + p[1], 0) / g.length];
          point(c[0], c[1], t, [lls.reduce((s, p) => s + p[0], 0) / lls.length, lls.reduce((s, p) => s + p[1], 0) / lls.length]); }
      }
    }
    F.nearestWay = (x, y, r = 25) => { let best = r, bt = null; for (const s of F.ways.near(x, y, r)) { const d = segDist(x, y, s[0], s[1], s[2], s[3]); if (d < best) { best = d; bt = s[4]; } } return bt; };
    F.count = (idx, x, y, r, pred) => { let n = 0; for (const p of idx.near(x, y, r)) if ((p[0] - x) ** 2 + (p[1] - y) ** 2 <= r * r && (!pred || pred(p[2]))) n++; return n; };
    F.areaAt = (x, y) => { for (const a of F.areas) if (a[0] <= x && x <= a[2] && a[1] <= y && y <= a[3] && pip(x, y, a[4])) return a[5]; return null; };
    return F;
  }
  const REPORT_W = { harassment: .35, theft: .3, isolated: .2, lighting: .2, dogs: .15, footpath: .1, traffic: .15, other: .1 };
  function sampleFactors(F, x, y, when, reps = []) {
    const night = isNight(when.hour), way = F.nearestWay(x, y) || {}, hw = way.highway || "", f = {}, neg = [];
    const lamps = F.count(F.lamps, x, y, 30), lit = way.lit;
    if (lamps) f.light = 1; else if (["yes", "24/7", "automatic", "limited"].includes(lit)) f.light = lit !== "limited" ? 1 : 0.6;
    else if (lit === "no") { f.light = 0; if (night) neg.push("Street is mapped as unlit"); } else f.light = null;
    const sw = way.sidewalk || way["sidewalk:both"] || "";
    if (PED.has(hw)) f.walk = 1; else if (SIDEWALK.includes(sw)) f.walk = 1;
    else if (["no", "none"].includes(sw)) { f.walk = 0.25; neg.push("No footpath (mapped)"); } else if (QUIET.has(hw)) f.walk = 0.7; else if (ISOLATED.has(hw)) f.walk = 0.4; else f.walk = null;
    if (night) { const on = F.count(F.pois, x, y, 50, t => openAt(t.opening_hours || "", when) === true), unk = F.count(F.pois, x, y, 50, t => openAt(t.opening_hours || "", when) === null);
      let p = Math.min(1, (on + 0.35 * unk) / 4); if (MAJOR.has(hw)) p = Math.max(p, 0.35); f.people = p;
      if (on + unk === 0 && hw && !MAJOR.has(hw)) neg.push("No shops or eateries nearby: likely deserted at night"); }
    else { const p = Math.min(1, F.count(F.pois, x, y, 50) / 4); f.people = MAJOR.has(hw) ? Math.max(p, 0.5) : p; }
    const area = F.areaAt(x, y), tunnel = ["yes", "building_passage"].includes(way.tunnel) || way.covered === "yes" || way.footway === "underpass";
    if (tunnel) { f.open = night ? 0.1 : 0.4; neg.push("Underpass / tunnel"); }
    else if (area && night) { f.open = 0.2; neg.push(`Through ${area} after dark`); } else f.open = area ? 0.8 : 1;
    const spd = speed(way);
    if (PED.has(hw)) f.traffic = 1; else if (QUIET.has(hw)) f.traffic = 0.9; else if (ISOLATED.has(hw)) f.traffic = 0.8;
    else if (MAJOR.has(hw)) { let tr = SIDEWALK.includes(sw) ? 0.8 : ["no", "none"].includes(sw) ? 0.2 : 0.45; if (spd && spd >= 50) tr -= 0.1;
      f.traffic = Math.max(0, tr); if (["no", "none"].includes(sw)) neg.push("Busy road without footpath"); }
    else f.traffic = hw ? 0.6 : null;
    f.cctv = F.count(F.cctv, x, y, 40) ? 1 : 0;
    f.police = F.police.some(p => (p[0] - x) ** 2 + (p[1] - y) ** 2 < 600 ** 2) ? 1 : 0;
    f.help247 = F.count(F.help, x, y, 150) ? 1 : 0;
    f.transit = F.count(F.transit, x, y, 150) ? 1 : 0;
    let pen = 0; const hits = [];
    for (const [rx, ry, rep] of reps) if ((rx - x) ** 2 + (ry - y) ** 2 <= 1600) { pen += (REPORT_W[rep.category] || 0.1) * Math.min(1, 0.5 + 0.25 * (rep.confirms || 1)); hits.push(rep.id); }
    return { f, neg, report_penalty: Math.min(0.5, pen), report_ids: hits, hw, night };
  }
  function incidentField(sites, pr, sigma = 120) {
    const g = Grid(3 * sigma), two = 2 * sigma * sigma, r = 3 * sigma;
    for (const st of sites) { const [x, y] = pr.xy([st.lat, st.lng]); g.addPoint(x, y, st); }
    return (x, y) => { let t = 0; for (const [px, py, st] of g.near(x, y, r)) { const d2 = (px - x) ** 2 + (py - y) ** 2; if (d2 <= r * r) t += st.risk * Math.exp(-d2 / two); } return t; };
  }
  const PASS_M = 60;      // a route "passes through" an incident site within 60 m (about one block)
  const isHot = s => (s.neg.some(r => !r.startsWith("No shops")) || s.report_ids.length > 0) && s.base < 0.5;
  function areaScore(F, center, when, reports = [], radius = 300, step = 40, incidents = null, audits = null, observations = null) {
    const pr = F.pr, [cx, cy] = pr.xy(center), reps = reports.map(r => [...pr.xy([r.lat, r.lng]), r]), OG = observations && observations.length ? obsIndex(observations, pr) : null;
    const E = incidents && incidents.length ? incidentField(incidents, pr) : null, AG = audits && audits.length ? auditIndex(audits, pr) : null, rows = [], n = Math.floor(radius / step);
    for (let i = -n; i <= n; i++) for (let j = -n; j <= n; j++) {
      const x = cx + i * step, y = cy + j * step;
      if ((i * step) ** 2 + (j * step) ** 2 > radius * radius || !F.nearestWay(x, y, 20)) continue;
      const s = sampleFactors(F, x, y, when, reps); if (AG) applyAudit(s, AG, x, y); if (OG) applyObs(s, OG, x, y);
      const k = 1 - incidentPenalty(E ? E(x, y) : 0); s.base = scoreSample(s); s.score = s.base * k; s.lo = scoreSample(s, 0.25) * k; s.hi = scoreSample(s, 0.75) * k; s.w = 1; rows.push(s); }
    if (!rows.length) return null;
    const L = rows.length, avg = k => rows.reduce((a, r) => a + (r.f[k] !== null ? r.f[k] : 0), 0) / L, known = k => rows.filter(r => r.f[k] !== null).length / L;
    return { ...scoreBlock(rows, L), points: rows.length, radius_m: radius, hotspots: rows.filter(isHot).length, night: isNight(when.hour),
      factors: Object.fromEntries(FACTORS.map(k => [k, Math.round(100 * avg(k))])),
      coverage: { light: Math.round(100 * known("light")), walk: Math.round(100 * known("walk")), traffic: Math.round(100 * known("traffic")) } };
  }
  function routeHotspots(rows) {           // risk hotspots the route walks through, one per consecutive run (its worst point)
    const out = []; let cur = null;
    for (const r of rows) { if (isHot(r)) { if (!cur || r.base < cur.base) cur = r; } else if (cur) { out.push(cur); cur = null; } }
    if (cur) out.push(cur);
    return out.map(r => { const rs = r.neg.filter(n => !n.startsWith("No shops"));
      return { lat: +r.p[0].toFixed(6), lng: +r.p[1].toFixed(6), at_m: Math.round(r.d), level: r.base < 0.35 ? "high" : "medium", reasons: rs.length ? rs : ["Community report (unverified)"] }; });
  }
  const incidentPenalty = e => 0.6 * (1 - Math.exp(-e / 2));
  function scoreSample(s, fill = 0.5) { const W = s.night ? W_NIGHT : W_DAY; let t = 0; for (const k in W) t += W[k] * (s.f[k] !== null ? s.f[k] : fill);
    if (s.audit != null) t = 0.5 * t + 0.5 * s.audit;          // an audit point here: blend in the auditors' overall rating
    return Math.max(0, Math.min(1, t - s.report_penalty)); }
  const AUDIT_R = 50, AUDIT_NEG = { light: "Audit: poorly lit", walk: "Audit: poor or no footpath", people: "Audit: deserted", open: "Audit: hidden / enclosed spot", traffic: "Audit: dangerous traffic" };
  function auditIndex(audits, pr) { const g = Grid(AUDIT_R); for (const a of audits) { const [x, y] = pr.xy([a.lat, a.lng]); g.addPoint(x, y, a); } return g; }
  function applyAudit(s, g, x, y) {          // observed audit values replace map-derived values near the point
    let best = null, bd = AUDIT_R * AUDIT_R;
    for (const [px, py, a] of g.near(x, y, AUDIT_R)) { const d = (px - x) ** 2 + (py - y) ** 2; if (d <= bd) { best = a; bd = d; } }
    if (!best) return;
    for (const k of Object.keys(best.f)) { const v = best.f[k]; if (v === null || v === undefined || !(k in s.f)) continue; s.f[k] = v; if (v <= 0.3 && (k !== "light" || s.night)) s.neg.push(AUDIT_NEG[k]); }
    s.audit = best.safety; s.audit_id = best.id;
  }
  const CVAR_ALPHA = 0.2, CVAR_LAMBDA = 0.5;   // worst 20% of the route; score = (1-l)*mean + l*CVaR
  function cvarLow(vals, ws, alpha = CVAR_ALPHA) { const L = ws.reduce((a, b) => a + b, 0) || 1, need = alpha * L, idx = vals.map((v, i) => i);
    idx.sort((i, j) => vals[i] - vals[j] || ws[i] - ws[j]); let acc = 0, tot = 0;
    for (const i of idx) { const take = Math.min(ws[i], need - acc); if (take <= 0) break; tot += vals[i] * take; acc += take; } return acc ? tot / acc : 0; }
  function riskAverse(vals, ws) { const L = ws.reduce((a, b) => a + b, 0) || 1, mean = vals.reduce((a, v, i) => a + v * ws[i], 0) / L; return (1 - CVAR_LAMBDA) * mean + CVAR_LAMBDA * cvarLow(vals, ws); }
  function scoreBlock(rows, L) { const ws = rows.map(r => r.w), sc = rows.map(r => r.score), lo = riskAverse(rows.map(r => r.lo), ws), hi = riskAverse(rows.map(r => r.hi), ws);
    const width = Math.round(100 * hi) - Math.round(100 * lo);
    return { score: Math.round(100 * riskAverse(sc, ws)), score_mean: Math.round(100 * rows.reduce((a, r) => a + r.w * r.score, 0) / L), score_worst20: Math.round(100 * cvarLow(sc, ws)),
      score_range: [Math.round(100 * lo), Math.round(100 * hi)], confidence: width <= 8 ? "high" : width <= 16 ? "medium" : "low" }; }
  const OBS_NEG = { light: "Walker answer: not lit", walk: "Walker answer: no usable footpath" };
  const ASK_FACTORS = { light: "Is this street well lit at night?", walk: "Is there a usable footpath here?" }, ASK_MIN_M = 60, ASK_MAX_M = 250;
  function obsIndex(obs, pr) { const g = Grid(AUDIT_R); for (const o of obs) { const [x, y] = pr.xy([o.lat, o.lng]); g.addPoint(x, y, o); } return g; }
  function applyObs(s, g, x, y) {            // a walker's own yes/no answer overrides that one factor within 50 m
    const best = {};
    for (const [px, py, o] of g.near(x, y, AUDIT_R)) { const d = (px - x) ** 2 + (py - y) ** 2; if (d <= AUDIT_R * AUDIT_R && (!best[o.factor] || d < best[o.factor][0])) best[o.factor] = [d, o]; }
    for (const k of Object.keys(best)) { const o = best[k][1]; if (!(k in s.f)) continue; s.f[k] = o.value;
      if (o.value <= 0.3 && (k !== "light" || s.night)) s.neg.push(OBS_NEG[k]); (s.obs_ids = s.obs_ids || []).push(o.id); }
  }
  function unknownStretches(rows, night, limit = 12) {   // street-sized pieces (60-250 m) with an unknown key factor
    const ws = rows.map(r => r.w), out = [];
    for (const k of night ? ["light", "walk"] : ["walk"]) {
      let i = 0;
      while (i < rows.length) {
        if (rows[i].f[k] !== null) { i++; continue; }
        let j = i, L = 0;
        while (j < rows.length && rows[j].f[k] === null && L + rows[j].w <= ASK_MAX_M) { L += rows[j].w; j++; }
        if (j === i) { L += rows[j].w; j++; }
        if (L >= ASK_MIN_M) {
          const res = {};
          for (const [v, name] of [[0, "if_bad"], [1, "if_good"]]) { const vals = rows.map(r => r.score);
            for (let t = i; t < j; t++) { const r2 = { ...rows[t], f: { ...rows[t].f, [k]: v } }; vals[t] = scoreSample(r2) * rows[t].kinc; }
            res[name] = Math.round(100 * riskAverse(vals, ws)); }
          const mid = rows[Math.floor((i + j - 1) / 2)], pts = []; let last = null;
          for (let t = i; t < j; t++) if (last === null || rows[t].d - last >= 80) { pts.push([+rows[t].p[0].toFixed(6), +rows[t].p[1].toFixed(6)]); last = rows[t].d; }
          out.push({ factor: k, from_m: Math.round(rows[i].d), to_m: Math.round(rows[j - 1].d), length_m: Math.round(L), lat: +mid.p[0].toFixed(6), lng: +mid.p[1].toFixed(6), points: pts, ...res });
        }
        i = j;
      }
    }
    out.sort((a, b) => (b.if_good - b.if_bad) - (a.if_good - a.if_bad));
    return out.slice(0, limit);
  }
  function scoreRoute(coords, F, when, reports = [], incidents = null, audits = null, observations = null) {
    const reps = reports.map(r => [...F.pr.xy([r.lat, r.lng]), r]), E = incidents && incidents.length ? incidentField(incidents, F.pr) : null, AG = audits && audits.length ? auditIndex(audits, F.pr) : null;
    const OG = observations && observations.length ? obsIndex(observations, F.pr) : null;
    const rows = samplePath(coords, 20).map(([p, d, w]) => { const [x, y] = F.pr.xy(p), s = sampleFactors(F, x, y, when, reps); if (AG) applyAudit(s, AG, x, y); if (OG) applyObs(s, OG, x, y); s.inc = E ? E(x, y) : 0;
      s.base = scoreSample(s); const k = 1 - incidentPenalty(s.inc); s.kinc = k; s.score = s.base * k; s.lo = scoreSample(s, 0.25) * k; s.hi = scoreSample(s, 0.75) * k; s.d = d; s.w = w; s.p = p; return s; });
    const L = rows.reduce((a, r) => a + r.w, 0) || 1, avg = k => rows.reduce((a, r) => a + r.w * (r.f[k] !== null ? r.f[k] : 0), 0) / L;
    const known = k => rows.reduce((a, r) => a + (r.f[k] !== null ? r.w : 0), 0) / L, night = isNight(when.hour);
    const share = pred => Math.round(100 * rows.reduce((a, r) => a + (pred(r) ? r.w : 0), 0) / L);
    function runs(pred, minLen) { const out = []; let start = null, len = 0, last = null;
      for (const r of rows.concat([null])) { if (r && pred(r)) { if (!start) { start = r; len = 0; } len += r.w; last = r; }
        else if (start) { if (len >= minLen) out.push({ from_m: Math.round(start.d), to_m: Math.round(last.d), length_m: Math.round(len), lat: start.p[0], lng: start.p[1] }); start = null; } } return out; }
    const dark = night ? runs(r => r.f.light === 0 || (r.f.light === null && !MAJOR.has(r.hw) && r.f.people < 0.25), 80) : [];
    const isolated = night ? runs(r => r.f.people < 0.15 && !MAJOR.has(r.hw), 150) : [];
    const unsafe = runs(r => r.f.open <= 0.2 || (r.f.traffic !== null && r.f.traffic <= 0.2), 40);
    const band = r => r.score >= 0.62 ? "good" : r.score >= 0.45 ? "ok" : "poor"; const pieces = []; let cur = null;
    for (const r of rows) { const b = band(r); if (cur && cur.band === b) cur.coords.push(r.p); else { if (cur) cur.coords.push(r.p); cur = { band: b, coords: [r.p] }; pieces.push(cur); } }
    let inc = null;
    if (E) { const passed = [];
      for (const st of incidents) { const [sx, sy] = F.pr.xy([st.lat, st.lng]); let dmin = Infinity, at = 0;
        for (const r of rows) { const [rx, ry] = F.pr.xy(r.p), d = Math.hypot(sx - rx, sy - ry); if (d < dmin) { dmin = d; at = r.d; } }
        if (dmin <= PASS_M) passed.push({ id: st.id, n: st.n, level: st.level, lat: st.lat, lng: st.lng, at_m: Math.round(at) }); }
      passed.sort((a, b) => a.at_m - b.at_m);
      inc = { sites: passed, count: passed.reduce((a, q) => a + q.n, 0), high: passed.filter(q => q.level === "high").length,
        exposure: Math.round(rows.reduce((a, r) => a + r.w * r.inc, 0) / 1000 * 100) / 100 }; }
    const hot = routeHotspots(rows), au = new Map(); rows.forEach(r => { if (r.audit_id) au.set(r.audit_id, r.audit); });
    const av = [...au.values()];
    return { ...scoreBlock(rows, L), unknowns: unknownStretches(rows, isNight(when.hour)), observations_used: new Set(rows.flatMap(r => r.obs_ids || [])).size, audits: AG ? { points: av.length, poor: av.filter(v => v < 0.45).length, good: av.filter(v => v >= 0.7).length } : null, hotspots: hot, hotspots_high: hot.filter(h => h.level === "high").length, incidents: inc,
      factors: Object.fromEntries(FACTORS.map(k => [k, Math.round(100 * avg(k))])),
      coverage: { light: Math.round(100 * known("light")), walk: Math.round(100 * known("walk")), traffic: Math.round(100 * known("traffic")) },
      dark_stretches: dark, isolated_stretches: isolated, unsafe_stretches: unsafe, reports_on_route: [...new Set(rows.flatMap(r => r.report_ids))].sort((a, b) => a - b),
      lit_share: share(r => (r.f.light || 0) >= 0.75), footpath_share: share(r => (r.f.walk || 0) >= 0.75), busy_share: share(r => r.f.people >= 0.5), cctv_share: share(r => r.f.cctv === 1),
      pieces, night, samples: rows.filter((_, i) => i % Math.max(1, Math.floor(rows.length / 400)) === 0).map(r => ({ d: Math.round(r.d), score: Math.round(100 * r.score), light: r.f.light })) };
  }
  function explain(best, fastest) {
    if (best === fastest) return ["The shortest route is also the best-scoring one we found."];
    const b = best.safety, f = fastest.safety, out = [];
    if (b.lit_share > f.lit_share + 5) out.push(`${b.lit_share}% of it runs past good street lighting (mapped or audited) vs ${f.lit_share}% on the shortest route.`);
    if (b.busy_share > f.busy_share + 5) out.push(`${b.busy_share}% passes shops or busy roads (more people around) vs ${f.busy_share}%.`);
    if (b.footpath_share > f.footpath_share + 5) out.push(`${b.footpath_share}% has a mapped footpath vs ${f.footpath_share}%.`);
    if (b.cctv_share > f.cctv_share + 5) out.push(`${b.cctv_share}% is within sight of mapped CCTV vs ${f.cctv_share}%.`);
    for (const [key, word] of [["dark_stretches", "dark stretch"], ["unsafe_stretches", "underpass / isolated / no-footpath stretch"]]) {
      const nd = b[key].length, nf = f[key].length; if (nf > nd) out.push(`Avoids ${nf - nd} ${word}${nf - nd > 1 && word.endsWith("stretch") ? "es" : ""} on the shortest route.`); }
    const rf = f.reports_on_route.length, rb = b.reports_on_route.length;
    if (rf > rb) out.push(`Avoids ${rf - rb} community-reported unsafe spot${rf - rb > 1 ? "s" : ""} (unverified reports).`);
    if (b.incidents && f.incidents && f.incidents.count > b.incidents.count) { const bi = b.incidents, fi = f.incidents;
      out.unshift(`Passes ${bi.sites.length} incident site${bi.sites.length !== 1 ? "s" : ""} (${bi.count} incidents) instead of ${fi.sites.length} (${fi.count} incidents) on the fastest route [demo data].`); }
    return out.length ? out : ["Slightly better lighting, footpaths or activity overall (see the factor bars)."];
  }
  const NEG_ORDER = ["Underpass / tunnel", "Street is mapped as unlit", "Busy road without footpath", "No footpath (mapped)", "No shops or eateries nearby: likely deserted at night"];
  function hotspots(F, [s, w, n, e], when, reports = [], step = 45, limit = 700) {
    const pr = F.pr, [x0, y0] = pr.xy([s, w]), [x1, y1] = pr.xy([n, e]), reps = reports.map(r => [...pr.xy([r.lat, r.lng]), r]), out = [];
    for (let y = y0; y <= y1 && out.length < limit; y += step) for (let x = x0; x <= x1 && out.length < limit; x += step) {
      if (F.nearestWay(x, y, 20) === null) continue;
      const smp = sampleFactors(F, x, y, when, reps), sc = scoreSample(smp), strong = smp.neg.filter(r => !r.startsWith("No shops"));
      if ((strong.length || smp.report_ids.length) && sc < 0.5) {
        const negs = new Set(smp.neg); if (negs.has("Busy road without footpath")) negs.delete("No footpath (mapped)");
        const [lat, lng] = pr.ll(x, y), reasons = [...negs].sort((a, b) => (NEG_ORDER.indexOf(a) < 0 ? 9 : NEG_ORDER.indexOf(a)) - (NEG_ORDER.indexOf(b) < 0 ? 9 : NEG_ORDER.indexOf(b)));
        if (smp.report_ids.length) reasons.push(`${smp.report_ids.length} community report(s) (unverified)`);
        out.push({ lat: +lat.toFixed(6), lng: +lng.toFixed(6), score: Math.round(100 * sc), level: sc < 0.35 ? "high" : "medium", reasons,
          factors: Object.fromEntries(Object.entries(smp.f).map(([k, v]) => [k, v === null ? null : Math.round(100 * v)])) });
      } }
    return out;
  }

  // ------------------------------------------------------------------ sources.py
  const cache = new Map();
  function getJSON(url, ms = 12000) {                 // caches the in-flight promise: concurrent callers share one request
    if (cache.has(url)) return cache.get(url);
    const p = (async () => { const c = new AbortController(), t = setTimeout(() => c.abort(), ms);
      try { const r = await fetch0(url, { signal: c.signal }); if (!r.ok) throw new Error(new URL(url).host + " " + r.status); return await r.json(); }
      finally { clearTimeout(t); } })();
    cache.set(url, p); p.catch(() => cache.delete(url)); return p;
  }
  function overpass(q) {
    if (cache.has(q)) return cache.get(q);
    const p = (async () => { let last;
      for (const u of OVERPASS) { try { const c = new AbortController(), t = setTimeout(() => c.abort(), 45000);
        const r = await fetch0(u, { method: "POST", body: new URLSearchParams({ data: q }), signal: c.signal }); clearTimeout(t);
        if (!r.ok) throw new Error("Overpass " + r.status); return await r.json(); } catch (e) { last = e; } }
      throw last || new Error("Overpass unavailable"); })();
    cache.set(q, p); p.catch(() => cache.delete(q)); return p;
  }
  async function osrm(points, alternatives) {
    const url = `${OSRM}/${points.map(p => `${p[1].toFixed(6)},${p[0].toFixed(6)}`).join(";")}?overview=full&geometries=geojson&steps=true${alternatives ? "&alternatives=3" : ""}`;
    const d = await getJSON(url); if (d.code !== "Ok") throw new Error("OSRM " + d.code);
    return d.routes.map(r => ({ coords: r.geometry.coordinates.map(c => [c[1], c[0]]), distance: r.distance,
      steps: r.legs.flatMap(l => l.steps.map(s => ({ type: s.maneuver.type, modifier: s.maneuver.modifier, name: s.name || "", distance: s.distance, loc: [s.maneuver.location[1], s.maneuver.location[0]] }))) }));
  }
  const BLOCK = `node["highway"="street_lamp"]{A};way["highway"]["highway"!~"^(motorway|motorway_link|construction|proposed|raceway|bus_guideway)$"]{A};node["shop"]{A};node["amenity"~"^(restaurant|cafe|fast_food|bank|atm|pharmacy|fuel|police|hospital|clinic|bus_station|marketplace|place_of_worship|college|school)$"]{A};way["amenity"~"^(police|hospital|marketplace|fuel)$"]{A};node["highway"="bus_stop"]{A};node["railway"~"^(station|subway_entrance)$"]{A};node["public_transport"="station"]{A};node["man_made"="surveillance"]{A};way["leisure"~"^(park|garden)$"]{A};way["landuse"~"^(construction|brownfield|greenfield|forest|grass|meadow)$"]{A};way["natural"~"^(wood|scrub)$"]{A};`;

  const TILE = 0.01, tiles = new Map();
  async function tile(ty, tx) {
    const k = ty + "_" + tx; if (tiles.has(k)) return tiles.get(k);
    const s = ty * TILE, w = tx * TILE, box = `(${s.toFixed(4)},${w.toFixed(4)},${(s + TILE).toFixed(4)},${(w + TILE).toFixed(4)})`;
    const p = overpass("[out:json][timeout:40];(" + BLOCK.replaceAll("{A}", box) + ");out body geom;").catch(e => { tiles.delete(k); throw e; });
    tiles.set(k, p); return p;
  }
  const API = (window.PEDSAFE_API || "").replace(/\/$/, "");   // optional server for shared reports & live sharing

  let demoP = null;
  const demoSites = () => (demoP = demoP || fetch0(new URL("static/demo_incidents.json", location.href)).then(r => r.json()).then(d => d.sites).catch(() => { demoP = null; return []; }));
  function avoidPoints(a, b, sites) {
    const pr = Proj(a[0], a[1]), [ax, ay] = pr.xy(a), [bx, by] = pr.xy(b), dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy || 1, L = Math.sqrt(L2), nx = -dy / L, ny = dx / L, near = [];
    for (const st of sites) { if (st.level === "low") continue; const [sx, sy] = pr.xy([st.lat, st.lng]), t = ((sx - ax) * dx + (sy - ay) * dy) / L2;
      if (t > 0.05 && t < 0.95 && Math.abs((sx - ax) * nx + (sy - ay) * ny) < 300) near.push([st.risk, sx, sy]); }
    near.sort((p, q) => q[0] - p[0] || q[1] - p[1] || q[2] - p[2]);
    return near.slice(0, 2).flatMap(([, sx, sy]) => [1, -1].map(side => pr.ll(sx + side * nx * 380, sy + side * ny * 380)));
  }

  // ------------------------------------------------------------------ server.py
  function viaPoints(a, b) { const pr = Proj(a[0], a[1]), [ax, ay] = pr.xy(a), [bx, by] = pr.xy(b), d = Math.hypot(bx - ax, by - ay);
    if (d < 300) return []; const nx = -(by - ay) / d, ny = (bx - ax) / d;
    return [[0.5, 0.22], [0.5, -0.22], [0.35, 0.14], [0.65, -0.14]].map(([f, o]) => pr.ll(ax + (bx - ax) * f + nx * o * d, ay + (by - ay) * f + ny * o * d)); }
  function gmapsUrl(a, b, c) { const L = pathLength(c), pts = []; let acc = 0, i = 0;
    for (const t of (L > 600 ? [0.25, 0.5, 0.75].map(f => L * f) : [])) { while (i < c.length - 1 && acc + haversine(c[i], c[i + 1]) < t) { acc += haversine(c[i], c[i + 1]); i++; } pts.push(c[i]); }
    let u = `https://www.google.com/maps/dir/?api=1&origin=${a[0].toFixed(6)},${a[1].toFixed(6)}&destination=${b[0].toFixed(6)},${b[1].toFixed(6)}&travelmode=walking`;
    if (pts.length) u += "&waypoints=" + encodeURIComponent(pts.map(p => `${p[0].toFixed(6)},${p[1].toFixed(6)}`).join("|")); return u; }
  function istNow(iso) {                 // the hour/day that matters is local time in India
    const d = iso ? new Date(iso) : new Date(); const ist = new Date(d.getTime() + (330 + d.getTimezoneOffset()) * 60000);
    return { hour: ist.getHours(), wd: (ist.getDay() + 6) % 7, minute: ist.getHours() * 60 + ist.getMinutes(), iso: d.toISOString() }; }
  function cleanObs(items) {
    return (items || []).slice(0, 300).filter(o => o && ["light", "walk"].includes(o.factor) && (o.value === 0 || o.value === 1))
      .map(o => ({ id: String(o.id || "").slice(0, 40), lat: +o.lat, lng: +o.lng, factor: o.factor, value: +o.value })).filter(o => isFinite(o.lat) && isFinite(o.lng));
  }
  function cmpKey(a, b) { for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i] ? -1 : 1; return 0; }
  function ask(safest, others) {             // decision-aware questions: unknown stretches whose answer would change the pick
    if (!others.length || !safest.safety) return [];
    const runner = others.reduce((x, y) => lessKey(y, x) ? y : x), keyWith = (r, sc) => { const k = rankKey(r); k[k.length - 2] = -sc; return k; }, out = [];
    const name = r => (r.label || "other").toLowerCase();
    for (const u of safest.safety.unknowns || []) if (cmpKey(keyWith(safest, u.if_bad), rankKey(runner)) > 0)
      out.push({ ...u, route_id: safest.id, on: "recommended", swing: u.if_good - u.if_bad, effect: `If not, the ${name(runner)} route (${runner.safety.score}) would be safer than this one (${u.if_bad}).` });
    for (const u of runner.safety.unknowns || []) if (cmpKey(keyWith(runner, u.if_good), rankKey(safest)) < 0) {
      const tie = u.if_good === safest.safety.score;
      out.push({ ...u, route_id: runner.id, on: "alternative", swing: u.if_good - u.if_bad, effect: `If yes, the ${name(runner)} route ` + (tie ? `would be just as safe (${u.if_good}) and shorter, so we'd recommend it.` : `(${u.if_good}) would beat the current pick (${safest.safety.score}).`) }); }
    out.sort((a, b) => b.swing - a.swing); out.forEach(q => q.question = ASK_FACTORS[q.factor]);
    return out.slice(0, 3);
  }
  function cleanAudits(items) {
    return (items || []).slice(0, 400).map(a => { try { const f = {}; for (const k of ["light", "walk", "people", "open", "traffic"]) { const v = a.f ? a.f[k] : null; f[k] = v === null || v === undefined ? null : Math.max(0, Math.min(1, +v)); }
      return { id: String(a.id || "").slice(0, 40), lat: +a.lat, lng: +a.lng, safety: Math.max(0, Math.min(1, +a.safety)), f }; } catch (e) { return null; } })
      .filter(a => a && isFinite(a.lat) && isFinite(a.lng) && isFinite(a.safety));
  }
  function cleanSites(items) {
    return (items || []).slice(0, 150).map(s => ({ id: String(s.id || "").slice(0, 40), lat: +s.lat, lng: +s.lng, risk: Math.max(0, Math.min(50, +s.risk || 0)),
      n: Math.trunc(+s.n || 1), level: ["high", "medium", "low"].includes(s.level) ? s.level : "low" })).filter(s => isFinite(s.lat) && isFinite(s.lng));
  }
  async function viaRoute(pts) { try { return await osrm(pts, false); } catch (e) { return []; } }
  function blockers(item) {              // spots a safer route should go around: demo sites (high/medium) by risk, then high hotspots
    const s = item.safety || {}, inc = ((s.incidents || {}).sites || []).filter(q => q.level !== "low").map(q => ({ ...q, kind: "incident" }));
    inc.sort((p, q) => (p.level !== "high") - (q.level !== "high") || q.n - p.n);
    return inc.concat((s.hotspots || []).map(h => ({ ...h, kind: "hotspot" })).sort((p, q) => (p.level !== "high") - (q.level !== "high")));
  }
  const GO_AROUND = [[120, 250], "ring150", "ring300", [500]];   // per attempt at the same spot: sideways offsets (m) or a ring
  function avoidAround(coords, spots, pr, offsets = [250]) {   // waypoint lists: beside each spot + one sidestepping all on one side
    const xy = coords.map(p => pr.xy(p)), out = [], sides = new Map(), cum = [0];
    for (let k = 1; k < xy.length; k++) cum.push(cum[k - 1] + Math.hypot(xy[k][0] - xy[k - 1][0], xy[k][1] - xy[k - 1][1]));
    const anchor = at => at < 150 || at > cum[cum.length - 1] - 150 ? [] : [coords[cum.findIndex(c => c >= at)]];   // keeps the rest of the route
    const nearest = (sx, sy) => { let i = 0, bd = Infinity; xy.forEach(([x, y], k) => { const d = (x - sx) ** 2 + (y - sy) ** 2; if (d < bd) { bd = d; i = k; } }); return i; };
    if (typeof offsets === "string") { const rad = +offsets.slice(4);   // ring: 8 waypoints around the spot, direction-free (junctions, bends)
      for (const sp of spots) { const [sx, sy] = pr.xy([sp.lat, sp.lng]), i = nearest(sx, sy);
        for (let t = 0; t < 8; t++) { const ang = t * Math.PI / 4; out.push(anchor(cum[i] - rad - 250).concat([pr.ll(sx + rad * Math.cos(ang), sy + rad * Math.sin(ang))], anchor(cum[i] + rad + 250))); } }
      return out; }
    for (const sp of spots) { const [sx, sy] = pr.xy([sp.lat, sp.lng]); let i = 0, bd = Infinity;
      xy.forEach(([x, y], k) => { const d = (x - sx) ** 2 + (y - sy) ** 2; if (d < bd) { bd = d; i = k; } });
      const j0 = Math.max(0, i - 3), j1 = Math.min(xy.length - 1, i + 3), dx = xy[j1][0] - xy[j0][0], dy = xy[j1][1] - xy[j0][1], L = Math.hypot(dx, dy) || 1, nx = -dy / L, ny = dx / L;
      const tx = dx / L, ty = dy / L;
      for (const off of offsets) for (const side of [1, -1]) { const v = pr.ll(sx + side * nx * off, sy + side * ny * off), k = off + ":" + side;
        out.push(anchor(cum[i] - 200 - off).concat([pr.ll(sx - tx * 200 + side * nx * off, sy - ty * 200 + side * ny * off), pr.ll(sx + tx * 200 + side * nx * off, sy + ty * 200 + side * ny * off)], anchor(cum[i] + 200 + off))); if (!sides.has(k)) sides.set(k, []); sides.get(k).push([i, v]); } }
    if (spots.length > 1) for (const pts of sides.values()) out.push(pts.sort((p, q) => p[0] - q[0]).map(p => p[1]));
    return out;
  }
  function rankKey(r) { const s = r.safety, inc = (s.incidents || {}).sites || [];
    return [inc.filter(q => q.level === "high").length, inc.filter(q => q.level === "medium").length, s.hotspots_high || 0, (s.hotspots || []).length, -s.score, r.distance]; }
  const lessKey = (x, y) => { const a = rankKey(x), b = rankKey(y); for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i]; return false; };
  const bestOf = list => list.reduce((x, y) => lessKey(y, x) ? y : x);
  const aroundQ = rs => "[out:json][timeout:40];(" + rs.map(r => BLOCK.replaceAll("{A}", `(around:60,${simplify(r.coords, 12).map(p => p[0].toFixed(5) + "," + p[1].toFixed(5)).join(",")})`)).join("") + ");out body geom;";

  async function route(body, phase) {
    const a = [body.origin.lat, body.origin.lng], b = [body.destination.lat, body.destination.lng], crow = haversine(a, b);
    if (crow < 30) return [400, { detail: "Start and destination are the same place." }];
    if (crow > 10000) return [400, { detail: `That is ${(crow / 1000).toFixed(1)} km in a straight line. PedSafe plans walks up to 10 km from the start.` }];
    const when = istNow(body.when), sites = body.incidents ? cleanSites(body.incidents) : body.demo ? await demoSites() : [], audits = cleanAudits(body.audits), obs = cleanObs(body.observations);
    if (phase === "quick") {
      let rs; try { rs = await osrm([a, b], true); } catch (e) { return [503, { detail: "The walking-route service is unreachable. Please try again in a minute." }]; }
      rs.sort((x, y) => x.distance - y.distance);
      return [200, { phase: "quick", provenance: { router: "FOSSGIS OSRM (foot profile, OpenStreetMap data)" }, routes: rs.slice(0, 3).map((r, i) => ({ id: i,
        coords: r.coords.map(p => [+p[0].toFixed(6), +p[1].toFixed(6)]), distance: Math.round(r.distance), duration: Math.round(r.distance / 1.3), steps: r.steps,
        google_maps_url: gmapsUrl(a, b, r.coords), offline: false, safety: null, label: i ? "Alternative" : "Fastest", reasons: [] })) }];
    }
    const jobs = [osrm([a, b], true)].concat(viaPoints(a, b).concat(sites.length ? avoidPoints(a, b, sites) : []).map(v => osrm([a, v, b], false)));
    let routes = []; (await Promise.allSettled(jobs)).forEach(r => { if (r.status === "fulfilled") routes = routes.concat(r.value); });
    if (!routes.length) return [503, { detail: "The walking-route service is unreachable. Please try again in a minute." }];
    routes.sort((x, y) => x.distance - y.distance); const base = routes[0].distance, keep = [];
    for (const r of routes) { if (r.distance > base * 1.8) continue;
      if (keep.some(k => overlapRatio(r.coords, k.coords) > 0.88 && overlapRatio(k.coords, r.coords) > 0.88)) continue; keep.push(r); if (keep.length >= 6) break; }
    let F = null, err = null, counts = {}, reports = [];
    let raw = [];
    try { raw = (await overpass(aroundQ(keep))).elements || [];
      F = Features({ elements: raw }, Proj(a[0], a[1])); counts = F.counts;
      if (API) { const la = keep.flatMap(r => r.coords.map(p => p[0])), lo = keep.flatMap(r => r.coords.map(p => p[1]));
        try { reports = (await (await fetch0(`${API}/api/reports?s=${Math.min(...la) - .003}&w=${Math.min(...lo) - .003}&n=${Math.max(...la) + .003}&e=${Math.max(...lo) + .003}`)).json()).reports || []; } catch (x) {} } }
    catch (e) { err = `OpenStreetMap feature service unavailable (${e.message}). Routes are shown without safety scores.`;
      if (sites.length || audits.length) { F = Features({ elements: [] }, Proj(a[0], a[1])); err = "Street data unavailable: scored on demo data only."; } }
    const make = (r, i) => ({ id: i, coords: r.coords.map(p => [+p[0].toFixed(6), +p[1].toFixed(6)]), distance: Math.round(r.distance),
      duration: Math.round(r.distance / 1.3), steps: r.steps, google_maps_url: gmapsUrl(a, b, r.coords), offline: false, safety: F ? scoreRoute(r.coords, F, when, reports, sites.length ? sites : null, audits.length ? audits : null, obs.length ? obs : null) : null });
    const out = keep.map(make);
    const fastest = out.reduce((x, y) => x.distance <= y.distance ? x : y);
    const budget = sites.length ? Math.max(body.max_detour ?? 0.35, 0.5) : (body.max_detour ?? 0.35), extraM = Math.max(budget * fastest.distance, sites.length ? 1000 : 300);
    const within = () => { const ok = out.filter(r => r.distance - fastest.distance <= extraM); return ok.length ? ok : [fastest]; };
    let rerouted = 0;
    if (F && !err) {   // go-around search: while the best route walks through a risk spot, route beside those spots and re-rank (3 rounds)
      const pr = Proj(a[0], a[1]);
      const tries = new Map(), tag = sp => sp.lat.toFixed(4) + "," + sp.lng.toFixed(4);
      for (let round = 0; round < 4; round++) {
        const best = bestOf(within()), spots = blockers(best).filter(sp => (tries.get(tag(sp)) || 0) < GO_AROUND.length).slice(0, 3);
        if (!spots.length) break;
        let vias = [];
        for (const sp of spots) { const t = tries.get(tag(sp)) || 0; vias = vias.concat(avoidAround(best.coords, [sp], pr, GO_AROUND[t])); tries.set(tag(sp), t + 1); }
        if (spots.length > 1) vias = vias.concat(avoidAround(best.coords, spots, pr, [250]).slice(-2));
        const got = (await Promise.all(vias.map(v => viaRoute([a, ...v, b])))).flat();
        const fresh = [];
        for (const r of got) { if (r.distance - fastest.distance > extraM) continue;
          if (out.concat(fresh).some(k => overlapRatio(r.coords, k.coords) > 0.9 && overlapRatio(k.coords, r.coords) > 0.9)) continue; fresh.push(r); }
        if (!fresh.length) continue;
        try { const ids = new Set(raw.map(e => e.type + e.id)); raw = raw.concat(((await overpass(aroundQ(fresh))).elements || []).filter(e => !ids.has(e.type + e.id))); F = Features({ elements: raw }, pr); } catch (e) {}
        rerouted += fresh.length;
        out.forEach(r => r.safety = scoreRoute(r.coords, F, when, reports, sites.length ? sites : null, audits.length ? audits : null, obs.length ? obs : null));
        fresh.forEach(r => out.push(make(r, out.length)));
      }
    }
    out.forEach(r => r.detour = +(r.distance / fastest.distance - 1).toFixed(3));
    let order;
    if (F) {
      const safest = bestOf(within()), left = blockers(safest);
      safest.still_passes = { incidents: left.filter(q => q.kind === "incident").length, hotspots: left.filter(q => q.kind === "hotspot").length };
      const rest = out.filter(r => r !== safest && r !== fastest);
      let balanced = rest.length ? rest.reduce((x, y) => (y.safety.score - 60 * y.detour > x.safety.score - 60 * x.detour) ? y : x) : null;
      if (balanced && balanced.safety.score <= fastest.safety.score) balanced = null;
      safest.label = safest !== fastest ? "Safest" : "Safest & fastest"; if (!fastest.label) fastest.label = "Fastest"; if (balanced) balanced.label = "Balanced";
      out.forEach(r => r.reasons = r !== fastest ? explain(r, fastest) : []);
      order = [safest].concat(balanced ? [balanced] : [], fastest !== safest ? [fastest] : []);
      const okSet = within(), others = okSet.filter(r => r !== safest);
      if (others.length) { const runner = others.reduce((x, y) => lessKey(y, x) ? y : x);
        if (!order.includes(runner) && ask(safest, [runner]).length) { runner.label = runner.label || "Alternative"; runner.reasons = runner !== fastest ? explain(runner, fastest) : []; order.push(runner); } }
      safest.ask = ask(safest, order.filter(r => r !== safest && okSet.includes(r))); }
    else { fastest.label = "Fastest"; order = [fastest].concat(out.filter(r => r !== fastest).slice(0, 2)); order.forEach(r => { r.label = r.label || "Alternative"; r.reasons = []; }); }
    return [200, { routes: order, rerouted_candidates: rerouted, when: when.iso, night: isNight(when.hour), scoring_error: err, reports_considered: reports.length,
      provenance: { router: "FOSSGIS OSRM (foot profile, OpenStreetMap data)", features: F ? "OpenStreetMap via Overpass API" : null, feature_counts: counts,
        reports: API ? "Community reports from PedSafe users: unverified" : "Community reports: not connected in this build", not_used: "No crime-incident records: Bengaluru police do not publish geocoded incident data.",
        demo: sites.length ? "DEMO incidents: research-model detections on UCF-Crime videos assigned to real Bengaluru camera positions. Simulated, not real events." : null } }];
  }
  async function search(p) {
    const url = `${PHOTON}/api/?q=${encodeURIComponent(p.get("q"))}&lat=${p.get("lat")}&lon=${p.get("lng")}&limit=8&lang=en`;
    try { const d = await getJSON(url, 8000);
      return [200, { results: d.features.slice(0, 6).map(f => { const q = f.properties;
        return { name: q.name || q.street || p.get("q"), detail: [q.street, q.district || q.locality, q.city, q.country].filter(Boolean).join(", "), lat: f.geometry.coordinates[1], lng: f.geometry.coordinates[0], source: "Photon / OpenStreetMap" }; }) }]; }
    catch (e) { return [503, { detail: "Place search is unavailable right now. Tap the map to pick a point." }]; }
  }
  async function reverse(p) { try { const d = await getJSON(`${PHOTON}/reverse?lat=${p.get("lat")}&lon=${p.get("lng")}&lang=en`, 8000), q = d.features[0].properties;
    return [200, { name: [q.name, q.street, q.district || q.locality].filter(Boolean).join(", ") }]; } catch (e) { return [200, { name: `${(+p.get("lat")).toFixed(5)}, ${(+p.get("lng")).toFixed(5)}` }]; } }
  async function help(p) {
    const lat = +p.get("lat"), lng = +p.get("lng"), q = `[out:json][timeout:25];(nwr["amenity"~"^(police|hospital|clinic|pharmacy|fuel)$"](around:2000,${lat.toFixed(5)},${lng.toFixed(5)}););out center;`;
    try { const d = await overpass(q), rank = { police: 0, hospital: 1, clinic: 2, pharmacy: 3, fuel: 4 };
      const items = d.elements.map(e => { const t = e.tags || {}, la = e.lat ?? (e.center || {}).lat, lo = e.lon ?? (e.center || {}).lon; if (la == null) return null;
        return { kind: t.amenity, name: t.name || t["name:en"] || "", phone: t.phone || t["contact:phone"] || "", opening_hours: t.opening_hours || "", lat: la, lng: lo, distance: Math.round(haversine([lat, lng], [la, lo])) }; })
        .filter(Boolean).sort((x, y) => (rank[x.kind] ?? 9) - (rank[y.kind] ?? 9) || x.distance - y.distance).slice(0, 40);
      return [200, { items, helplines: HELPLINES, source: "OpenStreetMap contributors (Overpass API)" }]; }
    catch (e) { return [200, { items: [], error: "Could not reach OpenStreetMap. Use the helplines.", helplines: HELPLINES }]; }
  }

  async function streets(p) {
    const lat = +p.get("lat"), lng = +p.get("lng"), r = Math.min(1500, Math.max(200, +(p.get("r") || 1000)));
    const dlat = r / 111000, dlng = r / (111000 * Math.max(0.2, Math.cos(rad(lat)))), jobs = [];
    for (let ty = Math.floor((lat - dlat) / TILE); ty <= Math.floor((lat + dlat) / TILE); ty++)
      for (let tx = Math.floor((lng - dlng) / TILE); tx <= Math.floor((lng + dlng) / TILE); tx++) jobs.push(tile(ty, tx));
    const bad = new Set(["motorway", "motorway_link", "trunk", "trunk_link", "construction", "proposed"]), seen = new Set(), pts = [];
    for (const res of await Promise.allSettled(jobs)) { if (res.status !== "fulfilled") continue;
      for (const e of res.value.elements || []) { const hw = (e.tags || {}).highway; if (e.type !== "way" || !hw || bad.has(hw)) continue;
        for (const q of e.geometry || []) { if (haversine([lat, lng], [q.lat, q.lon]) > r) continue; const k = q.lat.toFixed(4) + "," + q.lon.toFixed(4);
          if (!seen.has(k)) { seen.add(k); pts.push([+q.lat.toFixed(6), +q.lon.toFixed(6)]); } } } }
    return pts.length ? [200, { points: pts.slice(0, 3000) }] : [503, { detail: "Street data for this place is unavailable right now." }];
  }
  async function area(body) {
    const lat = +body.lat, lng = +body.lng, radius = Math.max(100, Math.min(600, +body.radius || 300)), d = radius / 111000, dl = d / Math.max(0.2, Math.cos(lat * Math.PI / 180));
    const s = lat - d, n = lat + d, w = lng - dl, e = lng + dl, when = istNow(body.when), jobs = [];
    for (let ty = Math.floor(s / TILE); ty <= Math.floor(n / TILE); ty++) for (let tx = Math.floor(w / TILE); tx <= Math.floor(e / TILE); tx++) jobs.push(tile(ty, tx));
    const res = await Promise.allSettled(jobs), ok = res.filter(r => r.status === "fulfilled");
    if (!ok.length) return [503, { detail: "OpenStreetMap feature service is unavailable right now." }];
    const F = Features({ elements: ok.flatMap(r => r.value.elements || []) }, Proj(lat, lng));
    const out = areaScore(F, [lat, lng], when, [], radius, 40, cleanSites(body.incidents), cleanAudits(body.audits), cleanObs(body.observations));
    return out ? [200, { ...out, incomplete: ok.length < res.length }] : [404, { detail: "No mapped streets near this place." }];
  }
  async function hot(p) {
    const s = +p.get("s"), w = +p.get("w"), n = +p.get("n"), e = +p.get("e");
    if (n - s > 0.035 || e - w > 0.035) return [200, { zoom_in: true, hotspots: [], points: [] }];
    const when = istNow(p.get("when")), jobs = [];
    for (let ty = Math.floor(s / TILE); ty <= Math.floor(n / TILE); ty++) for (let tx = Math.floor(w / TILE); tx <= Math.floor(e / TILE); tx++) jobs.push(tile(ty, tx));
    const res = await Promise.allSettled(jobs), ok = res.filter(r => r.status === "fulfilled");
    if (!ok.length) return [503, { detail: "OpenStreetMap feature service is unavailable right now." }];
    let reports = [];
    if (API) { try { reports = (await (await fetch0(`${API}/api/reports?s=${s}&w=${w}&n=${n}&e=${e}`)).json()).reports || []; } catch (x) {} }
    const F = Features({ elements: ok.flatMap(r => r.value.elements || []) }, Proj((s + n) / 2, (w + e) / 2));
    return [200, { hotspots: hotspots(F, [s, w, n, e], when, reports), points: F.points.filter(q => q.lat >= s && q.lat <= n && q.lng >= w && q.lng <= e).slice(0, 1500),
      night: isNight(when.hour), factors: FACTORS, incomplete: ok.length < res.length, source: "OpenStreetMap contributors (Overpass API). Environment evidence, not crime records." }];
  }

  // ------------------------------------------------------------------ fetch shim
  const fetch0 = window.fetch.bind(window);
  window.fetch = async (input, opts = {}) => {
    const url = typeof input === "string" ? input : input.url;
    const u = new URL(url, location.href);
    const path = u.pathname.replace(/^.*\/api\//, "/api/");
    if (!/\/api\//.test(u.pathname) || u.origin !== location.origin) return fetch0(input, opts);
    let res;
    try {
      if (path === "/api/config") res = [200, { center: CENTER, helplines: HELPLINES, static: true, api: API,
        report_categories: API ? { lighting: "Poor or no street lighting", harassment: "Harassment / eve-teasing", theft: "Chain or phone snatching / theft",
          isolated: "Deserted, isolated stretch", footpath: "Broken or no footpath", dogs: "Aggressive stray dogs", traffic: "Dangerous crossing / traffic", other: "Other safety concern" } : {} }];
      else if (path === "/api/search") res = await search(u.searchParams);
      else if (path === "/api/reverse") res = await reverse(u.searchParams);
      else if (path === "/api/route") res = await route(JSON.parse(opts.body), u.searchParams.get("phase"));
      else if (path === "/api/streets") res = await streets(u.searchParams);
      else if (path === "/api/help") res = await help(u.searchParams);
      else if (path === "/api/hotspots") res = await hot(u.searchParams);
      else if (path === "/api/area") res = await area(JSON.parse(opts.body));
      else if (path === "/api/demo-incidents") return fetch0(new URL("static/demo_incidents.json", location.href));
      else if (API && (path.startsWith("/api/reports") || path.startsWith("/api/share"))) return fetch0(API + path + u.search, opts);
      else if (path === "/api/reports") res = [200, { reports: [] }];
      else res = [404, { detail: "Not available in the GitHub Pages version. Use the server version for community reports and live sharing." }];
    } catch (e) { res = [500, { detail: String(e.message || e) }]; }
    return new Response(JSON.stringify(res[1]), { status: res[0], headers: { "Content-Type": "application/json" } });
  };
  window.PedSafeStatic = { scoreRoute, areaScore, Features, Proj, openAt, samplePath, explain, hotspots, incidentField, avoidPoints, route };   // used by the parity test
})();
