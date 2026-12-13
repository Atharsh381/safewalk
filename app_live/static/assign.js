/* Demo incident assignment (simulated data, always labelled as such in the app).

   The research dataset has 98 incident sites (505 incidents: crime type, count, severity x confidence),
   originally ASSIGNED to Bengaluru camera positions. For a demonstration anywhere, the same records are
   assigned to real street points near the place the user selects:

     - around(dataset, center, streetPoints): sites spread over streets within ~1 km of the selected point,
       denser close to it.
     - alongRoutes(dataset, routes, a, b): sites placed on street points of the candidate walking routes,
       denser along the direct start->destination corridor (where incidents on busy through-streets cluster),
       weighted toward the fastest (busiest) route and never within 200 m of the start or destination.

   Placement is deterministic (seeded by the rounded coordinates), keeps sites >= 120 m apart, and gives the
   highest-risk records to the highest-weight positions. Coordinates are [lat, lng]. */
window.PedSafeAssign = (function () {
  "use strict";
  const R = 6371000, rad = d => d * Math.PI / 180;
  function rng(seed) {                                   // cyrb-style hash -> mulberry32
    let h = 1779033703 ^ seed.length;
    for (let i = 0; i < seed.length; i++) { h = Math.imul(h ^ seed.charCodeAt(i), 3432918353); h = (h << 13) | (h >>> 19); }
    let a = h >>> 0;
    return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function proj(lat0, lng0) { const kx = Math.cos(rad(lat0)) * Math.PI * R / 180, ky = Math.PI * R / 180; return p => [(p[1] - lng0) * kx, (p[0] - lat0) * ky]; }
  function thin(points, xy, cell = 40) {                  // one candidate per 40 m cell
    const seen = new Set(), out = [];
    for (const p of points) { const [x, y] = xy(p), k = Math.round(x / cell) + "," + Math.round(y / cell); if (!seen.has(k)) { seen.add(k); out.push(p); } }
    return out;
  }
  function choose(cands, weights, k, minSep, rand, xy) {  // weighted sampling without replacement, min spacing
    const idx = cands.map((_, i) => i), w = weights.slice(), chosen = [];
    let total = w.reduce((a, b) => a + b, 0);
    while (chosen.length < k && total > 1e-9) {
      let r = rand() * total, i = 0;
      for (; i < idx.length; i++) { r -= w[i]; if (r <= 0) break; }
      i = Math.min(i, idx.length - 1);
      const p = cands[idx[i]], [x, y] = xy(p);
      if (chosen.every(c => Math.hypot(c.x - x, c.y - y) >= minSep)) chosen.push({ p, x, y, w: weights[idx[i]] });
      total -= w[i]; w.splice(i, 1); idx.splice(i, 1);
    }
    return chosen;
  }
  function records(dataset, k) {                           // keep the dataset's heavy tail: top risks + a spread of the rest
    const s = dataset.slice().sort((a, b) => b.risk - a.risk), top = Math.ceil(k * 0.4), out = s.slice(0, top), rest = s.slice(top);
    const step = Math.max(1, rest.length / Math.max(1, k - top));
    for (let i = 0; out.length < k && i < rest.length; i += step) out.push(rest[Math.floor(i)]);
    return out;
  }
  function build(dataset, cands, weights, k, seed, xy, where) {
    const pos = choose(cands, weights, k, 120, rng(seed), xy).sort((a, b) => b.w - a.w);
    return records(dataset, pos.length).map((rec, i) => ({
      id: "D" + (i + 1), lat: +pos[i].p[0].toFixed(6), lng: +pos[i].p[1].toFixed(6), n: rec.n, risk: rec.risk, level: rec.level,
      types: rec.types, incidents: rec.incidents, source_id: rec.id, name: `Demo site assigned ${where} (record ${rec.id})`, assigned: true }));
  }
  function around(dataset, center, points, k = 18, radius = 1000) {
    const xy = proj(center.lat, center.lng), cands = thin(points, xy).filter(p => Math.hypot(...xy(p)) <= radius);
    const weights = cands.map(p => Math.exp(-((Math.hypot(...xy(p)) / 550) ** 2)) + 0.05);
    return build(dataset, cands, weights, Math.min(k, cands.length), `pt:${center.lat.toFixed(3)},${center.lng.toFixed(3)}`, xy, "near the selected place");
  }
  function alongRoutes(dataset, routes, a, b) {
    const xy = proj(a.lat, a.lng), B = xy([b.lat, b.lng]), L2 = B[0] ** 2 + B[1] ** 2 || 1, L = Math.sqrt(L2);
    const cands = thin(routes.flatMap(r => r.coords), xy);
    const main = new Set(thin(routes[0] ? routes[0].coords : [], xy).map(p => xy(p).map(v => Math.round(v / 40)).join(",")));
    const weights = cands.map(p => { const [x, y] = xy(p), t = (x * B[0] + y * B[1]) / L2, d = Math.abs(x * B[1] - y * B[0]) / L,
      fromEnds = Math.min(Math.hypot(x, y), Math.hypot(x - B[0], y - B[1]));
      if (fromEnds < 200) return 0;                                   // nobody can avoid an incident at their own doorstep
      const onMain = main.has([x, y].map(v => Math.round(v / 40)).join(",")) ? 1 : 0.35;   // busiest (fastest) route carries most
      return (Math.exp(-((d / 180) ** 2)) * (t > 0.08 && t < 0.92 ? 1 : 0.15) + 0.02) * onMain; });
    const k = Math.max(6, Math.min(30, Math.round(L / 1000 * 5)));
    return build(dataset, cands, weights, Math.min(k, cands.length),
      `rt:${a.lat.toFixed(3)},${a.lng.toFixed(3)}>${b.lat.toFixed(3)},${b.lng.toFixed(3)}`, xy, "along the route corridor");
  }
  return { around, alongRoutes, rng };
})();
if (typeof module !== "undefined") module.exports = window.PedSafeAssign;
