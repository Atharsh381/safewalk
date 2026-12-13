/* PedSafe service worker: lets the app install on phones and open instantly / offline.
   App files: cache-first. API calls: always network (safety data must be fresh), never cached here.
   SOS calls (tel:) and the helplines work without internet anyway. */
const CACHE = "pedsafe-v10";
const SHELL = ["./", "static/styles.css", "static/app.js", "static/assign.js", "static/map.js", "static/icon.svg",
  "static/icon-192.png", "static/vendor/maplibre/maplibre-gl.js", "static/vendor/maplibre/maplibre-gl.css", "static/vendor/leaflet/leaflet.js", "static/vendor/leaflet/leaflet.css"];

self.addEventListener("install", e => { e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())); });
self.addEventListener("activate", e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener("fetch", e => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.origin !== location.origin || u.pathname.includes("/api/") || u.pathname.includes("/s/")) return;
  // network first so updates arrive; fall back to cache when offline
  e.respondWith(fetch(e.request).then(r => { const copy = r.clone(); caches.open(CACHE).then(c => c.put(e.request, copy)); return r; })
    .catch(() => caches.match(e.request).then(r => r || caches.match(new URL("./", self.location).href))));
});
