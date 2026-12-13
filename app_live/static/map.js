/* One small map interface, two engines:
   - Google Maps JavaScript API when GOOGLE_MAPS_API_KEY is set on the server
   - Leaflet + OpenStreetMap (CARTO Voyager) tiles otherwise, no key needed
   app.js only talks to this interface. */
window.PMap = (function () {
  const ICONS = {
    start: '<svg width="22" height="22" viewBox="0 0 22 22"><circle cx="11" cy="11" r="8" fill="#fff" stroke="#111827" stroke-width="4"/></svg>',
    end: '<svg width="30" height="40" viewBox="0 0 30 40"><path d="M15 39C15 39 28 23 28 14A13 13 0 0 0 2 14c0 9 13 25 13 25z" fill="#111827"/><circle cx="15" cy="14" r="5" fill="#fff"/></svg>',
    me: '<svg width="26" height="26" viewBox="0 0 26 26"><circle cx="13" cy="13" r="12" fill="#2563eb" fill-opacity=".18"/><circle cx="13" cy="13" r="7" fill="#2563eb" stroke="#fff" stroke-width="3"/></svg>',
    report: '<svg width="26" height="26" viewBox="0 0 26 26"><path d="M13 2 25 23H1z" fill="#f59e0b" stroke="#fff" stroke-width="2" stroke-linejoin="round"/><rect x="12" y="9" width="2.4" height="7" rx="1" fill="#111827"/><circle cx="13.2" cy="19" r="1.4" fill="#111827"/></svg>',
    police: '<svg width="26" height="26" viewBox="0 0 26 26"><circle cx="13" cy="13" r="11" fill="#1d4ed8" stroke="#fff" stroke-width="2"/><path d="M13 6l6 2.5v4c0 3.6-2.6 6.4-6 7.5-3.4-1.1-6-3.9-6-7.5v-4z" fill="#fff"/></svg>',
    hospital: '<svg width="26" height="26" viewBox="0 0 26 26"><circle cx="13" cy="13" r="11" fill="#dc2626" stroke="#fff" stroke-width="2"/><path d="M11 7h4v4h4v4h-4v4h-4v-4H7v-4h4z" fill="#fff"/></svg>',
    help: '<svg width="22" height="22" viewBox="0 0 22 22"><circle cx="11" cy="11" r="9" fill="#0f766e" stroke="#fff" stroke-width="2"/><circle cx="11" cy="11" r="3" fill="#fff"/></svg>',
    alert: '<svg width="20" height="20" viewBox="0 0 20 20"><circle cx="10" cy="10" r="8" fill="#e11d48" stroke="#fff" stroke-width="2"/></svg>',
  };
  const SIZE = { start: [22, 22, 11, 11], end: [30, 40, 15, 39], me: [26, 26, 13, 13], report: [26, 26, 13, 13],
    police: [26, 26, 13, 13], hospital: [26, 26, 13, 13], help: [22, 22, 11, 11], alert: [20, 20, 10, 10] };

  // ------------------------------------------------------------------ Leaflet engine
  function leaflet(el, center) {
    const m = L.map(el, { zoomControl: false, attributionControl: true }).setView([center.lat, center.lng], 13);
    L.tileLayer("https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png", {
      maxZoom: 20, subdomains: "abcd",
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions">CARTO</a>'
    }).addTo(m);
    const objs = {};
    const put = (id, o) => { if (objs[id]) m.removeLayer(objs[id]); objs[id] = o.addTo(m); return o; };
    return {
      engine: "leaflet",
      onClick: fn => m.on("click", e => fn({ lat: e.latlng.lat, lng: e.latlng.lng })),
      onMoveEnd: fn => m.on("moveend", fn),
      line(id, coords, s) {
        const o = L.polyline(coords, { color: s.color, weight: s.weight || 6, opacity: s.opacity ?? 1,
          dashArray: s.dash || null, lineCap: "round", lineJoin: "round", interactive: !!s.onClick });
        if (s.onClick) o.on("click", s.onClick);
        put(id, o); if (s.back) o.bringToBack(); return o;
      },
      marker(id, ll, kind, opt = {}) {
        const [w, h, ax, ay] = SIZE[kind];
        const o = L.marker([ll.lat, ll.lng], { icon: L.divIcon({ html: ICONS[kind], className: "pm-ic", iconSize: [w, h], iconAnchor: [ax, ay] }),
          title: opt.title || "", zIndexOffset: kind === "me" ? 1000 : 0, keyboard: !!opt.popup });
        if (opt.popup) o.bindPopup(opt.popup, { maxWidth: 280 });
        if (opt.onClick) o.on("click", opt.onClick);
        put(id, o); return o;
      },
      move(id, ll) { if (objs[id]) objs[id].setLatLng([ll.lat, ll.lng]); },
      remove(id) { if (objs[id]) { m.removeLayer(objs[id]); delete objs[id]; } },
      removePrefix(p) { Object.keys(objs).filter(k => k.startsWith(p)).forEach(k => this.remove(k)); },
      has: id => !!objs[id],
      fit(coords, pad) { if (coords.length) m.fitBounds(L.latLngBounds(coords), { paddingTopLeft: [pad.l, pad.t], paddingBottomRight: [pad.r, pad.b], maxZoom: 17 }); },
      center(ll, z) { m.setView([ll.lat, ll.lng], z || m.getZoom(), { animate: true }); },
      getCenter() { const c = m.getCenter(); return { lat: c.lat, lng: c.lng }; },
      zoom: () => m.getZoom(),
      bounds() { const b = m.getBounds(); return { s: b.getSouth(), w: b.getWest(), n: b.getNorth(), e: b.getEast() }; },
      openPopup(id) { if (objs[id] && objs[id].openPopup) objs[id].openPopup(); },
      invalidate() { m.invalidateSize(); },
    };
  }

  // ------------------------------------------------------------------ Google engine
  function google_(el, center) {
    const g = window.google.maps;
    const m = new g.Map(el, { center, zoom: 13, disableDefaultUI: true, zoomControl: false, clickableIcons: false,
      gestureHandling: "greedy", fullscreenControl: false, mapTypeControl: false, streetViewControl: false });
    const objs = {}; const info = new g.InfoWindow();
    const put = (id, o) => { if (objs[id]) objs[id].setMap(null); objs[id] = o; return o; };
    const icon = kind => { const [w, h, ax, ay] = SIZE[kind]; return { url: "data:image/svg+xml;charset=UTF-8," + encodeURIComponent(ICONS[kind]), scaledSize: new g.Size(w, h), anchor: new g.Point(ax, ay) }; };
    return {
      engine: "google",
      onClick: fn => m.addListener("click", e => fn({ lat: e.latLng.lat(), lng: e.latLng.lng() })),
      onMoveEnd: fn => m.addListener("idle", fn),
      line(id, coords, s) {
        const icons = s.dash ? [{ icon: { path: "M 0,-1 0,1", strokeOpacity: 1, strokeWeight: s.weight || 4, strokeColor: s.color }, offset: "0", repeat: "12px" }] : null;
        const o = new g.Polyline({ map: m, path: coords.map(c => ({ lat: c[0], lng: c[1] })), strokeColor: s.color,
          strokeOpacity: s.dash ? 0 : (s.opacity ?? 1), strokeWeight: s.weight || 6, icons, zIndex: s.back ? 1 : (s.z || 5), clickable: !!s.onClick });
        if (s.onClick) o.addListener("click", s.onClick);
        return put(id, o);
      },
      marker(id, ll, kind, opt = {}) {
        const o = new g.Marker({ map: m, position: ll, icon: icon(kind), title: opt.title || "", zIndex: kind === "me" ? 1000 : 10 });
        if (opt.popup) o.addListener("click", () => { info.setContent(opt.popup); info.open({ map: m, anchor: o }); });
        if (opt.onClick) o.addListener("click", opt.onClick);
        return put(id, o);
      },
      move(id, ll) { if (objs[id]) objs[id].setPosition(ll); },
      remove(id) { if (objs[id]) { objs[id].setMap(null); delete objs[id]; } },
      removePrefix(p) { Object.keys(objs).filter(k => k.startsWith(p)).forEach(k => this.remove(k)); },
      has: id => !!objs[id],
      fit(coords, pad) { if (!coords.length) return; const b = new g.LatLngBounds(); coords.forEach(c => b.extend({ lat: c[0], lng: c[1] })); m.fitBounds(b, { top: pad.t, bottom: pad.b, left: pad.l, right: pad.r }); },
      center(ll, z) { m.panTo(ll); if (z) m.setZoom(z); },
      getCenter() { const c = m.getCenter(); return { lat: c.lat(), lng: c.lng() }; },
      zoom: () => m.getZoom(),
      bounds() { const b = m.getBounds(); if (!b) return null; const ne = b.getNorthEast(), sw = b.getSouthWest(); return { s: sw.lat(), w: sw.lng(), n: ne.lat(), e: ne.lng() }; },
      openPopup(id) { if (objs[id]) g.event.trigger(objs[id], "click"); },
      invalidate() {},
    };
  }

  function loadGoogle(key) {
    return new Promise((ok, fail) => {
      const t = setTimeout(() => fail(new Error("timeout")), 9000);
      let ready = false;
      window.__gmReady = () => { ready = true; clearTimeout(t); ok(); };
      // a rejected key is reported after loading: reload on the OpenStreetMap engine instead
      window.gm_authFailure = () => { clearTimeout(t); if (ready) location.replace(location.pathname + "?map=osm"); else fail(new Error("Google Maps key rejected")); };
      const s = document.createElement("script");
      s.src = `https://maps.googleapis.com/maps/api/js?key=${encodeURIComponent(key)}&v=weekly&loading=async&callback=__gmReady`;
      s.async = true; s.onerror = () => { clearTimeout(t); fail(new Error("Google Maps failed to load")); };
      document.head.appendChild(s);
    });
  }

  async function create(el, center, key) {
    if (key && new URLSearchParams(location.search).get("map") !== "osm") {
      try { await loadGoogle(key); return google_(el, center); }
      catch (e) { console.warn("Falling back to OpenStreetMap:", e.message); el.innerHTML = ""; }
    }
    return leaflet(el, center);
  }
  return { create };
})();
