/* The map, with no API key:
   - MapLibre GL JS (open source, bundled in static/vendor) drawing OpenFreeMap vector tiles
     (free OpenStreetMap maps: no key, no request limits, no cookies), style "liberty".
   - Fallback when WebGL is unavailable or the vector style cannot load: Leaflet + OpenStreetMap raster tiles.
   app.js only talks to the small interface returned by PMap.create(). */
window.PMap = (function () {
  const STYLE = new URLSearchParams(location.search).get("mapstyle") || "https://tiles.openfreemap.org/styles/liberty";   // ?mapstyle= only for testing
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

  // ------------------------------------------------------------------ MapLibre + OpenFreeMap (default)
  function vector(el, center) {
    return new Promise((ok, fail) => {
      let m;
      try {
        m = new maplibregl.Map({ container: el, style: STYLE, center: [center.lng, center.lat], zoom: 13,
          attributionControl: { compact: true }, dragRotate: false, pitchWithRotate: false, maxPitch: 0 });
      } catch (e) { return fail(e); }                               // no WebGL
      m.touchZoomRotate.disableRotation();
      const t = setTimeout(() => { try { m.remove(); } catch (x) {} fail(new Error("vector map timed out")); }, 12000);
      let loaded = false;
      m.on("error", e => { if (!loaded) { clearTimeout(t); try { m.remove(); } catch (x) {} fail(e.error || new Error("style failed")); } });
      m.on("load", () => { loaded = true; clearTimeout(t); ok(vectorApi(m)); });
    });
  }
  function vectorApi(m) {
    const lines = {}, markers = {}, order = [];               // order: our line layers, bottom -> top
    const firstLabel = () => (m.getStyle().layers.find(l => l.type === "symbol") || {}).id;
    let clickFn = null; const dots = {};
    m.on("click", e => {
      const box = [[e.point.x - 8, e.point.y - 8], [e.point.x + 8, e.point.y + 8]];
      const dl = Object.keys(dots).map(k => "pm-" + k).filter(l => m.getLayer(l));
      if (dl.length) {
        const hit = m.queryRenderedFeatures(box, { layers: dl });
        if (hit.length) { const d = dots[hit[0].layer.id.slice(3)], it = d.items[hit[0].properties.i];
          if (d.popup) new maplibregl.Popup({ maxWidth: "290px", offset: 10, anchor: e.point.y < m.getContainer().clientHeight * 0.5 ? "top" : "bottom" })
            .setLngLat([it.lng, it.lat]).setHTML(d.popup(it)).addTo(m); return; }
      }
      const ids = Object.keys(lines).filter(k => lines[k].onClick);
      if (ids.length) {
        const hit = m.queryRenderedFeatures([[e.point.x - 6, e.point.y - 6], [e.point.x + 6, e.point.y + 6]], { layers: ids.map(k => "pm-" + k) });
        if (hit.length) { lines[hit[0].layer.id.slice(3)].onClick(); return; }
      }
      if (clickFn) clickFn({ lat: e.lngLat.lat, lng: e.lngLat.lng });
    });
    return {
      engine: "maplibre",
      onClick: fn => { clickFn = fn; },
      onMoveEnd: fn => m.on("moveend", fn),
      line(id, coords, s) {
        this.remove(id);
        const z = s.back ? 1 : (s.z || 5), lid = "pm-" + id;
        m.addSource(lid, { type: "geojson", data: { type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: coords.map(c => [c[1], c[0]]) } } });
        const above = order.find(o => o.z > z);
        const paint = { "line-color": s.color, "line-width": s.weight || 6, "line-opacity": s.opacity ?? 1 };
        if (s.dash) paint["line-dasharray"] = [1.5, 1.5];
        m.addLayer({ id: lid, type: "line", source: lid, layout: { "line-cap": "round", "line-join": "round" }, paint },
          above ? "pm-" + above.id : firstLabel());
        order.splice(above ? order.indexOf(above) : order.length, 0, { id, z });
        lines[id] = { onClick: s.onClick || null };
      },
      marker(id, ll, kind, opt = {}) {
        this.remove(id);
        const [w, h, ax, ay] = SIZE[kind], el = document.createElement("div");
        el.className = "pm-ic"; el.innerHTML = ICONS[kind]; el.style.width = w + "px"; el.style.height = h + "px";
        if (opt.title) el.title = opt.title;
        if (opt.popup || opt.onClick) el.style.cursor = "pointer";
        const mk = new maplibregl.Marker({ element: el, offset: [w / 2 - ax, h / 2 - ay] }).setLngLat([ll.lng, ll.lat]);
        if (opt.popup) mk.setPopup(new maplibregl.Popup({ offset: 14, maxWidth: "280px" }).setHTML(opt.popup));
        if (opt.onClick) el.addEventListener("click", ev => { ev.stopPropagation(); opt.onClick(); });
        if (kind === "me") el.style.zIndex = 5;
        markers[id] = mk.addTo(m);
      },
      dots(id, items, st) {
        this.remove(id); const lid = "pm-" + id;
        m.addSource(lid, { type: "geojson", data: { type: "FeatureCollection", features: items.map((it, i) => ({ type: "Feature",
          properties: { i, c: st.color(it), r: st.radius(it) }, geometry: { type: "Point", coordinates: [it.lng, it.lat] } })) } });
        m.addLayer({ id: lid, type: "circle", source: lid, paint: { "circle-color": ["get", "c"], "circle-radius": ["get", "r"],
          "circle-opacity": st.opacity ?? 0.85, "circle-stroke-color": "#ffffff", "circle-stroke-width": st.stroke ?? 1.2 } },
          st.above || !order.length ? firstLabel() : "pm-" + order[0].id);   // dots sit under the route lines unless `above`
        dots[id] = { items, popup: st.popup };
      },
      move(id, ll) { if (markers[id]) markers[id].setLngLat([ll.lng, ll.lat]); },
      remove(id) {
        if (markers[id]) { markers[id].remove(); delete markers[id]; }
        if (dots[id]) { const lid = "pm-" + id; if (m.getLayer(lid)) m.removeLayer(lid); if (m.getSource(lid)) m.removeSource(lid); delete dots[id]; }
        if (lines[id]) { const lid = "pm-" + id; if (m.getLayer(lid)) m.removeLayer(lid); if (m.getSource(lid)) m.removeSource(lid);
          delete lines[id]; const i = order.findIndex(o => o.id === id); if (i >= 0) order.splice(i, 1); }
      },
      removePrefix(p) { Object.keys(markers).concat(Object.keys(lines), Object.keys(dots)).filter(k => k.startsWith(p)).forEach(k => this.remove(k)); },
      has: id => !!(markers[id] || lines[id] || dots[id]),
      fit(coords, pad) {
        if (!coords.length) return; const b = new maplibregl.LngLatBounds();
        coords.forEach(c => b.extend([c[1], c[0]]));
        const W = m.getContainer().clientWidth, H = m.getContainer().clientHeight;
        const p = { top: pad.t, bottom: pad.b, left: pad.l, right: pad.r };
        if (p.top + p.bottom > H - 40) { const f = (H - 40) / (p.top + p.bottom); p.top *= f; p.bottom *= f; }
        if (p.left + p.right > W - 40) { const f = (W - 40) / (p.left + p.right); p.left *= f; p.right *= f; }
        m.fitBounds(b, { padding: p, maxZoom: 17, duration: 600 });
      },
      center(ll, z) { m.easeTo({ center: [ll.lng, ll.lat], zoom: z || m.getZoom(), duration: 500 }); },
      getCenter() { const c = m.getCenter(); return { lat: c.lat, lng: c.lng }; },
      zoom: () => m.getZoom(),
      bounds() { const b = m.getBounds(); return { s: b.getSouth(), w: b.getWest(), n: b.getNorth(), e: b.getEast() }; },
      openPopup(id) { if (markers[id] && markers[id].getPopup() && !markers[id].getPopup().isOpen()) markers[id].togglePopup(); },
      invalidate() { m.resize(); },
    };
  }

  // ------------------------------------------------------------------ Leaflet + OSM raster (fallback)
  function raster(el, center) {
    el.innerHTML = "";
    const m = L.map(el, { zoomControl: false }).setView([center.lat, center.lng], 13);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' }).addTo(m);
    const objs = {};
    const put = (id, o) => { if (objs[id]) m.removeLayer(objs[id]); objs[id] = o.addTo(m); return o; };
    return {
      engine: "leaflet",
      onClick: fn => m.on("click", e => fn({ lat: e.latlng.lat, lng: e.latlng.lng })),
      onMoveEnd: fn => m.on("moveend", fn),
      line(id, coords, s) {
        const o = L.polyline(coords, { color: s.color, weight: s.weight || 6, opacity: s.opacity ?? 1, dashArray: s.dash ? "6 8" : null,
          lineCap: "round", lineJoin: "round", interactive: !!s.onClick });
        if (s.onClick) o.on("click", ev => { L.DomEvent.stopPropagation(ev); s.onClick(); });
        put(id, o); if (s.back) o.bringToBack();
      },
      marker(id, ll, kind, opt = {}) {
        const [w, h, ax, ay] = SIZE[kind];
        const o = L.marker([ll.lat, ll.lng], { icon: L.divIcon({ html: ICONS[kind], className: "pm-ic", iconSize: [w, h], iconAnchor: [ax, ay] }),
          title: opt.title || "", zIndexOffset: kind === "me" ? 1000 : 0 });
        if (opt.popup) o.bindPopup(opt.popup, { maxWidth: 280 });
        if (opt.onClick) o.on("click", opt.onClick);
        put(id, o);
      },
      dots(id, items, st) {
        const g = L.layerGroup(items.map(it => { const c = L.circleMarker([it.lat, it.lng], { radius: st.radius(it), color: "#fff", weight: st.stroke ?? 1.2,
          fillColor: st.color(it), fillOpacity: st.opacity ?? 0.85 }); if (st.popup) c.bindPopup(() => st.popup(it), { maxWidth: 290 }); return c; }));
        put(id, g);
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

  async function create(el, center) {
    const force = new URLSearchParams(location.search).get("map");
    if (force !== "raster" && window.maplibregl) {
      try { return await vector(el, center); } catch (e) { console.warn("Vector map unavailable, using raster tiles:", e && e.message); }
    }
    return raster(el, center);
  }
  return { create };
})();
