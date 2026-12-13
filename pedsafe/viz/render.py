"""
Render the risk map and the recommended route as a self-contained HTML page.

Design decisions worth stating, because they are the difference between a
picture and an explanation:

  * The risk field is drawn on the STREETS, not as a blurry heat blob. Risk is
    only ever experienced while walking a street, so painting the streets is
    both truer to the model and directly readable: the thing you can see is
    the thing you would walk.

  * Both routes are always shown. A recommendation with nothing to compare it
    against is an assertion. Showing the shortest path beside it lets the user
    judge the trade for themselves, which is the entire point of objective 4.

  * Colour is never the only channel. Risky streets are brighter AND thicker;
    both routes carry a direct label on the map as well as a legend entry; and
    a full data table sits underneath the map. The page is readable in
    greyscale, in print, and with any colour-vision deficiency.

  * The alpha slider re-draws PRE-COMPUTED routes. No routing happens in the
    browser -- every path shown was produced by the real Dijkstra in Python.
    The slider explores results; it does not approximate them.

Output is one HTML file with no external requests: no CDN, no fonts, no
tiles, no API key. It opens from disk, offline, forever.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..config import VizConfig
from ..network.graph import RoadNetwork
from ..risk.scoring import RiskField
from ..routing.dijkstra import Route
from ..routing.explain import RISK_BANDS, risk_band
from ..routing.recommender import Recommendation
from .palette import (
    BORDER,
    COLOR_CAMERA,
    COLOR_RECOMMENDED,
    COLOR_SHORTEST,
    HAIRLINE,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    PAGE,
    RISK_RAMP,
    SURFACE,
    risk_color,
    risk_width,
)


class _Projector:
    """Map local metres onto SVG pixels, preserving aspect ratio.

    Preserving aspect ratio matters: a stretched map would make some detours
    look longer than others purely as an artefact of the drawing, which would
    undermine the one judgement the reader is being asked to make.
    """

    def __init__(self, network: RoadNetwork, width: int, height: int, margin: int):
        min_x, min_y, max_x, max_y = network.bounds()
        span_x = max(max_x - min_x, 1e-6)
        span_y = max(max_y - min_y, 1e-6)
        self.scale = min(
            (width - 2 * margin) / span_x, (height - 2 * margin) / span_y
        )
        # Centre the drawing in the viewport.
        self.off_x = margin + ((width - 2 * margin) - span_x * self.scale) / 2
        self.off_y = margin + ((height - 2 * margin) - span_y * self.scale) / 2
        self.min_x, self.min_y = min_x, min_y
        self.height = height
        self.margin = margin
        self.span_y = span_y

    def __call__(self, x: float, y: float) -> tuple:
        px = self.off_x + (x - self.min_x) * self.scale
        # Flip y: SVG grows downward, north should be up.
        py = self.off_y + (self.span_y - (y - self.min_y)) * self.scale
        return round(px, 1), round(py, 1)


def render_html(
    network: RoadNetwork,
    risk_field: RiskField,
    recommendation: Recommendation,
    cfg: Optional[VizConfig] = None,
    title: str = "Pedestrian safety routing",
    subtitle: Optional[str] = None,
    simulated: bool = False,
    now: Optional[float] = None,
) -> str:
    """Build the complete HTML document as a string.

    `now` is the reference time the risk field was evaluated at. It is stamped
    into the footer instead of the file's creation time, for two reasons: it is
    the more useful fact (time decay is measured from it, so it determines every
    risk value on the page), and it makes the output byte-for-byte reproducible
    when pinned. Falls back to the current time when not supplied.
    """
    cfg = cfg or VizConfig()
    proj = _Projector(network, cfg.width, cfg.height, cfg.margin)

    rec_route = recommendation.route
    short_route = recommendation.shortest
    cmp_ = recommendation.comparison

    # ---- geometry -------------------------------------------------------
    edge_svg: List[str] = []
    for i, edge in enumerate(network.edges):
        r = risk_field.edge_risk(i)
        a = proj(network.nodes[edge.u].x, network.nodes[edge.u].y)
        b = proj(network.nodes[edge.v].x, network.nodes[edge.v].y)
        edge_svg.append(
            f'<line class="street" x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" '
            f'stroke="{risk_color(r)}" stroke-width="{risk_width(r):.2f}" '
            f'data-risk="{r:.3f}" data-band="{risk_band(r)}" '
            f'data-len="{edge.length_m:.0f}" data-uv="{edge.u}&ndash;{edge.v}"/>'
        )

    def route_points(route: Route) -> str:
        pts = [proj(network.nodes[n].x, network.nodes[n].y) for n in route.nodes]
        return " ".join(f"{x},{y}" for x, y in pts)

    def label_anchor(route: Route, frac: float) -> tuple:
        """A point along the route to hang a direct label on.

        Direct labels are not decoration: with them the map still says which
        line is which in greyscale, in print, and to a colourblind reader, so
        identity never rests on hue alone.
        """
        pts = [proj(network.nodes[n].x, network.nodes[n].y) for n in route.nodes]
        if not pts:
            return (0.0, 0.0)
        i = min(len(pts) - 1, max(0, int(round(frac * (len(pts) - 1)))))
        return pts[i]

    # ---- cameras --------------------------------------------------------
    cam_svg: List[str] = []
    for cam_id, cam in sorted(network.cameras.items()):
        cr = risk_field.camera_risks.get(cam_id)
        r = cr.risk if cr else 0.0
        cx, cy = proj(cam.x, cam.y)
        radius = 4.5 + 4.5 * r
        dom = (cr.dominant_crime() if cr else None) or "no incidents"
        cam_svg.append(
            f'<circle class="camera" cx="{cx}" cy="{cy}" r="{radius:.1f}" '
            f'fill="{risk_color(r)}" stroke="{SURFACE}" stroke-width="2" '
            f'data-cam="{html.escape(cam_id)}" '
            f'data-name="{html.escape(cam.name)}" '
            f'data-risk="{r:.3f}" data-band="{risk_band(r)}" '
            f'data-n="{cr.n_detections if cr else 0}" '
            f'data-dom="{html.escape(dom)}"/>'
        )

    # ---- alternatives payload for the slider ----------------------------
    alt_payload = []
    for r in recommendation.frontier:
        alt_payload.append(
            {
                "alpha": round(r.alpha, 3),
                "points": route_points(r),
                "length": round(r.length_m),
                "mean": round(r.mean_risk, 3),
                "peak": round(r.max_edge_risk, 3),
                "exposure": round(r.exposure),
                "segments": r.n_segments,
                "eta": round(r.eta_seconds() / 60),
                "isRecommended": r.signature == rec_route.signature,
                "isShortest": r.signature == short_route.signature,
                "overhead": round(
                    (r.length_m - short_route.length_m)
                    / max(short_route.length_m, 1e-9) * 100, 1
                ),
                "reduction": round(
                    (short_route.exposure - r.exposure)
                    / max(short_route.exposure, 1e-9) * 100, 1
                ),
            }
        )

    src_pt = proj(
        network.nodes[rec_route.source].x, network.nodes[rec_route.source].y
    )
    dst_pt = proj(
        network.nodes[rec_route.target].x, network.nodes[rec_route.target].y
    )

    stats = risk_field.stats()
    reference = datetime.fromtimestamp(
        now if now is not None else datetime.now(timezone.utc).timestamp(),
        tz=timezone.utc,
    ).strftime("%Y-%m-%d %H:%M UTC")
    subtitle = subtitle or (
        f"{rec_route.source} to {rec_route.target} · "
        f"{len(network.nodes)} intersections · {len(network.cameras)} cameras"
    )

    banner = ""
    if simulated:
        banner = (
            '<div class="banner">Detections are <strong>simulated</strong> — '
            "this page demonstrates the pipeline, not model performance. "
            "Numbers here must not be reported as results.</div>"
        )

    # ---- stat tiles -----------------------------------------------------
    tiles = [
        ("Recommended distance", f"{rec_route.length_m / 1000:.2f}", "km",
         f"{rec_route.eta_seconds() / 60:.0f} min walk"),
        ("Extra distance", f"{cmp_.distance_overhead_pct:+.0f}", "%",
         f"{cmp_.extra_metres:+.0f} m vs shortest"),
        ("Risk exposure removed", f"{cmp_.exposure_reduction_pct:.0f}", "%",
         f"mean risk {short_route.mean_risk:.2f} → {rec_route.mean_risk:.2f}"),
        ("Worst stretch", f"{rec_route.max_edge_risk:.2f}", "",
         f"was {short_route.max_edge_risk:.2f} ({risk_band(short_route.max_edge_risk)})"),
    ]
    tiles_html = "".join(
        f'<div class="tile"><div class="tile-label">{html.escape(lbl)}</div>'
        f'<div class="tile-value">{val}<span class="tile-unit">{unit}</span></div>'
        f'<div class="tile-note">{html.escape(note)}</div></div>'
        for lbl, val, unit, note in tiles
    )

    # ---- legend ---------------------------------------------------------
    # Derived from RISK_BANDS rather than restated, so the legend can never
    # disagree with the thresholds the prose uses. Each chip is coloured at
    # the midpoint of its band.
    band_swatches = ""
    lower = 0.0
    for upper, name in RISK_BANDS:
        top = min(upper, 1.0)
        mid = (lower + top) / 2.0
        band_swatches += (
            f'<div class="band"><span class="band-chip" '
            f'style="background:{risk_color(mid)}"></span>'
            f'<span class="band-text">{name}</span></div>'
        )
        lower = top

    # ---- frontier table (the accessible view of the same data) ----------
    rows = []
    for a in alt_payload:
        tag = "recommended" if a["isRecommended"] else (
            "shortest" if a["isShortest"] else "alternative"
        )
        rows.append(
            f"<tr class=\"{tag}\"><td>{a['alpha']:.2f}</td>"
            f"<td>{a['length']:,} m</td><td>{a['eta']} min</td>"
            f"<td>{a['mean']:.3f}</td><td>{a['peak']:.3f}</td>"
            f"<td>{a['exposure']:,}</td>"
            f"<td>{a['overhead']:+.1f}%</td><td>{a['reduction']:+.1f}%</td>"
            f"<td>{tag}</td></tr>"
        )
    table_html = "\n".join(rows)

    narrative_html = _narrative_to_html(recommendation.narrative)

    return _TEMPLATE.format(
        title=html.escape(title),
        subtitle=html.escape(subtitle),
        banner=banner,
        generated=reference,
        width=cfg.width,
        height=cfg.height,
        surface=SURFACE,
        page=PAGE,
        ink=INK_PRIMARY,
        ink2=INK_SECONDARY,
        muted=INK_MUTED,
        hairline=HAIRLINE,
        border=BORDER,
        c_short=COLOR_SHORTEST,
        c_rec=COLOR_RECOMMENDED,
        c_cam=COLOR_CAMERA,
        ramp_css=", ".join(RISK_RAMP),
        edges="\n".join(edge_svg),
        cameras="\n".join(cam_svg),
        shortest_points=route_points(short_route),
        recommended_points=route_points(rec_route),
        src_x=src_pt[0], src_y=src_pt[1],
        dst_x=dst_pt[0], dst_y=dst_pt[1],
        rec_lx=label_anchor(rec_route, 0.42)[0],
        rec_ly=label_anchor(rec_route, 0.42)[1],
        short_lx=label_anchor(short_route, 0.58)[0],
        short_ly=label_anchor(short_route, 0.58)[1],
        tiles=tiles_html,
        bands=band_swatches,
        narrative=narrative_html,
        table_rows=table_html,
        alts=json.dumps(alt_payload),
        n_alts=len(alt_payload),
        mean_risk=f"{stats.get('length_weighted_mean_risk', 0):.3f}",
        max_risk=f"{stats.get('max_edge_risk', 0):.3f}",
        n_edges=int(stats.get("n_edges", 0)),
        verdict=html.escape(recommendation.explanation.verdict.replace("_", " ")),
        strategy=html.escape(recommendation.strategy),
    )


def _narrative_to_html(text: str) -> str:
    """Turn the plain-text explanation into simple semantic HTML."""
    out: List[str] = []
    in_list = False
    for raw in text.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            if in_list:
                out.append("</ul>")
                in_list = False
            continue
        stripped = line.strip()
        if stripped.startswith("•"):
            if not in_list:
                out.append('<ul class="reasons">')
                in_list = True
            out.append(f"<li>{html.escape(stripped[1:].strip())}</li>")
        elif line.startswith("    ") and in_list:
            out.append(
                f'<div class="sub">{html.escape(stripped)}</div>'
            )
        elif stripped.endswith(":") and len(stripped) < 40:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{html.escape(stripped[:-1])}</h3>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p>{html.escape(stripped)}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def save_html(
    path: str | Path,
    network: RoadNetwork,
    risk_field: RiskField,
    recommendation: Recommendation,
    **kwargs,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        render_html(network, risk_field, recommendation, **kwargs), encoding="utf-8"
    )
    return p


_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{
    --surface: {surface}; --page: {page};
    --ink: {ink}; --ink2: {ink2}; --muted: {muted};
    --hairline: {hairline}; --border: {border};
    --c-short: {c_short}; --c-rec: {c_rec}; --c-cam: {c_cam};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--page); color: var(--ink);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    font-size: 14px; line-height: 1.55;
  }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 32px 20px 64px; }}
  header {{ margin-bottom: 22px; }}
  h1 {{ font-size: 25px; margin: 0 0 6px; letter-spacing: -0.01em; font-weight: 600; }}
  .sub-title {{ color: var(--ink2); font-size: 14px; }}
  .banner {{
    background: rgba(250,178,25,0.12); border: 1px solid rgba(250,178,25,0.4);
    color: #fab219; padding: 10px 14px; border-radius: 8px;
    margin: 16px 0; font-size: 13px;
  }}
  .banner strong {{ color: #fab219; }}

  .tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px,1fr));
            gap: 12px; margin: 22px 0; }}
  .tile {{ background: var(--surface); border: 1px solid var(--border);
           border-radius: 10px; padding: 14px 16px; }}
  .tile-label {{ font-size: 11.5px; color: var(--muted); text-transform: uppercase;
                 letter-spacing: 0.06em; }}
  .tile-value {{ font-size: 30px; font-weight: 600; margin-top: 4px; letter-spacing: -0.02em; }}
  .tile-unit {{ font-size: 15px; color: var(--ink2); margin-left: 3px; font-weight: 400; }}
  .tile-note {{ font-size: 12px; color: var(--ink2); margin-top: 3px; }}

  .panel {{ background: var(--surface); border: 1px solid var(--border);
            border-radius: 12px; padding: 18px 20px; margin-bottom: 18px; }}
  .map-panel {{ padding: 12px; position: relative; }}
  svg {{ display: block; width: 100%; height: auto; }}

  .street {{ stroke-linecap: round; }}
  .street:hover {{ stroke-width: 6 !important; }}
  .route-ring {{ fill: none; stroke: var(--surface); stroke-width: 8.5;
                 stroke-linejoin: round; stroke-linecap: round; }}
  .route {{ fill: none; stroke-width: 4; stroke-linejoin: round; stroke-linecap: round; }}
  .route-short {{ stroke: var(--c-short); stroke-dasharray: 9 6; }}
  .route-rec {{ stroke: var(--c-rec); }}
  .endpoint {{ stroke: var(--surface); stroke-width: 2.5; }}
  /* Labels and route lines sit on top of the streets, so without this they
     swallow the pointer and the street underneath never gets its tooltip.
     Standard practice for map labels: draw them, don't let them be hit. */
  .endpoint-label, .route-label, .route, .route-ring, .endpoint {{
    pointer-events: none;
  }}
  .endpoint-label {{ font-size: 12px; font-weight: 600; fill: var(--ink); }}
  .route-label {{ font-size: 12px; font-weight: 600; paint-order: stroke;
                  stroke: var(--surface); stroke-width: 4px; stroke-linejoin: round; }}
  .camera {{ cursor: pointer; }}
  .camera:hover {{ stroke: var(--ink); }}

  .controls {{ display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
               padding: 12px 8px 4px; border-top: 1px solid var(--hairline);
               margin-top: 8px; }}
  .controls label {{ font-size: 12px; color: var(--ink2); }}
  input[type=range] {{ width: 260px; accent-color: var(--c-rec); }}
  .readout {{ font-size: 12.5px; color: var(--ink2); font-variant-numeric: tabular-nums; }}
  .readout b {{ color: var(--ink); }}
  button {{ background: transparent; border: 1px solid var(--border); color: var(--ink2);
            border-radius: 6px; padding: 5px 11px; font-size: 12px; cursor: pointer;
            font-family: inherit; }}
  button:hover {{ border-color: var(--ink2); color: var(--ink); }}
  button[aria-pressed=true] {{ border-color: var(--c-rec); color: var(--c-rec); }}

  .legend {{ display: flex; gap: 26px; flex-wrap: wrap; align-items: center;
             padding: 12px 8px 2px; border-top: 1px solid var(--hairline); margin-top: 10px; }}
  .legend-group {{ display: flex; align-items: center; gap: 10px; }}
  .legend-title {{ font-size: 11px; color: var(--muted); text-transform: uppercase;
                   letter-spacing: 0.06em; }}
  .swatch-line {{ display: inline-block; width: 22px; height: 3px; border-radius: 2px;
                  vertical-align: middle; }}
  .legend-item {{ display: flex; align-items: center; gap: 6px; font-size: 12.5px;
                  color: var(--ink2); }}
  .ramp {{ width: 150px; height: 9px; border-radius: 5px;
           background: linear-gradient(to right, {ramp_css}); }}
  .bands {{ display: flex; gap: 12px; }}
  .band {{ display: flex; align-items: center; gap: 5px; font-size: 12px; color: var(--ink2); }}
  .band-chip {{ width: 11px; height: 11px; border-radius: 3px; display: inline-block; }}

  #tip {{ position: fixed; pointer-events: none; opacity: 0; transition: opacity .1s;
          background: #000; border: 1px solid var(--border); border-radius: 8px;
          padding: 8px 11px; font-size: 12.5px; color: var(--ink); max-width: 260px;
          z-index: 20; box-shadow: 0 6px 22px rgba(0,0,0,.55); }}
  #tip .t-head {{ font-weight: 600; margin-bottom: 3px; }}
  #tip .t-row {{ color: var(--ink2); font-variant-numeric: tabular-nums; }}

  h2 {{ font-size: 16px; margin: 0 0 10px; font-weight: 600; }}
  h3 {{ font-size: 13px; margin: 16px 0 6px; color: var(--ink2); font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.05em; }}
  .narrative p {{ margin: 0 0 9px; color: var(--ink2); }}
  .narrative p:first-of-type {{ color: var(--ink); font-size: 15.5px; font-weight: 500; }}
  ul.reasons {{ margin: 0; padding-left: 18px; }}
  ul.reasons li {{ margin-bottom: 3px; color: var(--ink2); }}
  .sub {{ font-size: 12px; color: var(--muted); margin: 0 0 9px 18px; }}

  table {{ width: 100%; border-collapse: collapse; font-size: 13px;
           font-variant-numeric: tabular-nums; }}
  th {{ text-align: right; color: var(--muted); font-weight: 500; font-size: 11.5px;
        text-transform: uppercase; letter-spacing: 0.05em; padding: 6px 10px;
        border-bottom: 1px solid var(--hairline); }}
  th:first-child, td:first-child {{ text-align: left; }}
  th:last-child, td:last-child {{ text-align: left; }}
  td {{ padding: 7px 10px; border-bottom: 1px solid var(--hairline); color: var(--ink2); }}
  tr.recommended td {{ color: var(--ink); }}
  tr.recommended td:last-child {{ color: var(--c-rec); font-weight: 600; }}
  tr.shortest td:last-child {{ color: var(--c-short); }}
  footer {{ color: var(--muted); font-size: 12px; margin-top: 26px;
            border-top: 1px solid var(--hairline); padding-top: 14px; }}
</style></head>
<body>
<div class="wrap">
  <header>
    <h1>{title}</h1>
    <div class="sub-title">{subtitle}</div>
  </header>
  {banner}

  <div class="tiles">{tiles}</div>

  <div class="panel map-panel">
    <svg viewBox="0 0 {width} {height}" role="img"
         aria-label="Street network coloured by crime risk, with the shortest and
                     recommended pedestrian routes drawn on top.">
      <rect width="{width}" height="{height}" fill="{surface}"/>
      <g id="streets">{edges}</g>
      <g id="cameras">{cameras}</g>
      <g id="routes">
        <polyline class="route-ring" points="{shortest_points}"/>
        <polyline class="route route-short" id="shortLine" points="{shortest_points}"/>
        <polyline class="route-ring" points="{recommended_points}"/>
        <polyline class="route route-rec" id="recLine" points="{recommended_points}"/>
      </g>
      <g id="endpoints">
        <circle class="endpoint" cx="{src_x}" cy="{src_y}" r="7" fill="{ink}"/>
        <circle class="endpoint" cx="{dst_x}" cy="{dst_y}" r="7" fill="{ink}"/>
        <text class="endpoint-label" x="{src_x}" y="{src_y}" dx="12" dy="4"
              style="paint-order:stroke;stroke:{surface};stroke-width:4px">Start</text>
        <text class="endpoint-label" x="{dst_x}" y="{dst_y}" dx="12" dy="4"
              style="paint-order:stroke;stroke:{surface};stroke-width:4px">End</text>
      </g>
      <g id="routeLabels">
        <text class="route-label" id="recLabel" x="{rec_lx}" y="{rec_ly}"
              dx="10" dy="-8" fill="{c_rec}">Recommended</text>
        <text class="route-label" id="shortLabel" x="{short_lx}" y="{short_ly}"
              dx="10" dy="16" fill="{c_short}">Shortest</text>
      </g>
    </svg>

    <div class="controls">
      <label for="alpha">Safety preference</label>
      <input type="range" id="alpha" min="0" max="{n_alts}" value="0" step="1"
             aria-label="Safety versus distance preference">
      <span class="readout" id="readout"></span>
      <button id="resetBtn" type="button">Show recommended</button>
      <button id="toggleShort" type="button" aria-pressed="true">Shortest route</button>
    </div>

    <div class="legend">
      <div class="legend-group">
        <span class="legend-title">Routes</span>
        <span class="legend-item">
          <span class="swatch-line" style="background:{c_rec}"></span>Recommended</span>
        <span class="legend-item">
          <span class="swatch-line"
                style="background:repeating-linear-gradient(90deg,{c_short} 0 6px,transparent 6px 10px)">
          </span>Shortest</span>
      </div>
      <div class="legend-group">
        <span class="legend-title">Street risk</span>
        <span class="legend-item">low</span>
        <span class="ramp" role="img" aria-label="Risk colour scale from low to severe"></span>
        <span class="legend-item">severe</span>
      </div>
      <div class="bands">{bands}</div>
    </div>
  </div>

  <div class="panel narrative">
    <h2>Why this route</h2>
    {narrative}
  </div>

  <div class="panel">
    <h2>All non-dominated options</h2>
    <p style="color:var(--muted);font-size:12.5px;margin:0 0 12px">
      Every route below is optimal for some safety preference. Anything longer
      <em>and</em> riskier than another option has been removed — those are never
      the right answer for anyone.
    </p>
    <table>
      <thead><tr>
        <th>alpha</th><th>Distance</th><th>Walk</th><th>Mean risk</th>
        <th>Peak risk</th><th>Exposure</th><th>Extra dist.</th>
        <th>Risk removed</th><th>Role</th>
      </tr></thead>
      <tbody>{table_rows}</tbody>
    </table>
  </div>

  <footer>
    Network: {n_edges} street segments · length-weighted mean risk {mean_risk} ·
    peak segment risk {max_risk}. Selection strategy: <b>{strategy}</b> ·
    verdict: <b>{verdict}</b>.<br>Risk evaluated as at {generated}.
  </footer>
</div>
<div id="tip" role="status" aria-live="polite"></div>

<script>
(function () {{
  "use strict";
  var ALTS = {alts};
  var tip = document.getElementById("tip");
  var recLine = document.getElementById("recLine");
  var shortLine = document.getElementById("shortLine");
  var recRing = recLine.previousElementSibling;
  var slider = document.getElementById("alpha");
  var readout = document.getElementById("readout");

  // ---- tooltip -------------------------------------------------------
  function show(evt, headHtml, rows) {{
    tip.innerHTML = '<div class="t-head">' + headHtml + '</div>' +
      rows.map(function (r) {{ return '<div class="t-row">' + r + '</div>'; }}).join("");
    tip.style.opacity = 1;
    move(evt);
  }}
  function move(evt) {{
    var pad = 14;
    var x = evt.clientX + pad, y = evt.clientY + pad;
    var w = tip.offsetWidth, h = tip.offsetHeight;
    if (x + w > window.innerWidth - 8) x = evt.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = evt.clientY - h - pad;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }}
  function hide() {{ tip.style.opacity = 0; }}

  document.querySelectorAll(".street").forEach(function (el) {{
    el.addEventListener("mousemove", function (e) {{
      show(e, "Street segment " + el.dataset.uv, [
        "Risk " + el.dataset.risk + " (" + el.dataset.band + ")",
        "Length " + el.dataset.len + " m"
      ]);
    }});
    el.addEventListener("mouseleave", hide);
  }});

  document.querySelectorAll(".camera").forEach(function (el) {{
    el.addEventListener("mousemove", function (e) {{
      show(e, el.dataset.name + " (" + el.dataset.cam + ")", [
        "Camera risk " + el.dataset.risk + " (" + el.dataset.band + ")",
        el.dataset.n + " crime detections",
        "Mainly: " + el.dataset.dom
      ]);
    }});
    el.addEventListener("mouseleave", hide);
  }});

  // ---- alpha slider --------------------------------------------------
  // Every option here was computed by the Python Dijkstra. The slider only
  // selects between pre-computed results; it never approximates a route.
  var recIndex = 0;
  ALTS.forEach(function (a, i) {{ if (a.isRecommended) recIndex = i; }});
  slider.max = String(ALTS.length - 1);

  var recLabel = document.getElementById("recLabel");
  var shortLabel = document.getElementById("shortLabel");

  function draw(i) {{
    var a = ALTS[i];
    recLine.setAttribute("points", a.points);
    recRing.setAttribute("points", a.points);
    // Keep the direct label anchored to the line it names.
    var pts = a.points.split(" ");
    var anchor = pts[Math.round(0.42 * (pts.length - 1))].split(",");
    recLabel.setAttribute("x", anchor[0]);
    recLabel.setAttribute("y", anchor[1]);
    recLabel.textContent = a.isRecommended ? "Recommended" :
      "alpha " + a.alpha.toFixed(2);
    readout.innerHTML =
      "alpha <b>" + a.alpha.toFixed(2) + "</b> &middot; " +
      "<b>" + a.length.toLocaleString() + " m</b> (" + a.eta + " min) &middot; " +
      "mean risk <b>" + a.mean.toFixed(3) + "</b> &middot; " +
      (a.overhead >= 0 ? "+" : "") + a.overhead.toFixed(1) + "% distance for " +
      "<b>" + a.reduction.toFixed(1) + "%</b> less risk" +
      (a.isRecommended ? " &middot; <b>recommended</b>" : "");
    slider.value = String(i);
  }}

  slider.addEventListener("input", function () {{ draw(parseInt(slider.value, 10)); }});
  document.getElementById("resetBtn").addEventListener("click", function () {{
    draw(recIndex);
  }});

  var shortBtn = document.getElementById("toggleShort");
  shortBtn.addEventListener("click", function () {{
    var on = shortBtn.getAttribute("aria-pressed") === "true";
    shortBtn.setAttribute("aria-pressed", String(!on));
    var vis = on ? "hidden" : "visible";
    shortLine.style.visibility = vis;
    shortLine.previousElementSibling.style.visibility = vis;
    shortLabel.style.visibility = vis;
  }});

  draw(recIndex);
}})();
</script>
</body></html>
"""
