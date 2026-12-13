"""
The project's visual parameters, in one place.

Every colour below was chosen by rule and then machine-validated, not picked by
eye. The checks that were run, and what they guarantee:

RISK RAMP — sequential, single hue (red), 6 steps
    Risk is a continuous magnitude with a clear bad end, so it takes a
    single-hue sequential ramp. Red rather than the usual blue because a
    safety map that painted danger blue would fight the viewer's instinct on
    every glance.
    Validated on the dark surface #16161a as an ordinal ramp:
        lightness monotone        PASS
        adjacent lightness gaps   PASS (all >= 0.06 — every step is visibly
                                  distinct from its neighbours)
        low end vs surface        PASS (2.25:1 — the quietest streets stay
                                  visible instead of vanishing into the page)
        single hue                PASS (spread 8 degrees — no rainbow)

    On a dark surface the ramp runs dark -> bright as risk rises, so low risk
    recedes toward the background and danger is what draws the eye. That is
    the correct direction for a dark theme; simply reversing a light-mode ramp
    would make the safest streets the loudest thing on the map.

ROUTE SERIES — categorical, 2 slots
    The two routes are identities, not magnitudes, so they take categorical
    hues: blue for the distance-only baseline, green for the recommendation.
    Green is not decoration -- it is the one hue a reader already associates
    with "the safe option", and it cannot be confused with the red risk ramp.
    Validated on the same surface, all pairs:
        lightness band            PASS
        chroma floor              PASS
        colour-vision separation  PASS (worst pair deltaE 19.6, target >= 8)
        normal-vision separation  PASS (deltaE 20.9, floor 15)
        contrast vs surface       PASS (both >= 3:1)

    Colour is still never the only channel: both routes carry a direct text
    label on the map and appear in the legend and the data table, so the map
    remains readable in greyscale, in print, and to a colourblind reader.
"""

from __future__ import annotations

from typing import List, Tuple

# --- surfaces and ink ------------------------------------------------------
SURFACE = "#16161a"  # chart surface
PAGE = "#0d0d0e"  # page plane behind the chart
INK_PRIMARY = "#ffffff"
INK_SECONDARY = "#c3c2b7"
INK_MUTED = "#898781"
HAIRLINE = "#2c2c2a"
BORDER = "rgba(255,255,255,0.10)"

# --- sequential risk ramp, low risk -> high risk ---------------------------
RISK_RAMP: List[str] = [
    "#87372e",  # 0.0  quiet
    "#b6402e",
    "#dc4f37",
    "#f57452",
    "#ffa48c",
    "#ffd0c2",  # 1.0  severe
]

# --- categorical route series ---------------------------------------------
COLOR_SHORTEST = "#3987e5"  # blue  — distance-only baseline
COLOR_RECOMMENDED = "#199e70"  # green — the recommendation
COLOR_CAMERA = "#c3c2b7"

# Band boundaries must match RISK_BANDS in routing/explain.py, so the legend,
# the prose and the map can never tell the reader different things.
BAND_EDGES: List[Tuple[float, str]] = [
    (0.00, "low"),
    (0.15, "moderate"),
    (0.35, "elevated"),
    (0.55, "high"),
    (0.75, "severe"),
]


def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        max(0, min(255, round(r))), max(0, min(255, round(g))),
        max(0, min(255, round(b))),
    )


def risk_color(risk: float) -> str:
    """Continuous colour for a risk value in [0, 1].

    Linearly interpolates between the validated ramp steps. Interpolating
    between adjacent validated steps cannot leave the hue band or break
    monotonic lightness, so the guarantees survive the continuous version.
    """
    r = 0.0 if risk < 0.0 else (1.0 if risk > 1.0 else risk)
    n = len(RISK_RAMP) - 1
    pos = r * n
    i = min(int(pos), n - 1)
    t = pos - i
    c0 = _hex_to_rgb(RISK_RAMP[i])
    c1 = _hex_to_rgb(RISK_RAMP[i + 1])
    return _rgb_to_hex(*(a + (b - a) * t for a, b in zip(c0, c1)))


def risk_width(risk: float, base: float = 1.6, extra: float = 2.4) -> float:
    """Stroke width as a second, redundant channel for risk.

    Colour alone must never carry meaning. Making risky streets thicker as
    well as brighter means the map still communicates in greyscale, in print,
    and to a reader with any form of colour-vision deficiency.
    """
    r = 0.0 if risk < 0.0 else (1.0 if risk > 1.0 else risk)
    return base + extra * (r**1.4)
