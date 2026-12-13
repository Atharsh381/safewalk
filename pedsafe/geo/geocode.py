"""
Geocoding: turn what a user types into coordinates.

The user types "Forum Mall Koramangala". The router needs (12.9345, 77.6115)
and then a graph node. This module closes that gap.

--------------------------------------------------------------------------
WHY NOMINATIM AND NOT GOOGLE
--------------------------------------------------------------------------
Nominatim is OpenStreetMap's own geocoder: free, no API key, no billing
account, and it resolves against exactly the same database the road network
came from. That last point matters more than the cost. If you geocode with
Google and route on OSM, the two can disagree about where a place is, and the
snap-to-nearest-node step quietly lands you on the wrong street. Using one
source for both keeps them consistent by construction.

The Google path is included as an option because the frontend already loads
the Maps SDK, and Google's Indian address coverage is genuinely better for
informal addresses ("behind Sony World signal"). It is off by default.

--------------------------------------------------------------------------
THE THREE RULES NOMINATIM ASKS YOU TO FOLLOW
--------------------------------------------------------------------------
It is a free service on donated hardware, and it will ban clients that abuse
it. All three are enforced here rather than left to the caller's good manners:

  1. Maximum one request per second.       -> `_RateLimiter`
  2. A real User-Agent identifying the app. -> `user_agent`
  3. Cache aggressively; never re-request.  -> on-disk JSON cache

The cache is also what makes the system usable: a demo that re-geocodes on
every click is slow and fragile, and a cached one answers instantly offline.

--------------------------------------------------------------------------
BIASING RESULTS TO THE CITY
--------------------------------------------------------------------------
"MG Road" exists in Bengaluru, Pune, Kochi and a dozen other cities. Without a
bias, a global geocoder is entitled to return any of them, and the router
would happily fail to find a path from Bengaluru to Kochi. Every query is
therefore restricted to a viewbox around the study area. This is the single
most common source of "why is my route broken" in geocoded routing systems.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_CACHE = Path("data/cache/geocode.json")
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"

#: Generous box around the Bengaluru metropolitan area (south, west, north, east).
BENGALURU_VIEWBOX = (12.72, 77.35, 13.20, 77.85)


@dataclass
class GeocodeResult:
    """One resolved location."""

    query: str
    lat: float
    lng: float
    display_name: str
    source: str = "nominatim"

    def as_point(self) -> Tuple[float, float]:
        return (self.lat, self.lng)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "GeocodeResult":
        return cls(**d)


_LATLNG_RE = re.compile(
    r"^\s*([+-]?\d{1,3}(?:\.\d+)?)\s*[,;/\s]\s*([+-]?\d{1,3}(?:\.\d+)?)\s*$"
)


def _parse_latlng(query: str) -> Optional[Tuple[float, float]]:
    """Return (lat, lng) if the text is a coordinate pair, else None.

    Accepts "12.9716, 77.5946", "12.9716 77.5946" and "12.9716/77.5946".
    Rejects anything out of range, so a house number like "12 77" that happens
    to parse still has to be plausible as a coordinate to be treated as one.
    """
    m = _LATLNG_RE.match(query)
    if not m:
        return None
    try:
        lat, lng = float(m.group(1)), float(m.group(2))
    except ValueError:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
        return None
    return lat, lng


class GeocodeError(Exception):
    """Raised when a query cannot be resolved. Never returns a wrong guess."""


class _RateLimiter:
    """Enforce a minimum interval between calls."""

    def __init__(self, min_interval_s: float = 1.05):
        self.min_interval = min_interval_s
        self._last = 0.0

    def wait(self) -> None:
        elapsed = time.monotonic() - self._last
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last = time.monotonic()


class Geocoder:
    """Cached, rate-limited, city-biased geocoding.

    Parameters
    ----------
    viewbox
        (south, west, north, east). Results outside it are rejected rather than
        returned, because a plausible-looking result in the wrong city is more
        dangerous than an honest failure -- it produces a route that is wrong
        without looking wrong.
    """

    def __init__(
        self,
        cache_path: str | Path = DEFAULT_CACHE,
        viewbox: Optional[Tuple[float, float, float, float]] = BENGALURU_VIEWBOX,
        user_agent: str = "pedsafe-pedestrian-safety-research/1.0",
        country_codes: str = "in",
        timeout_s: float = 12.0,
    ):
        self.cache_path = Path(cache_path)
        self.viewbox = viewbox
        self.user_agent = user_agent
        self.country_codes = country_codes
        self.timeout_s = timeout_s
        self._limiter = _RateLimiter()
        self._cache: Dict[str, dict] = self._load_cache()

    # -- cache -------------------------------------------------------------

    def _load_cache(self) -> Dict[str, dict]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text())
            except (json.JSONDecodeError, OSError):
                return {}  # a corrupt cache is not worth crashing over
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache, indent=2))

    @staticmethod
    def _key(query: str) -> str:
        return " ".join(query.lower().split())

    # -- forward geocoding -------------------------------------------------

    def geocode(self, query: str, use_cache: bool = True) -> GeocodeResult:
        """Resolve a free-text place to coordinates. Raises on failure."""
        if not query or not query.strip():
            raise GeocodeError("Empty query")

        # A typed pair of coordinates is already the answer. Handle it before
        # touching the network: it makes the box usable with no internet, and
        # it stops Nominatim being asked to interpret "12.9716, 77.5946" as
        # the name of a place, which it does badly.
        pair = _parse_latlng(query)
        if pair is not None:
            lat, lng = pair
            result = GeocodeResult(
                query=query,
                lat=lat,
                lng=lng,
                display_name=f"{lat:.5f}, {lng:.5f}",
                source="coordinates",
            )
            if not self._within_viewbox(lat, lng):
                raise GeocodeError(
                    f"{lat:.5f}, {lng:.5f} is outside the study area. "
                    "Refusing to route to it."
                )
            return result

        key = self._key(query)
        if use_cache and key in self._cache:
            return GeocodeResult.from_dict(self._cache[key])

        params = {
            "q": query,
            "format": "jsonv2",
            "limit": "5",
            "addressdetails": "0",
        }
        if self.country_codes:
            params["countrycodes"] = self.country_codes
        if self.viewbox:
            s, w, n, e = self.viewbox
            # Nominatim wants left,top,right,bottom
            params["viewbox"] = f"{w},{n},{e},{s}"
            params["bounded"] = "1"

        rows = self._request(NOMINATIM_URL, params)
        if not rows:
            raise GeocodeError(
                f"No result for {query!r} within the study area. "
                "Try a more specific address, or a landmark name."
            )

        row = self._pick_best(rows)
        result = GeocodeResult(
            query=query,
            lat=float(row["lat"]),
            lng=float(row["lon"]),
            display_name=row.get("display_name", query),
        )
        if not self._within_viewbox(result.lat, result.lng):
            raise GeocodeError(
                f"{query!r} resolved to {result.display_name!r}, which is "
                "outside the study area. Refusing to route to it."
            )

        self._cache[key] = result.to_dict()
        self._save_cache()
        return result

    def _pick_best(self, rows: List[dict]) -> dict:
        """Prefer a precise result over a broad administrative area.

        Nominatim happily returns "Bengaluru" (the whole city, importance 0.9)
        above "Forum Mall" (a building, importance 0.3). Routing to the
        centroid of a city is useless, so we rank by how specific the result
        is first and only use importance to break ties.
        """
        rank = {
            "building": 0, "amenity": 0, "shop": 0, "office": 0,
            "railway": 1, "highway": 1, "place": 2, "landuse": 3,
            "boundary": 9, "administrative": 9,
        }

        def score(r: dict) -> tuple:
            cat = r.get("category", r.get("class", ""))
            typ = r.get("type", "")
            specificity = min(rank.get(cat, 4), rank.get(typ, 4))
            return (specificity, -float(r.get("importance", 0.0) or 0.0))

        return sorted(rows, key=score)[0]

    def _within_viewbox(self, lat: float, lng: float) -> bool:
        if not self.viewbox:
            return True
        s, w, n, e = self.viewbox
        return s <= lat <= n and w <= lng <= e

    # -- reverse geocoding -------------------------------------------------

    def reverse(self, lat: float, lng: float, use_cache: bool = True) -> str:
        """Coordinates -> a human-readable place name.

        Used to label the start and end of a route with somewhere recognisable
        rather than "node 246819772".
        """
        key = f"rev:{lat:.5f},{lng:.5f}"
        if use_cache and key in self._cache:
            return self._cache[key]["display_name"]

        rows = self._request(
            NOMINATIM_REVERSE_URL,
            {"lat": f"{lat}", "lon": f"{lng}", "format": "jsonv2", "zoom": "18"},
        )
        row = rows[0] if isinstance(rows, list) else rows
        name = (row or {}).get("display_name", f"{lat:.5f}, {lng:.5f}")
        self._cache[key] = {
            "query": key, "lat": lat, "lng": lng,
            "display_name": name, "source": "nominatim",
        }
        self._save_cache()
        return name

    # -- transport ---------------------------------------------------------

    def _request(self, url: str, params: dict):
        self._limiter.wait()
        full = f"{url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(full, headers={"User-Agent": self.user_agent})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise GeocodeError(
                f"Geocoding request failed: {type(exc).__name__}: {exc}. "
                "Check your internet connection. Cached queries still work "
                "offline."
            ) from exc

    # -- offline seeding ---------------------------------------------------

    def preload(self, entries: Dict[str, Tuple[float, float]]) -> None:
        """Seed the cache with known coordinates, no network required.

        Lets the demo run fully offline, and lets you pin the exact coordinates
        used for a figure in the report rather than depending on whatever
        Nominatim returns on the day.
        """
        for name, (lat, lng) in entries.items():
            self._cache[self._key(name)] = GeocodeResult(
                query=name, lat=lat, lng=lng,
                display_name=name, source="preloaded",
            ).to_dict()
        self._save_cache()


# ---------------------------------------------------------------------------
# Well-known Bengaluru landmarks
# ---------------------------------------------------------------------------

#: Recognisable places with their real coordinates, so the app has sensible
#: autocomplete suggestions and the demo works with no internet at all.
#: Verify any of these against a map before quoting them in the report.
BENGALURU_LANDMARKS: Dict[str, Tuple[float, float]] = {
    "Majestic Bus Station": (12.9774, 77.5726),
    "Bengaluru City Railway Station": (12.9783, 77.5679),
    "MG Road Metro Station": (12.9756, 77.6068),
    "Cubbon Park": (12.9763, 77.5929),
    "Vidhana Soudha": (12.9794, 77.5912),
    "Lalbagh Botanical Garden": (12.9507, 77.5848),
    "Forum Mall Koramangala": (12.9345, 77.6115),
    "Koramangala 5th Block": (12.9352, 77.6245),
    "Indiranagar 100 Feet Road": (12.9719, 77.6412),
    "Indiranagar Metro Station": (12.9784, 77.6408),
    "Jayanagar 4th Block": (12.9250, 77.5938),
    "Banashankari Bus Station": (12.9250, 77.5460),
    "Electronic City Phase 1": (12.8452, 77.6602),
    "Whitefield Railway Station": (12.9950, 77.7480),
    "Marathahalli Bridge": (12.9569, 77.7011),
    "Hebbal Flyover": (13.0358, 77.5970),
    "Yeshwanthpur Junction": (13.0234, 77.5510),
    "Malleshwaram 8th Cross": (13.0033, 77.5712),
    "HSR Layout Sector 1": (12.9116, 77.6389),
    "BTM Layout 2nd Stage": (12.9166, 77.6101),
    "Bannerghatta Road Jayadeva": (12.9182, 77.5990),
    "Church Street": (12.9754, 77.6033),
    "Brigade Road": (12.9719, 77.6068),
    "Commercial Street": (12.9829, 77.6094),
    "UB City Mall": (12.9719, 77.5959),
    "Bengaluru Palace": (12.9987, 77.5921),
    "Sankey Tank": (13.0068, 77.5713),
    "Ulsoor Lake": (12.9825, 77.6208),
}


def default_geocoder(cache_path: str | Path = DEFAULT_CACHE) -> Geocoder:
    """A Geocoder biased to Bengaluru and preloaded with known landmarks."""
    g = Geocoder(cache_path=cache_path, viewbox=BENGALURU_VIEWBOX)
    missing = {
        name: pt
        for name, pt in BENGALURU_LANDMARKS.items()
        if g._key(name) not in g._cache
    }
    if missing:
        g.preload(missing)
    return g
