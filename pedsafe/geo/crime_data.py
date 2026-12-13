"""
Real crime data: historical incidents as a second evidence source.

--------------------------------------------------------------------------
READ THIS BEFORE PLANNING YOUR REPORT: THE INDIA DATA PROBLEM
--------------------------------------------------------------------------
This module can consume real incident-level crime data. Whether such data
EXISTS for Bengaluru is a separate question, and the honest answer is: probably
not in the form this system ideally wants.

What routing needs is INCIDENT-LEVEL data: one row per offence, each with a
latitude, a longitude, a category and a date. Several countries publish exactly
that (see `REFERENCE_SOURCES` below). India generally does not. The National
Crime Records Bureau publishes AGGREGATE statistics -- counts by category per
city or district per year -- with no coordinates at all. You cannot build a
street-level risk surface from a number like "Bengaluru, 2023, robbery: 1,432".

So verify before you commit. Three outcomes, in descending order of quality:

  A. Incident-level open data with coordinates exists for Bengaluru.
     Use `load_incidents_csv` / `load_incidents_geojson` directly. Best case.

  B. Only ward- or station-level aggregates exist.
     Use `load_ward_aggregates` with a ward boundary file. Each ward becomes
     one evidence point at its centroid, weighted by its count. Coarser than
     street level -- a ward is roughly a square kilometre -- but real, and
     honestly described as ward-resolution in the report.

  C. Nothing usable is published.
     Fall back to model detections alone, which is what your objectives
     actually ask for ("risk scores based on the DETECTED crime activities").
     Then use a foreign city's open data as a SEPARATE, clearly-labelled
     validation experiment showing the risk model works on real incidents.
     This is not a failure; it is a documented data-availability limitation,
     and examiners respect that far more than an invented dataset.

Do not, under any circumstances, fabricate Bengaluru crime coordinates and
present them as real. That is the one mistake in this project that would be
genuinely dishonest rather than merely imprecise.

--------------------------------------------------------------------------
HOW HISTORICAL INCIDENTS ENTER THE RISK ENGINE
--------------------------------------------------------------------------
The risk engine is camera-centric: evidence accumulates at sensors, and sensors
project risk into space through a Gaussian kernel. Rather than build a parallel
mechanism for historical data, incidents are binned onto a spatial grid and each
occupied cell becomes a VIRTUAL SENSOR at its centroid.

This is deliberate reuse, not a hack. It means historical incidents flow through
exactly the same severity weighting, time decay, saturation and noisy-OR
combination that model detections do -- all of it already tested. It also means
the explanation layer can name a historical cluster the same way it names a
camera, so the user gets one coherent account of why a street is risky.

Virtual sensors are prefixed `hist_` and carry `is_historical=True`, so the map
and the explanation can always distinguish "a camera watched this happen" from
"this is where offences were recorded in the past". Those are different claims
and the system never blurs them.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..network.graph import Camera, RoadNetwork
from ..risk.scoring import Detection
from ..taxonomy import UCF_CRIME_CLASSES

_SECONDS_PER_DAY = 86_400.0


# ---------------------------------------------------------------------------
# The incident record
# ---------------------------------------------------------------------------


@dataclass
class CrimeIncident:
    """One recorded offence at a real place and time."""

    lat: float
    lng: float
    timestamp: float  # unix seconds, UTC
    category: str  # the source's own wording
    mapped_class: str = "Robbery"  # our taxonomy, after mapping
    source: str = "unknown"
    incident_id: Optional[str] = None
    #: How many offences this row represents. 1 for incident-level data;
    #: the ward count for aggregate data.
    count: int = 1

    def to_dict(self) -> dict:
        return {
            "lat": self.lat, "lng": self.lng, "timestamp": self.timestamp,
            "category": self.category, "mapped_class": self.mapped_class,
            "source": self.source, "incident_id": self.incident_id,
            "count": self.count,
        }


# ---------------------------------------------------------------------------
# Mapping foreign category names onto our taxonomy
# ---------------------------------------------------------------------------

#: Substring patterns -> UCF-Crime class. Checked in order, first match wins,
#: so put specific patterns before general ones ("armed robbery" before
#: "robbery", "sexual assault" before "assault").
#:
#: This mapping is a modelling decision and belongs in the report. Every real
#: crime taxonomy is richer and differently-cut than UCF-Crime's 13 classes,
#: so some information is necessarily lost. Losing it visibly, in a table
#: someone can argue with, is the right way to lose it.
CATEGORY_PATTERNS: List[Tuple[str, str]] = [
    # Homicide/firearm and explosive/arson wording has no equivalent class
    # left in this reduced taxonomy (Shooting, Explosion, Arson were removed
    # as rare-in-Bengaluru deployment decisions) and is deliberately left
    # unmatched here, so it falls through to UNMAPPED_CLASS below rather than
    # being silently folded into an unrelated bucket.
    (r"sexual assault|rape|molest", "Abuse"),
    (r"aggravated assault|assault|battery|grievous|wounding|violence", "Abuse"),
    (r"armed robbery|robbery|mugging|snatch|dacoity|chain.?snatch", "Robbery"),
    (r"kidnap|abduct|domestic|cruelty|abuse|harass", "Abuse"),
    (r"affray|public order|riot|brawl|fight", "Fighting"),
    (r"burglar|housebreak|breaking and entering|b&e", "Stealing"),
    (r"shoplift|retail theft", "Shoplifting"),
    (r"vehicle theft|motor theft|theft|larceny|steal|pickpocket", "Stealing"),
    (r"vandal|criminal damage|mischief|graffiti|damage", "Stealing"),
    (r"traffic|road accident|collision|hit and run|rash driving", "RoadAccidents"),
    (r"arrest|apprehend", "Arrest"),
]

_COMPILED = [(re.compile(p, re.I), c) for p, c in CATEGORY_PATTERNS]

#: Used when no pattern matches -- including homicide/firearm and
#: explosive/arson wording, which no longer has a matching class in this
#: reduced taxonomy. Robbery is the highest-severity class remaining after
#: Shooting, Explosion, Arson, and Assault were removed, so an unmapped
#: category is treated as a moderate-to-severe violent offence rather than
#: being silently dropped.
UNMAPPED_CLASS = "Robbery"


def map_category(raw: str) -> str:
    """Map a source's category wording onto a UCF-Crime class."""
    if not raw:
        return UNMAPPED_CLASS
    text = str(raw).strip()
    if text in UCF_CRIME_CLASSES:
        return text  # already ours
    for pattern, cls in _COMPILED:
        if pattern.search(text):
            return cls
    return UNMAPPED_CLASS


def mapping_report(categories: Iterable[str]) -> List[Tuple[str, str, int]]:
    """(raw category, mapped class, count), most frequent first.

    Print this and put it in the report. It is the audit trail for every
    judgement this module made about someone else's taxonomy, and it makes
    unmapped categories -- the ones silently becoming Assault -- visible
    instead of invisible.
    """
    counts: Dict[str, int] = {}
    for c in categories:
        counts[str(c)] = counts.get(str(c), 0) + 1
    rows = [(raw, map_category(raw), n) for raw, n in counts.items()]
    rows.sort(key=lambda r: -r[2])
    return rows


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def _parse_timestamp(value, default: Optional[float] = None) -> float:
    """Parse whatever the source calls a date into unix seconds."""
    if value is None or value == "":
        if default is None:
            raise ValueError("Missing timestamp and no default supplied")
        return default
    if isinstance(value, (int, float)):
        v = float(value)
        # Heuristic: milliseconds if it is far beyond a plausible second-scale
        # epoch. 1e11 seconds is the year 5138, so anything above it is ms.
        return v / 1000.0 if v > 1e11 else v

    text = str(value).strip()
    try:
        return float(text) if float(text) <= 1e11 else float(text) / 1000.0
    except ValueError:
        pass

    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y", "%m/%d/%Y %I:%M:%S %p",
        "%m/%d/%Y", "%Y-%m",
    ):
        try:
            dt = datetime.strptime(text.replace("Z", ""), fmt)
            return dt.replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        pass
    if default is not None:
        return default
    raise ValueError(f"Could not parse a date from {value!r}")


def load_incidents_csv(
    path: str | Path,
    lat_col: str = "latitude",
    lng_col: str = "longitude",
    date_col: str = "date",
    category_col: str = "category",
    count_col: Optional[str] = None,
    source: Optional[str] = None,
    default_timestamp: Optional[float] = None,
    max_rows: Optional[int] = None,
    verbose: bool = True,
) -> List[CrimeIncident]:
    """Load incident-level crime data from a CSV.

    Column names are parameters because every publisher names them
    differently. Rows with unusable coordinates are skipped and counted, not
    silently dropped -- a loader that quietly discards 40% of your data while
    reporting success is worse than one that crashes.
    """
    path = Path(path)
    source = source or path.stem
    out: List[CrimeIncident] = []
    skipped_coords = skipped_date = 0

    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {lat_col, lng_col} - set(reader.fieldnames or [])
        if missing:
            raise KeyError(
                f"CSV {path} has no column(s) {sorted(missing)}. "
                f"Found: {reader.fieldnames}. Pass the right lat_col/lng_col."
            )
        for i, row in enumerate(reader):
            if max_rows is not None and len(out) >= max_rows:
                break
            try:
                lat = float(row[lat_col])
                lng = float(row[lng_col])
            except (TypeError, ValueError):
                skipped_coords += 1
                continue
            if not (-90 <= lat <= 90 and -180 <= lng <= 180) or (lat == 0 and lng == 0):
                skipped_coords += 1  # (0, 0) is the classic "missing" sentinel
                continue
            try:
                ts = _parse_timestamp(row.get(date_col), default_timestamp)
            except ValueError:
                skipped_date += 1
                continue
            raw_cat = row.get(category_col, "") or ""
            n = 1
            if count_col:
                try:
                    n = max(1, int(float(row.get(count_col, 1) or 1)))
                except (TypeError, ValueError):
                    n = 1
            out.append(
                CrimeIncident(
                    lat=lat, lng=lng, timestamp=ts, category=raw_cat,
                    mapped_class=map_category(raw_cat), source=source, count=n,
                    incident_id=row.get("id") or row.get("case_number"),
                )
            )

    if verbose:
        print(f"  loaded {len(out):,} incidents from {path.name}")
        if skipped_coords or skipped_date:
            print(
                f"  skipped {skipped_coords:,} with unusable coordinates, "
                f"{skipped_date:,} with unparseable dates"
            )
    return out


def load_incidents_geojson(
    path: str | Path,
    date_prop: str = "date",
    category_prop: str = "category",
    source: Optional[str] = None,
    default_timestamp: Optional[float] = None,
    verbose: bool = True,
) -> List[CrimeIncident]:
    """Load incident-level crime data from a GeoJSON FeatureCollection."""
    path = Path(path)
    source = source or path.stem
    data = json.loads(Path(path).read_text())
    features = data.get("features", data if isinstance(data, list) else [])

    out: List[CrimeIncident] = []
    skipped = 0
    for feat in features:
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Point":
            skipped += 1
            continue
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            skipped += 1
            continue
        lng, lat = float(coords[0]), float(coords[1])  # GeoJSON is lng, lat
        props = feat.get("properties") or {}
        try:
            ts = _parse_timestamp(props.get(date_prop), default_timestamp)
        except ValueError:
            skipped += 1
            continue
        raw_cat = props.get(category_prop, "") or ""
        out.append(
            CrimeIncident(
                lat=lat, lng=lng, timestamp=ts, category=raw_cat,
                mapped_class=map_category(raw_cat), source=source,
            )
        )
    if verbose:
        print(f"  loaded {len(out):,} incidents from {path.name} ({skipped} skipped)")
    return out


def load_ward_aggregates(
    path: str | Path,
    ward_centroids: Dict[str, Tuple[float, float]],
    ward_col: str = "ward",
    count_col: str = "count",
    category_col: str = "category",
    date_col: Optional[str] = None,
    default_timestamp: Optional[float] = None,
    verbose: bool = True,
) -> List[CrimeIncident]:
    """Load ward/zone-level AGGREGATE counts -- outcome B in the header note.

    Each ward contributes one evidence point at its centroid, weighted by its
    count. Be explicit in the report that the resulting risk surface is
    ward-resolution: it can say "this neighbourhood is worse than that one",
    it cannot say "this street is worse than the next one over".
    """
    path = Path(path)
    default_timestamp = default_timestamp or datetime.now(timezone.utc).timestamp()
    out: List[CrimeIncident] = []
    unknown_wards = set()

    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            ward = (row.get(ward_col) or "").strip()
            centroid = ward_centroids.get(ward) or ward_centroids.get(ward.lower())
            if centroid is None:
                unknown_wards.add(ward)
                continue
            try:
                n = int(float(row.get(count_col, 0) or 0))
            except (TypeError, ValueError):
                continue
            if n <= 0:
                continue
            ts = (
                _parse_timestamp(row.get(date_col), default_timestamp)
                if date_col else default_timestamp
            )
            raw_cat = row.get(category_col, "") or ""
            out.append(
                CrimeIncident(
                    lat=centroid[0], lng=centroid[1], timestamp=ts,
                    category=raw_cat, mapped_class=map_category(raw_cat),
                    source=f"{path.stem}:ward", count=n,
                )
            )
    if verbose:
        print(f"  loaded {len(out)} ward-aggregate rows from {path.name}")
        if unknown_wards:
            print(
                f"  {len(unknown_wards)} ward name(s) had no centroid and were "
                f"skipped: {sorted(unknown_wards)[:5]}"
            )
    return out


# ---------------------------------------------------------------------------
# Incidents -> virtual sensors the risk engine understands
# ---------------------------------------------------------------------------


def incidents_to_sensors(
    incidents: Sequence[CrimeIncident],
    network: RoadNetwork,
    cell_size_m: float = 150.0,
    confidence: float = 0.85,
    exposure_clips_per_cell: int = 400,
    max_cells: int = 4000,
    verbose: bool = True,
) -> Tuple[List[Camera], List[Detection]]:
    """Bin incidents onto a grid; each occupied cell becomes a virtual sensor.

    Returns (virtual cameras, detections) ready to add to the network and feed
    to the risk engine alongside real model detections.

    Parameters
    ----------
    cell_size_m
        Grid resolution. Should be comparable to the risk kernel's influence
        radius: much finer wastes effort the kernel will smooth away anyway,
        much coarser throws away spatial detail the data actually has.
    confidence
        Confidence attached to a historical record. NOT 1.0, deliberately.
        Recorded crime is not ground truth -- it under-counts unreported
        offences and is geocoded to a street or block rather than a point --
        so it should not outweigh a high-confidence model detection.
    exposure_clips_per_cell
        The exposure denominator for a virtual sensor. It has no real
        observation count, so we assign a constant, which makes a cell's risk
        proportional to its incident count. Constant across cells means cells
        are compared fairly against each other.
    """
    if not incidents:
        return [], []

    # Project every incident into the network's metre space so binning happens
    # in metres, not degrees -- degree-sized cells would be rectangles that
    # change shape with latitude.
    origin_lat = network.origin_lat
    m_per_deg_lat = 111_132.92 - 559.82 * math.cos(2 * math.radians(origin_lat))
    m_per_deg_lng = 111_412.84 * math.cos(math.radians(origin_lat)) - 93.5 * math.cos(
        3 * math.radians(origin_lat)
    )

    def to_xy(lat: float, lng: float) -> Tuple[float, float]:
        return (
            (lng - network.origin_lng) * m_per_deg_lng,
            (lat - origin_lat) * m_per_deg_lat,
        )

    min_x, min_y, max_x, max_y = network.bounds()
    pad = cell_size_m * 2

    cells: Dict[Tuple[int, int], List[CrimeIncident]] = {}
    outside = 0
    for inc in incidents:
        x, y = to_xy(inc.lat, inc.lng)
        if not (min_x - pad <= x <= max_x + pad and min_y - pad <= y <= max_y + pad):
            outside += 1
            continue  # outside the study area; not our problem to route around
        key = (int(math.floor(x / cell_size_m)), int(math.floor(y / cell_size_m)))
        cells.setdefault(key, []).append(inc)

    if len(cells) > max_cells:
        # Keep the busiest cells. Reported, never silent.
        ranked = sorted(cells.items(), key=lambda kv: -sum(i.count for i in kv[1]))
        dropped = len(cells) - max_cells
        total_dropped = sum(sum(i.count for i in v) for _, v in ranked[max_cells:])
        cells = dict(ranked[:max_cells])
        if verbose:
            print(
                f"  capped at {max_cells} cells: dropped {dropped} sparse cells "
                f"holding {total_dropped:,} incidents "
                f"(raise max_cells or cell_size_m to keep them)"
            )

    cameras: List[Camera] = []
    detections: List[Detection] = []

    for (cx, cy), group in sorted(cells.items()):
        x = (cx + 0.5) * cell_size_m
        y = (cy + 0.5) * cell_size_m
        lat = origin_lat + y / m_per_deg_lat
        lng = network.origin_lng + x / m_per_deg_lng
        sensor_id = f"hist_{cx}_{cy}"
        total = sum(i.count for i in group)

        cameras.append(
            Camera(
                id=sensor_id, x=x, y=y, lat=lat, lng=lng,
                name=f"Recorded-crime cluster ({total} incident"
                     f"{'s' if total != 1 else ''})",
            )
        )
        for inc in group:
            detections.append(
                Detection(
                    camera_id=sensor_id,
                    timestamp=inc.timestamp,
                    crime_type=inc.mapped_class,
                    confidence=confidence,
                    clip_id=inc.incident_id,
                    video=f"HISTORICAL:{inc.source}",
                    count=inc.count,
                )
            )
        # The exposure row that makes this cell's risk a rate, not a raw count.
        detections.append(
            Detection(
                camera_id=sensor_id,
                timestamp=max(i.timestamp for i in group),
                crime_type="Normal",
                confidence=1.0,
                clip_id=f"{sensor_id}_exposure",
                video="HISTORICAL:exposure",
                count=exposure_clips_per_cell,
            )
        )

    if verbose:
        print(
            f"  {len(cameras):,} virtual sensors from {len(incidents):,} incidents "
            f"({cell_size_m:.0f} m cells)"
        )
        if outside:
            print(f"  {outside:,} incidents fell outside the study area")
    return cameras, detections


def attach_historical(
    network: RoadNetwork,
    incidents: Sequence[CrimeIncident],
    cell_size_m: float = 150.0,
    verbose: bool = True,
    **kwargs,
) -> List[Detection]:
    """Add historical crime to a network as virtual sensors, in place.

    Returns the detections to merge with your model's detections before
    building the risk field.
    """
    cameras, detections = incidents_to_sensors(
        incidents, network, cell_size_m=cell_size_m, verbose=verbose, **kwargs
    )
    for cam in cameras:
        if cam.id not in network.cameras:
            network.add_camera(cam)
    return detections


def is_historical_sensor(camera_id: str) -> bool:
    """True for a virtual sensor derived from historical records.

    The map and the explanation use this to keep two different claims apart:
    "a camera watched this happen" versus "offences were recorded here before".
    """
    return camera_id.startswith("hist_")


# ---------------------------------------------------------------------------
# Where to actually get data
# ---------------------------------------------------------------------------

REFERENCE_SOURCES: Dict[str, dict] = {
    "uk_police": {
        "name": "UK Police street-level crime",
        "url": "https://data.police.uk/docs/method/crime-street/",
        "coverage": "England, Wales, Northern Ireland",
        "granularity": "incident-level, snapped to anonymised map points",
        "key_required": False,
        "notes": "The cleanest free incident-level source anywhere. JSON API, "
                 "monthly, lat/lng + category. Ideal for a validation "
                 "experiment if Indian data proves unavailable.",
        "example": "https://data.police.uk/api/crimes-street/all-crime"
                   "?lat=51.5074&lng=-0.1278&date=2024-01",
    },
    "chicago": {
        "name": "City of Chicago crimes",
        "url": "https://data.cityofchicago.org/resource/ijzp-q8t2.json",
        "coverage": "Chicago, 2001 to present, millions of rows",
        "granularity": "incident-level, block-level coordinates",
        "key_required": False,
        "notes": "Socrata API. Columns: latitude, longitude, date, "
                 "primary_type. Use $limit and $where to page.",
        "example": "https://data.cityofchicago.org/resource/ijzp-q8t2.json"
                   "?$limit=5000&$where=date>'2024-01-01'",
    },
    "nyc": {
        "name": "NYPD complaint data",
        "url": "https://data.cityofnewyork.us/resource/qgea-i56i.json",
        "coverage": "New York City",
        "granularity": "incident-level",
        "key_required": False,
        "notes": "Socrata. Columns: latitude, longitude, cmplnt_fr_dt, ofns_desc.",
    },
    "india_ncrb": {
        "name": "NCRB / data.gov.in",
        "url": "https://data.gov.in/",
        "coverage": "All India",
        "granularity": "AGGREGATE ONLY -- district/city totals per year",
        "key_required": True,
        "notes": "NO COORDINATES. Cannot produce a street-level risk surface. "
                 "Usable only as ward/district aggregates via "
                 "load_ward_aggregates, and only if you can obtain matching "
                 "boundary centroids. Check current availability yourself; "
                 "this is the outcome-B path in the module header.",
    },
    "bengaluru_police": {
        "name": "Bengaluru City Police",
        "url": "https://bcp.karnataka.gov.in/",
        "coverage": "Bengaluru",
        "granularity": "UNVERIFIED -- check yourself",
        "key_required": False,
        "notes": "Karnataka police have run public crime-mapping initiatives, "
                 "but machine-readable incident-level exports with coordinates "
                 "are not reliably published. VERIFY BEFORE PLANNING AROUND "
                 "IT. If only a dashboard exists with no data export, treat "
                 "this as outcome C and rely on model detections.",
    },
}


def print_sources() -> None:
    """Print the data-source guide."""
    print("Real crime data sources")
    print("=" * 74)
    for key, s in REFERENCE_SOURCES.items():
        flag = "" if s["key_required"] else "no key"
        print(f"\n{key}  —  {s['name']}  [{flag or 'key required'}]")
        print(f"  coverage    : {s['coverage']}")
        print(f"  granularity : {s['granularity']}")
        print(f"  url         : {s['url']}")
        print(f"  notes       : {s['notes']}")
