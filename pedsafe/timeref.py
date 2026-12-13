"""
The reference time, "now".

Small module, but it earns its own file because "now" is a genuine input to
this system rather than an ambient fact. Three things depend on it:

  * the simulator generates the last N days ENDING at `now`;
  * the risk engine's time decay measures every detection's age FROM `now`;
  * the explanation says "17 hours ago" RELATIVE TO `now`.

Leaving that implicit means two runs of the same seeded command produce
different output, because the wall clock moved between them. The routes and
risk scores are identical -- the seed controls those -- but the timestamps and
the "N hours ago" phrasing drift, so a figure in a report cannot be regenerated
exactly.

Passing `--now` pins it and makes a run byte-for-byte reproducible. Omitting it
keeps the natural reading, which is what you want when demonstrating the system
live. Both are correct; the point is that the choice is visible.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

#: Human-readable help text, shared by every entry point that accepts --now.
NOW_HELP = (
    "pin the reference time (unix seconds, or ISO-8601 like "
    "2026-08-20T18:00:00Z). Makes a simulated run byte-for-byte "
    "reproducible -- worth doing for any figure that goes in the report. "
    "Omit for the real current time and a natural 'N hours ago' reading."
)


def parse_now(value: Optional[str]) -> Optional[float]:
    """Parse a --now argument into a unix timestamp.

    Accepts a unix timestamp ("1787189165") or an ISO-8601 string
    ("2026-08-20T18:00:00Z", "2026-08-20"). A naive datetime is read as UTC,
    because a timestamp whose timezone depends on the machine that ran the
    command is not reproducible either.

    Returns None for None, meaning "use the real current time".
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass

    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"Could not parse --now={value!r}. Expected unix seconds "
            f"(e.g. 1787189165) or ISO-8601 (e.g. 2026-08-20T18:00:00Z)."
        ) from exc

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def resolve_now(value: Optional[float] = None) -> float:
    """The reference timestamp, defaulting to the real current time."""
    return value if value is not None else datetime.now(timezone.utc).timestamp()


def add_now_argument(parser) -> None:
    """Attach a consistent --now option to an argparse parser."""
    parser.add_argument("--now", default=None, help=NOW_HELP)
