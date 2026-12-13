"""
Community reports (SQLite) and live-location share sessions (in memory).

Reports are crowd-sourced and UNVERIFIED. The app always shows them as such, with their age and how
many people confirmed or marked them resolved. They expire after 60 days without a new confirmation.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PEDSAFE_DATA_DIR", ROOT / "data" / "live"))
CATEGORIES = {
    "lighting": "Poor or no street lighting",
    "harassment": "Harassment / eve-teasing",
    "theft": "Chain or phone snatching / theft",
    "isolated": "Deserted, isolated stretch",
    "footpath": "Broken or no footpath",
    "dogs": "Aggressive stray dogs",
    "traffic": "Dangerous crossing / traffic",
    "other": "Other safety concern",
}
EXPIRY_S = 60 * 86400
_lock = threading.RLock()


def _db() -> sqlite3.Connection:
    DATA.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DATA / "reports.db", check_same_thread=False)
    c.execute("""CREATE TABLE IF NOT EXISTS reports(
        id INTEGER PRIMARY KEY AUTOINCREMENT, lat REAL, lng REAL, category TEXT, note TEXT,
        created REAL, last_seen REAL, confirms INTEGER DEFAULT 1, resolves INTEGER DEFAULT 0, author TEXT)""")
    c.execute("CREATE TABLE IF NOT EXISTS votes(report INTEGER, voter TEXT, kind TEXT, PRIMARY KEY(report, voter))")
    return c


def _hash(ip: str) -> str:
    return hashlib.sha256(("pedsafe" + ip).encode()).hexdigest()[:16]


def add_report(lat: float, lng: float, category: str, note: str, ip: str) -> dict:
    if category not in CATEGORIES:
        raise ValueError("unknown category")
    note = (note or "").strip()[:200]
    who = _hash(ip)
    now = time.time()
    with _lock:
        c = _db()
        n = c.execute("SELECT COUNT(*) FROM reports WHERE author=? AND created>?", (who, now - 3600)).fetchone()[0]
        if n >= 8:
            raise PermissionError("Too many reports in the last hour. Please try again later.")
        # same category within 30 m -> count as a confirmation instead of a duplicate pin
        for r in c.execute("SELECT id, lat, lng FROM reports WHERE category=? AND last_seen>?", (category, now - EXPIRY_S)):
            if abs(r[1] - lat) < 0.0003 and abs(r[2] - lng) < 0.0003:
                c.close()
                return vote(r[0], "confirm", ip)
        cur = c.execute("INSERT INTO reports(lat,lng,category,note,created,last_seen,author) VALUES(?,?,?,?,?,?,?)",
                        (lat, lng, category, note, now, now, who))
        c.execute("INSERT OR IGNORE INTO votes VALUES(?,?,?)", (cur.lastrowid, who, "confirm"))
        c.commit()
        rid = cur.lastrowid
        c.close()
    return get_report(rid)


def vote(rid: int, kind: str, ip: str) -> dict:
    if kind not in ("confirm", "resolve"):
        raise ValueError("kind must be confirm or resolve")
    who = _hash(ip)
    with _lock:
        c = _db()
        if c.execute("SELECT 1 FROM reports WHERE id=?", (rid,)).fetchone() is None:
            c.close()
            raise KeyError(rid)
        prev = c.execute("SELECT kind FROM votes WHERE report=? AND voter=?", (rid, who)).fetchone()
        if prev is None or prev[0] != kind:
            if prev is not None:
                col = "confirms" if prev[0] == "confirm" else "resolves"
                c.execute(f"UPDATE reports SET {col}=MAX(0,{col}-1) WHERE id=?", (rid,))
            col = "confirms" if kind == "confirm" else "resolves"
            c.execute(f"UPDATE reports SET {col}={col}+1 WHERE id=?", (rid,))
            if kind == "confirm":
                c.execute("UPDATE reports SET last_seen=? WHERE id=?", (time.time(), rid))
            c.execute("INSERT OR REPLACE INTO votes VALUES(?,?,?)", (rid, who, kind))
            c.commit()
        c.close()
    return get_report(rid)


def _row(r) -> dict:
    return {"id": r[0], "lat": r[1], "lng": r[2], "category": r[3], "label": CATEGORIES.get(r[3], r[3]),
            "note": r[4], "created": r[5], "last_seen": r[6], "confirms": r[7], "resolves": r[8],
            "verified": False}


def get_report(rid: int) -> dict:
    c = _db()
    r = c.execute("SELECT id,lat,lng,category,note,created,last_seen,confirms,resolves FROM reports WHERE id=?", (rid,)).fetchone()
    c.close()
    if r is None:
        raise KeyError(rid)
    return _row(r)


def active_reports(s: float, w: float, n: float, e: float) -> List[dict]:
    c = _db()
    rows = c.execute("""SELECT id,lat,lng,category,note,created,last_seen,confirms,resolves FROM reports
                        WHERE lat BETWEEN ? AND ? AND lng BETWEEN ? AND ? AND last_seen > ? AND resolves < confirms + 1
                        ORDER BY last_seen DESC LIMIT 500""", (s, n, w, e, time.time() - EXPIRY_S)).fetchall()
    c.close()
    return [_row(r) for r in rows]


# ---------------------------------------------------------------------------------------- live sharing
SHARE_TTL_S = 8 * 3600
_shares: Dict[str, dict] = {}


def new_share(name: str) -> dict:
    sid = secrets.token_urlsafe(6)
    tok = secrets.token_urlsafe(16)
    with _lock:
        _gc()
        _shares[sid] = {"token": tok, "name": (name or "Your contact")[:40], "created": time.time(),
                        "trail": [], "status": "walking", "dest": None, "updated": time.time()}
    return {"id": sid, "token": tok}


def update_share(sid: str, token: str, lat: float, lng: float, acc: float, status: str,
                 dest: Optional[dict] = None) -> dict:
    with _lock:
        s = _shares.get(sid)
        if not s or not secrets.compare_digest(s["token"], token):
            raise PermissionError("unknown share or wrong token")
        s["trail"].append([round(lat, 6), round(lng, 6), round(acc or 0), time.time()])
        s["trail"] = s["trail"][-300:]
        s["status"] = status if status in ("walking", "arrived", "sos", "stopped") else "walking"
        if dest:
            s["dest"] = {"lat": float(dest["lat"]), "lng": float(dest["lng"]), "name": str(dest.get("name", ""))[:80]}
        s["updated"] = time.time()
        return {"ok": True}


def read_share(sid: str) -> dict:
    s = _shares.get(sid)
    if not s or time.time() - s["created"] > SHARE_TTL_S:
        raise KeyError(sid)
    return {k: v for k, v in s.items() if k != "token"} | {"now": time.time()}


def _gc():
    now = time.time()
    for k in [k for k, v in _shares.items() if now - v["created"] > SHARE_TTL_S]:
        del _shares[k]
