"""SQLite persistence: cached candles and an append-only signal log.

Signals are never updated in place. A signal row is written once; everything that
happens to it afterwards is appended to ``signal_events``. That is what prevents
silent repainting of historical predictions.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "quantlab.sqlite3"
_lock = threading.RLock()
_conn: Optional[sqlite3.Connection] = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
    source TEXT NOT NULL, symbol TEXT NOT NULL, tf TEXT NOT NULL, ts INTEGER NOT NULL,
    open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL, volume REAL NOT NULL,
    PRIMARY KEY (source, symbol, tf, ts)
);
CREATE TABLE IF NOT EXISTS fetch_log (
    source TEXT, symbol TEXT, tf TEXT, fetched_at INTEGER, rows INTEGER, note TEXT
);
CREATE TABLE IF NOT EXISTS signals (
    id TEXT PRIMARY KEY, created_at INTEGER NOT NULL, source TEXT, symbol TEXT, tf TEXT,
    direction TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS signal_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, signal_id TEXT NOT NULL, ts INTEGER NOT NULL,
    status TEXT NOT NULL, note TEXT
);
"""


def db(path: Optional[Path] = None) -> sqlite3.Connection:
    global _conn
    with _lock:
        if _conn is None:
            p = path or DB_PATH
            p.parent.mkdir(parents=True, exist_ok=True)
            _conn = sqlite3.connect(str(p), check_same_thread=False)
            _conn.row_factory = sqlite3.Row
            _conn.executescript(SCHEMA)
            _conn.commit()
        return _conn


def reset_for_tests(path: str) -> None:
    global _conn
    with _lock:
        if _conn is not None:
            _conn.close()
            _conn = None
        db(Path(path))


# ----------------------------------------------------------------- candles
def upsert_candles(source: str, symbol: str, tf: str, df: pd.DataFrame, note: str = "") -> None:
    if df.empty:
        return
    rows = [
        (source, symbol, tf, int(ts.timestamp()), float(r.open), float(r.high), float(r.low),
         float(r.close), float(r.volume))
        for ts, r in df.iterrows()
    ]
    with _lock:
        c = db()
        c.executemany(
            "INSERT OR REPLACE INTO candles VALUES (?,?,?,?,?,?,?,?,?)", rows
        )
        c.execute(
            "INSERT INTO fetch_log VALUES (?,?,?,?,?,?)",
            (source, symbol, tf, int(pd.Timestamp.now(tz="UTC").timestamp()), len(rows), note),
        )
        c.commit()


def load_candles(source: str, symbol: str, tf: str) -> pd.DataFrame:
    with _lock:
        cur = db().execute(
            "SELECT ts, open, high, low, close, volume FROM candles "
            "WHERE source=? AND symbol=? AND tf=? ORDER BY ts",
            (source, symbol, tf),
        )
        rows = cur.fetchall()
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame([tuple(r) for r in rows], columns=["ts", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.pop("ts"), unit="s", utc=True)
    return df


# ----------------------------------------------------------------- signals
def signal_exists(signal_id: str) -> bool:
    with _lock:
        return db().execute("SELECT 1 FROM signals WHERE id=?", (signal_id,)).fetchone() is not None


def get_signal(signal_id: str) -> Optional[dict[str, Any]]:
    with _lock:
        r = db().execute("SELECT * FROM signals WHERE id=?", (signal_id,)).fetchone()
    if r is None:
        return None
    d = dict(r)
    d["payload"] = json.loads(d["payload"])
    return d


def insert_signal(signal_id: str, created_at: int, source: str, symbol: str, tf: str,
                  direction: str, payload: dict[str, Any]) -> bool:
    """Insert once. Returns False (and changes nothing) if the id already exists."""
    with _lock:
        c = db()
        if signal_exists(signal_id):
            return False
        c.execute(
            "INSERT INTO signals (id, created_at, source, symbol, tf, direction, payload) VALUES (?,?,?,?,?,?,?)",
            (signal_id, created_at, source, symbol, tf, direction, json.dumps(payload)),
        )
        c.execute(
            "INSERT INTO signal_events (signal_id, ts, status, note) VALUES (?,?,?,?)",
            (signal_id, created_at, "NO_TRADE" if direction == "NO TRADE" else "PENDING", "signal created"),
        )
        c.commit()
        return True


def add_event(signal_id: str, ts: int, status: str, note: str = "") -> None:
    with _lock:
        c = db()
        c.execute(
            "INSERT INTO signal_events (signal_id, ts, status, note) VALUES (?,?,?,?)",
            (signal_id, ts, status, note),
        )
        c.commit()


def list_signals(limit: int = 200) -> list[dict[str, Any]]:
    with _lock:
        rows = db().execute(
            "SELECT * FROM signals ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d["payload"])
            ev = db().execute(
                "SELECT ts, status, note FROM signal_events WHERE signal_id=? ORDER BY id", (d["id"],)
            ).fetchall()
            d["events"] = [dict(e) for e in ev]
            d["status"] = d["events"][-1]["status"] if d["events"] else "PENDING"
            out.append(d)
    return out
