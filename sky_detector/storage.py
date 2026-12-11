"""SQLite audit database: every event and periodic track snapshots.

Real deployments need a queryable history, not just a log file:
    SELECT label, COUNT(*) FROM track_snapshots GROUP BY label;
    SELECT * FROM events WHERE kind='ALERT' ORDER BY ts DESC;
"""
from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path

log = logging.getLogger("sky_detector.storage")

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    message TEXT NOT NULL,
    track_id INTEGER
);
CREATE TABLE IF NOT EXISTS track_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    track_id INTEGER NOT NULL,
    label TEXT NOT NULL,
    x REAL, y REAL, confidence REAL,
    hp INTEGER, threat TEXT, speed_kmh REAL, heading_deg REAL
);
CREATE INDEX IF NOT EXISTS idx_events_kind_ts ON events(kind, ts);
CREATE INDEX IF NOT EXISTS idx_snap_label_ts ON track_snapshots(label, ts);
"""


class EventDatabase:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()
        log.info("Audit database ready: %s", self.path)

    def log_event(self, kind: str, message: str, track_id=None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events(ts, kind, message, track_id) VALUES(?,?,?,?)",
                (time.time(), kind, message, track_id))
            self._conn.commit()

    def log_tracks(self, tracks, speed_kmh_fn=None) -> None:
        if not tracks:
            return
        now = time.time()
        rows = []
        for t in tracks:
            kmh = speed_kmh_fn(t) if speed_kmh_fn else None
            rows.append((now, t.track_id, t.label, t.center[0], t.center[1],
                         t.confidence, t.hp, t.threat, kmh, t.heading_deg))
        with self._lock:
            self._conn.executemany(
                "INSERT INTO track_snapshots(ts, track_id, label, x, y,"
                " confidence, hp, threat, speed_kmh, heading_deg)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)", rows)
            self._conn.commit()

    def summary(self) -> dict:
        with self._lock:
            events = self._conn.execute(
                "SELECT kind, COUNT(*) FROM events GROUP BY kind").fetchall()
            labels = self._conn.execute(
                "SELECT label, COUNT(DISTINCT track_id) FROM track_snapshots"
                " GROUP BY label").fetchall()
            total_snaps = self._conn.execute(
                "SELECT COUNT(*) FROM track_snapshots").fetchone()[0]
        return {"events_by_kind": dict(events),
                "unique_tracks_by_label": dict(labels),
                "track_snapshots": total_snaps,
                "database": str(self.path)}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
