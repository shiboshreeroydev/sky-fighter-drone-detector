"""Surveillance engine v2: tracking, lock, weapons, alerts, analytics.

Weapons
-------
- GUN     : instant tracer, 1 damage (Jet has 3 HP, Drone 1 HP)
- MISSILE : homing missile with proportional steering, 2 damage,
            proximity fuse, smoke trail; jets may deploy flares
- EMP     : anti-drone pulse — destroys every drone in range,
            long cooldown, half score

Plus: danger-zone alerts, auto-lock highest threat, heatmap analytics,
session report (JSON/HTML), CSV event export.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import random
import time
from pathlib import Path

from .models import Detection, Event, Track
from .sort_tracker import SortTracker

log = logging.getLogger("sky_detector.engine")

SCORE_VALUES = {"Jet": 300, "Drone": 150}
WEAPONS = ("gun", "missile", "emp")


class SurveillanceEngine:
    def __init__(self, frame_width: int = 960, frame_height: int = 540,
                 max_ammo: int = 24, seed: int = 11,
                 pixels_per_meter: float = 2.0, zones: list | None = None,
                 counting_line: dict | None = None, database=None,
                 alert_manager=None):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.tracker = SortTracker()
        self.tracks: list[Track] = []
        self.locked_id: int | None = None
        self.events: list[Event] = []
        self.score = 0
        self.shots = 0
        self.hits = 0
        self.kills = {"Jet": 0, "Drone": 0}
        self.max_ammo = max_ammo
        self.ammo = max_ammo
        self.missiles_left = 8
        self.weapon = "missile"
        self._cooldown_until = 0.0
        self._emp_ready_at = 0.0
        self._known_ids: set[int] = set()
        self._alerted_ids: set[int] = set()
        self.explosions: list[dict] = []
        self.tracers: list[dict] = []
        self.missiles: list[dict] = []
        self.emp_rings: list[dict] = []
        self.flares: list[dict] = []
        self.heatmap = [[0] * 12 for _ in range(7)]
        self.peak_tracks = 0
        self.total_detected = 0
        self.session_start = time.time()
        self.last_alert: str | None = None
        self.last_alert_at = 0.0
        self._rng = random.Random(seed)
        self._frame_no = 0
        # --- v3 real-world systems ---
        self.pixels_per_meter = max(0.01, float(pixels_per_meter))
        self.zones = zones or []  # [{name, polygon:[[x,y],...]}]
        self.counting_line = counting_line  # {x: int} vertical or {y: int}
        self.database = database
        self.alert_manager = alert_manager
        self.crossing_counts = {"in": {}, "out": {}}
        self._prev_centers: dict[int, tuple[float, float]] = {}
        self._zone_inside: set[tuple[int, str]] = set()
        self._fps = 0.0
        self._last_process_at = 0.0
        self.latest_jpeg: bytes | None = None  # for MJPEG stream
        self._db_snapshot_counter = 0

    # ------------------------------------------------------------------ log
    def _emit(self, kind: str, message: str, track: Track | None = None) -> Event:
        event = Event(kind, message,
                      track_id=track.track_id if track else None,
                      label=track.label if track else None)
        self.events.append(event)
        self.events = self.events[-800:]
        log.info("%s: %s", kind, message)
        if kind == "ALERT":
            self.last_alert = message
            self.last_alert_at = time.time()
        if self.database is not None:
            try:
                self.database.log_event(kind, message, event.track_id)
            except Exception:
                log.exception("database event write failed")
        if self.alert_manager is not None:
            self.alert_manager.notify(kind, message, event.track_id)
        return event

    # -------------------------------------------------------------- tracking
    def process(self, detections: list[Detection], dt: float = 1 / 30) -> list[Track]:
        self._frame_no += 1
        now_ts = time.time()
        if self._last_process_at:
            inst = 1.0 / max(1e-6, now_ts - self._last_process_at)
            self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
        self._last_process_at = now_ts
        self.tracks = self.tracker.update(detections)
        self._check_zones_and_crossings()
        if self.database is not None:
            self._db_snapshot_counter += 1
            if self._db_snapshot_counter % 30 == 0:  # ~1 snapshot/sec
                try:
                    self.database.log_tracks(self.tracks, self.speed_kmh)
                except Exception:
                    log.exception("database snapshot failed")
        self.peak_tracks = max(self.peak_tracks, len(self.tracks))
        current_ids = {t.track_id for t in self.tracks}
        cx, cy = self.frame_width / 2, self.frame_height / 2
        for track in self.tracks:
            if track.track_id not in self._known_ids:
                self.total_detected += 1
                self._emit("DETECTED",
                           f"{track.label} #{track.track_id} entered airspace "
                           f"(conf {track.confidence:.0%}, HP {track.hp}, "
                           f"threat {track.threat})", track)
                if track.threat == "HIGH":
                    self._emit("ALERT",
                               f"HIGH threat {track.label} #{track.track_id} inbound!",
                               track)
            # Danger zone: object closing on the centre of the frame.
            dist = math.hypot(track.center[0] - cx, track.center[1] - cy)
            if dist < 180 and track.track_id not in self._alerted_ids:
                self._alerted_ids.add(track.track_id)
                self._emit("ALERT",
                           f"{track.label} #{track.track_id} entered the danger zone!",
                           track)
            gx = min(11, max(0, int(track.center[0] / self.frame_width * 12)))
            gy = min(6, max(0, int(track.center[1] / self.frame_height * 7)))
            self.heatmap[gy][gx] += 1
        for gone_id in self._known_ids - current_ids:
            if gone_id == self.locked_id:
                self.locked_id = None
                self._emit("LOCK LOST", f"Target #{gone_id} left the tracked area")
        self._known_ids = current_ids
        self._update_missiles(dt)
        now = time.time()
        self.explosions = [e for e in self.explosions if now - e["born"] < 0.9]
        self.tracers = [t for t in self.tracers if now - t["born"] < 0.35]
        self.emp_rings = [r for r in self.emp_rings if now - r["born"] < 1.0]
        self.flares = [f for f in self.flares if now - f["born"] < 1.2]
        return self.tracks

    # --------------------------------------------------------------- locking
    def lock(self, track_id: int) -> Track | None:
        for track in self.tracks:
            if track.track_id == track_id:
                self.locked_id = track_id
                self._emit("LOCKED", f"Target lock on {track.label} #{track_id} "
                                     f"(HP {track.hp}/{track.max_hp})", track)
                return track
        return None

    def lock_nearest_to_center(self) -> Track | None:
        if not self.tracks:
            return None
        cx, cy = self.frame_width / 2, self.frame_height / 2
        nearest = min(self.tracks,
                      key=lambda t: (t.center[0] - cx) ** 2 + (t.center[1] - cy) ** 2)
        return self.lock(nearest.track_id)

    def lock_highest_threat(self) -> Track | None:
        if not self.tracks:
            return None
        rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
        best = max(self.tracks,
                   key=lambda t: (rank[t.threat], t.confidence, t.speed))
        if best.track_id != self.locked_id:
            return self.lock(best.track_id)
        return best

    @property
    def locked_track(self) -> Track | None:
        for track in self.tracks:
            if track.track_id == self.locked_id:
                return track
        return None

    # ---------------------------------------------------------------- damage
    def _damage(self, target: Track, damage: int, weapon: str,
                score_factor: float = 1.0) -> Event:
        target.hp -= damage
        if hasattr(self.tracker, 'hp_map'):
            self.tracker.hp_map[target.track_id] = target.hp
        tx, ty = target.center
        self.explosions.append({"x": tx, "y": ty, "born": time.time(),
                                "label": target.label})
        if target.hp > 0:
            return self._emit("HIT",
                              f"{weapon} hit {target.label} #{target.track_id} "
                              f"(HP {target.hp}/{target.max_hp} left)", target)
        gained = int(SCORE_VALUES.get(target.label, 100) * score_factor)
        self.score += gained
        self.kills[target.label] = self.kills.get(target.label, 0) + 1
        event = self._emit("DESTROYED",
                           f"{target.label} #{target.track_id} destroyed by {weapon} "
                           f"(+{gained} pts, score {self.score})", target)
        target.destroyed = True
        self.tracker.remove(target.track_id)
        self.tracks = [t for t in self.tracks if t.track_id != target.track_id]
        self._known_ids.discard(target.track_id)
        if self.locked_id == target.track_id:
            self.locked_id = None
        return event

    # ---------------------------------------------------------------- firing
    def set_weapon(self, weapon: str) -> None:
        if weapon in WEAPONS:
            self.weapon = weapon
            self._emit("WEAPON", f"Weapon selected: {weapon.upper()}")

    def fire(self) -> Event:
        if self.weapon == "emp":
            return self.fire_emp()
        if self.weapon == "missile":
            return self.fire_missile()
        return self.fire_gun()

    def fire_gun(self) -> Event:
        now = time.time()
        if now < self._cooldown_until:
            return self._emit("FIRE", "Gun cooling down...")
        if self.ammo <= 0:
            return self._emit("FIRE", "Out of ammo — press R / Reload")
        target = self.locked_track or self.lock_nearest_to_center()
        self._cooldown_until = now + 0.35
        self.ammo -= 1
        self.shots += 1
        origin = (self.frame_width / 2, self.frame_height)
        if target is None:
            self.tracers.append({"x1": origin[0], "y1": origin[1],
                                 "x2": origin[0], "y2": 40, "born": now, "hit": False})
            return self._emit("FIRE", "Gun fired — no target in airspace (miss)")
        tx, ty = target.center
        self.tracers.append({"x1": origin[0], "y1": origin[1],
                             "x2": tx, "y2": ty, "born": now, "hit": True})
        self.hits += 1
        return self._damage(target, 1, "gun")

    def fire_missile(self) -> Event:
        now = time.time()
        if now < self._cooldown_until:
            return self._emit("FIRE", "Launcher cycling...")
        if self.missiles_left <= 0:
            return self._emit("FIRE", "No missiles left — press R / Reload")
        target = self.locked_track or self.lock_highest_threat()
        if target is None:
            return self._emit("FIRE", "Missile not launched — no target locked")
        self._cooldown_until = now + 0.8
        self.missiles_left -= 1
        self.shots += 1
        self.missiles.append({
            "x": self.frame_width / 2, "y": self.frame_height - 6,
            "vx": 0.0, "vy": -7.0, "target_id": target.track_id,
            "born": now, "born_frame": self._frame_no, "trail": [],
        })
        return self._emit("MISSILE",
                          f"Homing missile launched at {target.label} "
                          f"#{target.track_id} ({self.missiles_left} left)", target)

    def _update_missiles(self, dt: float) -> None:
        now = time.time()
        alive: list[dict] = []
        for missile in self.missiles:
            target = next((t for t in self.tracks
                           if t.track_id == missile["target_id"]), None)
            if target is None or self._frame_no - missile.get("born_frame", 0) > 240:
                self.explosions.append({"x": missile["x"], "y": missile["y"],
                                        "born": now, "label": "Missile"})
                self._emit("MISSILE", "Missile lost its target and self-destructed")
                continue
            # Jets may deploy flares to decoy the missile.
            if target.label == "Jet" and self._rng.random() < 0.012:
                self.flares.append({"x": target.center[0], "y": target.center[1] + 18,
                                    "born": now})
                self._emit("FLARES",
                           f"Jet #{target.track_id} deployed flares!", target)
                missile["vx"] += self._rng.uniform(-5, 5)
                missile["vy"] += self._rng.uniform(-2, 3)
            # Proportional steering toward predicted target position.
            tx = target.center[0] + target.velocity[0] * 6
            ty = target.center[1] + target.velocity[1] * 6
            dx, dy = tx - missile["x"], ty - missile["y"]
            dist = math.hypot(dx, dy) or 1.0
            speed = 15.0
            desired_vx, desired_vy = dx / dist * speed, dy / dist * speed
            turn = 0.22  # limited turn rate = realistic homing arc
            missile["vx"] += (desired_vx - missile["vx"]) * turn
            missile["vy"] += (desired_vy - missile["vy"]) * turn
            missile["trail"].append((missile["x"], missile["y"]))
            missile["trail"] = missile["trail"][-26:]
            missile["x"] += missile["vx"]
            missile["y"] += missile["vy"]
            if dist < 38:  # proximity fuse
                self.hits += 1
                self._damage(target, 2, "missile")
                continue
            alive.append(missile)
        self.missiles = alive

    def fire_emp(self) -> Event:
        now = time.time()
        if now < self._emp_ready_at:
            wait = self._emp_ready_at - now
            return self._emit("EMP", f"EMP recharging ({wait:.0f}s)...")
        self._emp_ready_at = now + 8.0
        self.shots += 1
        cx, cy = self.frame_width / 2, self.frame_height / 2
        self.emp_rings.append({"x": cx, "y": cy, "born": now})
        drones = [t for t in list(self.tracks) if t.label == "Drone"]
        if not drones:
            return self._emit("EMP", "EMP pulse fired — no drones in range")
        for drone in drones:
            self.hits += 1
            self._damage(drone, 99, "EMP", score_factor=0.5)
        return self._emit("EMP", f"EMP pulse disabled {len(drones)} drone(s)!")

    @property
    def emp_ready_in(self) -> float:
        return max(0.0, self._emp_ready_at - time.time())

    def reload(self) -> Event:
        self.ammo = self.max_ammo
        self.missiles_left = 8
        return self._emit("RELOAD",
                          f"Reloaded: {self.ammo} gun rounds, "
                          f"{self.missiles_left} missiles")

    # ----------------------------------------------------------------- stats
    @property
    def accuracy(self) -> float:
        return (self.hits / self.shots) if self.shots else 0.0

    # ------------------------------------------------------- v3 real-world
    def speed_kmh(self, track: Track) -> float:
        """Calibrated ground speed px/frame -> km/h via pixels_per_meter
        (assumes ~30 fps; calibrate for your camera)."""
        return track.speed / self.pixels_per_meter * 30 * 3.6

    @staticmethod
    def _point_in_polygon(x: float, y: float, polygon: list) -> bool:
        inside = False
        n = len(polygon)
        for i in range(n):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % n]
            if (y1 > y) != (y2 > y):
                if x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                    inside = not inside
        return inside

    def _check_zones_and_crossings(self) -> None:
        live_ids = set()
        for track in self.tracks:
            live_ids.add(track.track_id)
            cx, cy = track.center
            for zone in self.zones:
                name = zone.get("name", "Zone")
                key = (track.track_id, name)
                inside = self._point_in_polygon(cx, cy, zone.get("polygon", []))
                if inside and key not in self._zone_inside:
                    self._zone_inside.add(key)
                    self._emit("ALERT",
                               f"{track.label} #{track.track_id} entered "
                               f"restricted zone '{name}'!", track)
                elif not inside:
                    self._zone_inside.discard(key)
            if self.counting_line:
                prev = self._prev_centers.get(track.track_id)
                if prev is not None:
                    direction = None
                    if "x" in self.counting_line:
                        lx = self.counting_line["x"]
                        if prev[0] < lx <= cx:
                            direction = "in"
                        elif prev[0] > lx >= cx:
                            direction = "out"
                    elif "y" in self.counting_line:
                        ly = self.counting_line["y"]
                        if prev[1] < ly <= cy:
                            direction = "in"
                        elif prev[1] > ly >= cy:
                            direction = "out"
                    if direction:
                        bucket = self.crossing_counts[direction]
                        bucket[track.label] = bucket.get(track.label, 0) + 1
                        self._emit("COUNT",
                                   f"{track.label} #{track.track_id} crossed "
                                   f"counting line ({direction})", track)
            self._prev_centers[track.track_id] = (cx, cy)
        self._prev_centers = {k: v for k, v in self._prev_centers.items()
                              if k in live_ids}
        self._zone_inside = {k for k in self._zone_inside if k[0] in live_ids}


    def stats(self) -> dict:
        jets = sum(1 for t in self.tracks if t.label == "Jet")
        drones = sum(1 for t in self.tracks if t.label == "Drone")
        return {
            "tracks": len(self.tracks), "jets": jets, "drones": drones,
            "score": self.score, "shots": self.shots, "hits": self.hits,
            "accuracy": self.accuracy, "ammo": self.ammo,
            "missiles_left": self.missiles_left, "weapon": self.weapon,
            "locked_id": self.locked_id, "kills": dict(self.kills),
            "peak_tracks": self.peak_tracks,
            "total_detected": self.total_detected,
            "emp_ready_in": round(self.emp_ready_in, 1),
            "session_seconds": round(time.time() - self.session_start, 1),
            "fps": round(self._fps, 1),
            "crossing_counts": self.crossing_counts,
            "zones": [z.get("name", "Zone") for z in self.zones],
        }

    def report(self) -> dict:
        stats = self.stats()
        stats["heatmap"] = self.heatmap
        stats["events"] = [
            {"time": time.strftime("%H:%M:%S", time.localtime(e.timestamp)),
             "kind": e.kind, "track_id": e.track_id, "label": e.label,
             "message": e.message}
            for e in self.events
        ]
        return stats

    def export_report(self, directory: str | Path) -> tuple[Path, Path]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        json_path = directory / f"session_report_{stamp}.json"
        html_path = directory / f"session_report_{stamp}.html"
        report = self.report()
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        rows = "".join(
            f"<tr><td>{e['time']}</td><td>{e['kind']}</td><td>{e['message']}</td></tr>"
            for e in report["events"])
        html_path.write_text(
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<title>Sky Surveillance Session Report</title>"
            "<style>body{font-family:system-ui;background:#0b1220;color:#e2e8f0;"
            "padding:24px}table{border-collapse:collapse;width:100%}"
            "td,th{border:1px solid #334155;padding:6px 10px;text-align:left}"
            "h1{color:#7dd3fc}.stat{display:inline-block;margin:8px 16px 8px 0;"
            "font-size:18px}</style></head><body>"
            "<h1>🛩 Sky Surveillance Session Report</h1>"
            f"<div class='stat'>Score <b>{report['score']}</b></div>"
            f"<div class='stat'>Kills <b>{report['kills']}</b></div>"
            f"<div class='stat'>Accuracy <b>{report['accuracy']:.0%}</b></div>"
            f"<div class='stat'>Detected <b>{report['total_detected']}</b></div>"
            f"<div class='stat'>Peak tracks <b>{report['peak_tracks']}</b></div>"
            f"<div class='stat'>Duration <b>{report['session_seconds']}s</b></div>"
            f"<table><tr><th>Time</th><th>Kind</th><th>Event</th></tr>{rows}</table>"
            "</body></html>",
            encoding="utf-8")
        self._emit("EXPORT", f"Session report exported: {html_path.name}")
        return json_path, html_path

    def export_events_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "kind", "track_id", "label", "message"])
            for e in self.events:
                writer.writerow([
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e.timestamp)),
                    e.kind, e.track_id or "", e.label or "", e.message,
                ])
        self._emit("EXPORT", f"Event log exported to {path}")
        return path

    def reset(self) -> None:
        self.tracker.reset()
        self.tracks = []
        self.locked_id = None
        self.score = self.shots = self.hits = 0
        self.kills = {"Jet": 0, "Drone": 0}
        self.ammo = self.max_ammo
        self.missiles_left = 8
        self._known_ids.clear()
        self._alerted_ids.clear()
        self.explosions.clear()
        self.tracers.clear()
        self.missiles.clear()
        self.emp_rings.clear()
        self.flares.clear()
        self.heatmap = [[0] * 12 for _ in range(7)]
        self.peak_tracks = 0
        self.total_detected = 0
        self.session_start = time.time()
        self._emit("RESET", "Surveillance session reset")
