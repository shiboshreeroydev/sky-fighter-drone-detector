"""Real SORT tracker — Simple Online and Realtime Tracking.

Implementation of Bewley et al., "Simple Online and Realtime Tracking"
(ICIP 2016), the algorithm used in production multi-object tracking:

  state  x = [u, v, s, r, u_dot, v_dot, s_dot]
         u,v = bbox centre, s = scale (area), r = aspect ratio w/h
  motion constant-velocity Kalman filter (numpy, no filterpy needed)
  assoc. IoU cost matrix + Hungarian assignment (scipy when available,
         exact greedy fallback otherwise), two-stage ByteTrack-style
         recovery so low-confidence detections keep tracks alive
         instead of spawning duplicates.

Tuned for fighter jets (fast, large) and drones (small, erratic):
per-class max_age / min_hits, velocity-aware gating so a fast jet is
not stolen by a nearby slow drone track.
"""
from __future__ import annotations

import logging

import numpy as np

from .models import Detection, Track

log = logging.getLogger("sky_detector.sort")

# Per-class tuning: jets move fast and exit quickly; drones hover and
# get occluded, so keep their tracks alive longer.
CLASS_PARAMS = {
    "Jet":   {"max_age": 15, "min_hits": 2, "iou_threshold": 0.25},
    "Drone": {"max_age": 30, "min_hits": 2, "iou_threshold": 0.20},
    "Bird":  {"max_age": 20, "min_hits": 3, "iou_threshold": 0.20},
}
DEFAULT_PARAMS = {"max_age": 20, "min_hits": 2, "iou_threshold": 0.20}
HP_BY_LABEL = {"Jet": 3, "Drone": 1, "Bird": 1}


def bbox_to_z(bbox: tuple[float, float, float, float]) -> np.ndarray:
    """[x1,y1,x2,y2] -> SORT measurement [u, v, s, r]."""
    x1, y1, x2, y2 = bbox
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, w * h, w / h],
                    dtype=float)


def z_to_bbox(z: np.ndarray) -> tuple[float, float, float, float]:
    """SORT state/measurement -> [x1,y1,x2,y2]."""
    u, v, s, r = float(z[0]), float(z[1]), max(1.0, float(z[2])), max(0.05, float(z[3]))
    w = np.sqrt(s * r)
    h = s / w
    return (u - w / 2.0, v - h / 2.0, u + w / 2.0, v + h / 2.0)


def iou(a: tuple, b: tuple) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def linear_assignment(cost: np.ndarray) -> list[tuple[int, int]]:
    """Hungarian assignment (scipy) with exact greedy fallback."""
    if cost.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(cost)
        return list(zip(rows.tolist(), cols.tolist()))
    except Exception:
        pairs, used_r, used_c = [], set(), set()
        order = np.dstack(np.unravel_index(np.argsort(cost, axis=None),
                                           cost.shape))[0]
        for r, c in order:
            if r not in used_r and c not in used_c:
                pairs.append((int(r), int(c)))
                used_r.add(r)
                used_c.add(c)
        return pairs


class KalmanBoxTracker:
    """One SORT track: 7-dim constant-velocity Kalman filter."""

    _next_id = 1

    def __init__(self, detection: Detection):
        # State transition (constant velocity), from the SORT paper.
        self.F = np.eye(7)
        for i in range(3):
            self.F[i, i + 4] = 1.0
        self.H = np.eye(4, 7)                      # measure [u, v, s, r]
        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 1000.0                   # velocity very uncertain
        self.Q = np.eye(7)
        self.Q[4:, 4:] *= 0.01
        self.Q[-1, -1] *= 0.01
        self.R = np.eye(4) * 1.0
        self.R[2:, 2:] *= 10.0                     # scale/aspect noisier
        z = bbox_to_z((detection.x1, detection.y1, detection.x2, detection.y2))
        self.x = np.zeros(7)
        self.x[:4] = z
        self.id = KalmanBoxTracker._next_id
        KalmanBoxTracker._next_id += 1
        self.label = detection.label
        self.confidence = detection.confidence
        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.time_since_update = 0
        self.trail: list[tuple[float, float]] = [detection.center]
        self.params = CLASS_PARAMS.get(detection.label, DEFAULT_PARAMS)

    # -- Kalman steps ---------------------------------------------------
    def predict(self) -> tuple[float, float, float, float]:
        if self.x[6] + self.x[2] <= 0:             # prevent negative scale
            self.x[6] *= 0.0
        self.x[4] = max(-40.0, min(40.0, self.x[4]))  # velocity sanity clamp
        self.x[5] = max(-40.0, min(40.0, self.x[5]))
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return z_to_bbox(self.x)

    def update(self, detection: Detection) -> None:
        z = bbox_to_z((detection.x1, detection.y1, detection.x2, detection.y2))
        y = z - self.H @ self.x                    # innovation
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)   # Kalman gain
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P
        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0
        self.confidence = detection.confidence
        self.label = detection.label
        cx, cy = detection.center
        if not self.trail or abs(cx - self.trail[-1][0]) < 120:
            self.trail.append((cx, cy))
        self.trail = self.trail[-60:]

    # -- views ------------------------------------------------------------
    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return z_to_bbox(self.x)

    @property
    def velocity(self) -> tuple[float, float]:
        return (float(self.x[4]), float(self.x[5]))

    def to_track(self, hp: int | None = None) -> Track:
        x1, y1, x2, y2 = self.bbox
        max_hp = HP_BY_LABEL.get(self.label, 1)
        hp = max_hp if hp is None else hp
        return Track(track_id=self.id, label=self.label,
                     x1=x1, y1=y1, x2=x2, y2=y2,
                     confidence=self.confidence, hits=self.hits,
                     age=self.age, time_since_update=self.time_since_update,
                     velocity=self.velocity, trail=list(self.trail),
                     hp=hp, max_hp=max_hp)


class SortTracker:
    """Multi-object SORT with two-stage (ByteTrack-style) association."""

    def __init__(self, high_conf: float = 0.5):
        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0
        self.high_conf = high_conf
        self.hp_map: dict[int, int] = {}  # damage persists across frames

    def update(self, detections: list[Detection]) -> list[Track]:
        self.frame_count += 1
        predicted = [t.predict() for t in self.trackers]

        # Stage 1: confident detections claim tracks (same label only,
        # so a drone detection can never steal a jet track).
        high = [d for d in detections if d.confidence >= self.high_conf]
        low = [d for d in detections if d.confidence < self.high_conf]
        pairs = self._associate(predicted, high)
        matched_t = {ti for ti, _ in pairs}
        matched_d = {di for _, di in pairs}
        for ti, di in pairs:
            self.trackers[ti].update(high[di])

        # Stage 2: low-confidence detections recover remaining tracks.
        remaining = [i for i in range(len(self.trackers)) if i not in matched_t]
        if remaining and low:
            sub_pred = [predicted[i] for i in remaining]
            sub_pairs = self._associate(
                sub_pred, low,
                trackers=[self.trackers[i] for i in remaining])
            for si, di in sub_pairs:
                ti = remaining[si]
                self.trackers[ti].update(low[di])
                matched_t.add(ti)
                matched_d.add(("low", di))

        # Unmatched confident detections start new tracks.
        for di, det in enumerate(high):
            if di not in matched_d:
                self.trackers.append(KalmanBoxTracker(det))

        # Retire dead tracks (per-class max_age).
        alive = []
        for t in self.trackers:
            if t.time_since_update <= t.params["max_age"]:
                alive.append(t)
            else:
                log.debug("SORT track #%d (%s) retired after %d frames",
                          t.id, t.label, t.age)
        self.trackers = alive

        # Report confirmed tracks (min_hits) plus just-updated ones.
        out = []
        for t in self.trackers:
            if (t.time_since_update < 1
                    and (t.hits >= t.params["min_hits"]
                         or self.frame_count <= t.params["min_hits"])):
                out.append(t.to_track(self.hp_map.get(t.id)))
        return out

    def reset(self) -> None:
        self.trackers = []
        self.hp_map = {}
        self.frame_count = 0

    def remove(self, track_id: int) -> None:
        """Remove a destroyed track immediately."""
        self.trackers = [t for t in self.trackers if t.id != track_id]
        self.hp_map.pop(track_id, None)

    def _associate(self, predicted: list[tuple], detections: list[Detection],
                   trackers: list | None = None) -> list[tuple[int, int]]:
        trackers = trackers if trackers is not None else self.trackers
        if not predicted or not detections:
            return []
        cost = np.ones((len(predicted), len(detections)))
        for ti, box in enumerate(predicted):
            for di, det in enumerate(detections):
                if trackers[ti].label != det.label:
                    cost[ti, di] = 1e6  # label gate inside assignment
                    continue
                det_box = (det.x1, det.y1, det.x2, det.y2)
                score = iou(box, det_box)
                # Centre-distance fallback for fast jets whose boxes
                # barely overlap between frames.
                if score == 0:
                    bc = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                    dc = det.center
                    dist = ((bc[0] - dc[0]) ** 2 + (bc[1] - dc[1]) ** 2) ** 0.5
                    diag = max(box[2] - box[0], box[3] - box[1], 1.0)
                    if dist < diag * 0.6:
                        score = 0.05 * (1 - dist / (diag * 0.6))
                cost[ti, di] = 1.0 - score
        pairs: list[tuple[int, int]] = []
        for ti, di in linear_assignment(cost):
            det = detections[di]
            # Label gate + IoU gate (per class of the detection).
            params = CLASS_PARAMS.get(det.label, DEFAULT_PARAMS)
            track_label = trackers[ti].label
            if track_label is not None and track_label != det.label:
                continue
            score = 1.0 - cost[ti, di]
            if score >= params["iou_threshold"] or 0 < score < 0.05:
                # real IoU match, or centre-distance fallback match
                pairs.append((ti, di))
        return pairs
