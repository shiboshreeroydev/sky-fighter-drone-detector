"""SORT (Simple Online and Realtime Tracking) implementation.

Each track carries a constant-velocity Kalman filter over
[cx, cy, w, h, vx, vy, vw, vh]. Detections are associated to predicted
tracks by IoU using a greedy assignment (highest IoU first), which is
more than fast enough for the handful of sky objects in a frame and
avoids a scipy dependency.
"""
from __future__ import annotations

import numpy as np

from .models import Detection, Track


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


class KalmanBox:
    """Constant-velocity Kalman filter for one bounding box."""

    def __init__(self, det: Detection):
        cx, cy = det.center
        self.x = np.array([cx, cy, det.width, det.height, 0, 0, 0, 0], dtype=float)
        self.P = np.eye(8) * 10.0
        self.P[4:, 4:] *= 100.0  # velocity starts very uncertain
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8))
        self.H[:4, :4] = np.eye(4)
        self.Q = np.eye(8) * 0.05
        self.Q[4:, 4:] *= 0.2
        self.R = np.eye(4) * 4.0

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])

    def update(self, det: Detection) -> None:
        cx, cy = det.center
        z = np.array([cx, cy, det.width, det.height], dtype=float)
        y = z - self.H @ self.x
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.P = (np.eye(8) - k @ self.H) @ self.P

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        cx, cy, w, h = self.x[:4]
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    @property
    def velocity(self) -> tuple[float, float]:
        return (float(self.x[4]), float(self.x[5]))


class _TrackState:
    __slots__ = ("track", "kf", "label_votes")

    def __init__(self, track: Track, kf: KalmanBox):
        self.track = track
        self.kf = kf
        self.label_votes: dict[str, int] = {track.label: 1}


class SortTracker:
    """Multi-object tracker: feed detections per frame, get stable tracks."""

    def __init__(self, max_age: int = 30, min_hits: int = 2, iou_threshold: float = 0.2):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self._states: list[_TrackState] = []
        self._next_id = 1
        self.frame_count = 0

    def update(self, detections: list[Detection]) -> list[Track]:
        self.frame_count += 1

        # 1) Predict every existing track forward.
        for st in self._states:
            st.kf.predict()
            st.track.age += 1
            st.track.time_since_update += 1

        # 2) Associate detections to tracks by IoU (greedy, best first).
        pairs: list[tuple[float, int, int]] = []
        for ti, st in enumerate(self._states):
            for di, det in enumerate(detections):
                score = iou(st.kf.bbox, (det.x1, det.y1, det.x2, det.y2))
                if score >= self.iou_threshold:
                    pairs.append((score, ti, di))
        # Two-stage association (ByteTrack-style): confident detections
        # claim tracks first, then low-confidence ones recover the rest
        # instead of spawning duplicate tracks.
        pairs.sort(key=lambda p: (detections[p[2]].confidence >= 0.5, p[0]),
                   reverse=True)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _score, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            self._apply_detection(self._states[ti], detections[di])

        # 3) Unmatched detections start new tracks.
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            hp = 3 if det.label == "Jet" else 1
            track = Track(
                track_id=self._next_id,
                label=det.label,
                x1=det.x1, y1=det.y1, x2=det.x2, y2=det.y2,
                confidence=det.confidence, hp=hp, max_hp=hp,
            )
            self._next_id += 1
            self._states.append(_TrackState(track, KalmanBox(det)))

        # 4) Drop stale / destroyed tracks.
        self._states = [
            st for st in self._states
            if st.track.time_since_update <= self.max_age and not st.track.destroyed
        ]

        # 5) Publish confirmed tracks with predicted boxes + trails.
        visible: list[Track] = []
        for st in self._states:
            t = st.track
            t.x1, t.y1, t.x2, t.y2 = st.kf.bbox
            t.velocity = st.kf.velocity
            if t.time_since_update == 0:
                if t.trail:
                    dx = t.center[0] - t.trail[-1][0]
                    dy = t.center[1] - t.trail[-1][1]
                    if dx * dx + dy * dy > 80 * 80:
                        t.trail.clear()  # teleport/respawn: don't draw a streak
                t.trail.append(t.center)
                t.trail = t.trail[-40:]
            if t.hits >= self.min_hits or self.frame_count <= self.min_hits:
                visible.append(t)
        return visible

    def _apply_detection(self, st: _TrackState, det: Detection) -> None:
        st.kf.update(det)
        t = st.track
        t.hits += 1
        t.time_since_update = 0
        # Exponential moving average keeps confidence stable.
        t.confidence = 0.7 * t.confidence + 0.3 * det.confidence
        st.label_votes[det.label] = st.label_votes.get(det.label, 0) + 1
        t.label = max(st.label_votes, key=st.label_votes.get)

    def remove(self, track_id: int) -> bool:
        before = len(self._states)
        self._states = [st for st in self._states if st.track.track_id != track_id]
        return len(self._states) != before

    def reset(self) -> None:
        self._states.clear()
        self._next_id = 1
        self.frame_count = 0
