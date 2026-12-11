#!/usr/bin/env python3
"""Benchmark the SORT tracker honestly: MOTA, ID switches, fragmentation
on synthetic ground-truth sequences with detector noise (misses,
false alarms, jitter, occlusions). Run before/after any tuning change
so 'more accurate' is a number, not a claim.

    python tools/evaluate.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sky_detector.models import Detection
from sky_detector.sort_tracker import SortTracker, iou


def simulate(seed: int = 7, frames: int = 300, miss_rate: float = 0.08,
             false_alarm_rate: float = 0.03, jitter: float = 3.0):
    """Ground-truth jets/drones/birds + noisy detections per frame."""
    rng = random.Random(seed)
    objects = []
    for i in range(4):   # fast jets
        objects.append(dict(id=i, label="Jet", x=rng.uniform(0, 300),
                            y=rng.uniform(60, 300), vx=rng.uniform(6, 11),
                            vy=rng.uniform(-1, 1), w=90, h=36))
    for i in range(4, 9):  # erratic drones
        objects.append(dict(id=i, label="Drone", x=rng.uniform(100, 850),
                            y=rng.uniform(80, 420), vx=rng.uniform(-3, 3),
                            vy=rng.uniform(-2, 2), w=44, h=28))
    for i in range(9, 11):  # birds
        objects.append(dict(id=i, label="Bird", x=rng.uniform(0, 500),
                            y=rng.uniform(100, 350), vx=rng.uniform(2.5, 4),
                            vy=rng.uniform(-0.6, 0.6), w=40, h=18))
    gt_frames, det_frames = [], []
    for f in range(frames):
        gt, dets = [], []
        for o in objects:
            if o["label"] == "Drone" and f % 25 == 0:
                o["vx"] += rng.uniform(-1.5, 1.5)
                o["vy"] += rng.uniform(-1, 1)
            o["x"] += o["vx"]
            o["y"] += o["vy"]
            if o["x"] > 1000:
                o["x"] = -60
            if o["x"] < -80:
                o["x"] = 980
            o["y"] = max(30, min(500, o["y"]))
            box = (o["x"], o["y"], o["x"] + o["w"], o["y"] + o["h"])
            gt.append((o["id"], o["label"], box))
            occluded = (f // 40 + o["id"]) % 7 == 0 and f % 40 < 6
            if rng.random() < miss_rate or occluded:
                continue
            j = lambda: rng.uniform(-jitter, jitter)
            dets.append(Detection(box[0] + j(), box[1] + j(),
                                  box[2] + j(), box[3] + j(), o["label"],
                                  rng.uniform(0.45, 0.98)))
        if rng.random() < false_alarm_rate * 10:
            x, y = rng.uniform(0, 900), rng.uniform(0, 480)
            dets.append(Detection(x, y, x + 40, y + 26,
                                  rng.choice(["Drone", "Bird"]),
                                  rng.uniform(0.4, 0.7)))
        gt_frames.append(gt)
        det_frames.append(dets)
    return gt_frames, det_frames


def benchmark(seed: int = 7) -> dict:
    gt_frames, det_frames = simulate(seed=seed)
    tracker = SortTracker()
    total_gt = misses = false_pos = id_switches = 0
    last_match: dict[int, int] = {}
    matched_frames = 0
    for gt, dets in zip(gt_frames, det_frames):
        tracks = tracker.update(dets)
        total_gt += len(gt)
        used = set()
        for gt_id, label, box in gt:
            best, best_iou = None, 0.5
            for t in tracks:
                if t.track_id in used or t.label != label:
                    continue
                score = iou(box, (t.x1, t.y1, t.x2, t.y2))
                if score > best_iou:
                    best, best_iou = t, score
            if best is None:
                misses += 1
            else:
                used.add(best.track_id)
                matched_frames += 1
                if gt_id in last_match and last_match[gt_id] != best.track_id:
                    id_switches += 1
                last_match[gt_id] = best.track_id
        false_pos += len(tracks) - len(used)
    mota = 1 - (misses + false_pos + id_switches) / max(1, total_gt)
    return {"frames": len(gt_frames), "gt_objects": total_gt,
            "matched": matched_frames, "misses": misses,
            "false_positives": false_pos, "id_switches": id_switches,
            "MOTA": round(mota, 4),
            "recall": round(matched_frames / max(1, total_gt), 4)}


if __name__ == "__main__":
    for seed in (7, 21, 99):
        print(f"seed {seed}: {benchmark(seed)}")
