#!/usr/bin/env python3
"""Generate a synthetic YOLO dataset: fighter jets, drones and birds
against varied skies (day/night/fog/rain/sunset, clouds, ground).

Synthetic data alone will not give real-world accuracy — its job is
augmentation: thousands of extra labelled examples at every scale,
angle and weather, mixed with the real datasets in
datasets/registry.json. That combination is how accuracy is built.

    python tools/generate_dataset.py --count 10000 --out datasets/synthetic
    # -> datasets/synthetic/{images,labels}/{train,val} + data.yaml
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

CLASSES = ["Jet", "Drone", "Bird"]
SKIES = {
    "day":    ((70, 140, 220), (180, 220, 250)),
    "sunset": ((240, 130, 70), (250, 200, 140)),
    "night":  ((8, 14, 48), (30, 44, 92)),
    "fog":    ((175, 188, 198), (215, 222, 228)),
    "rain":   ((80, 100, 130), (140, 160, 185)),
}


def draw_sky(draw: ImageDraw.ImageDraw, w: int, h: int, weather: str,
             rng: random.Random) -> None:
    top, bottom = SKIES[weather]
    for y in range(h):
        f = y / h
        draw.line([(0, y), (w, y)],
                  fill=tuple(int(top[i] + (bottom[i] - top[i]) * f)
                             for i in range(3)))
    if weather == "night":
        for _ in range(120):
            x, y = rng.uniform(0, w), rng.uniform(0, h * 0.7)
            draw.ellipse([x, y, x + 2, y + 2], fill=(255, 255, 255))
        draw.ellipse([w - 110, 30, w - 55, 85], fill=(240, 244, 255))
    elif weather in ("day", "sunset"):
        sx, sy = rng.uniform(0, w), rng.uniform(30, 140)
        draw.ellipse([sx - 34, sy - 34, sx + 34, sy + 34],
                     fill=(255, 236, 170) if weather == "day" else (255, 170, 90))
    for _ in range(rng.randint(3, 9)):  # clouds
        cx, cy = rng.uniform(0, w), rng.uniform(20, h * 0.55)
        cw = rng.uniform(70, 220)
        shade = 255 if weather != "night" else 70
        alpha = rng.randint(60, 150)
        for k in range(4):
            ox = (k - 1.5) * cw * 0.22
            draw.ellipse([cx + ox - cw / 2, cy - cw * 0.16,
                          cx + ox + cw / 2, cy + cw * 0.16],
                         fill=(shade, shade, shade, alpha))
    ground_y = h * rng.uniform(0.82, 0.92)  # ground / skyline
    draw.rectangle([0, ground_y, w, h], fill=(52, 84, 52) if weather != "night"
                   else (16, 28, 22))
    x = 0
    while x < w:  # buildings
        bw, bh = rng.uniform(26, 70), rng.uniform(18, 90)
        draw.rectangle([x, ground_y - bh, x + bw, ground_y],
                       fill=(90, 96, 110) if weather != "night" else (24, 30, 44))
        x += bw + rng.uniform(2, 14)
    if weather == "rain":
        for _ in range(300):
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            draw.line([x, y, x - 4, y + 16], fill=(170, 205, 255, 140))


def draw_jet(draw, cx, cy, size, angle_deg, shade):
    """Fighter-jet silhouette, rotated. Returns bbox."""
    a = math.radians(angle_deg)
    # Fuselage + swept wings + tail, in local coords (nose = +x).
    pts = [(1.0, 0), (0.55, 0.10), (0.05, 0.12), (-0.25, 0.62),
           (-0.42, 0.62), (-0.38, 0.14), (-0.78, 0.16), (-0.95, 0.42),
           (-1.0, 0.10), (-1.0, -0.10), (-0.95, -0.42), (-0.78, -0.16),
           (-0.38, -0.14), (-0.42, -0.62), (-0.25, -0.62), (0.05, -0.12),
           (0.55, -0.10)]
    rot = [(cx + (x * math.cos(a) - y * math.sin(a)) * size,
            cy + (x * math.sin(a) + y * math.cos(a)) * size) for x, y in pts]
    draw.polygon(rot, fill=shade)
    # Canopy
    can = (cx + math.cos(a) * size * 0.45, cy + math.sin(a) * size * 0.45)
    r = size * 0.11
    draw.ellipse([can[0] - r, can[1] - r, can[0] + r, can[1] + r],
                 fill=(30, 60, 90))
    xs = [p[0] for p in rot]
    ys = [p[1] for p in rot]
    return min(xs), min(ys), max(xs), max(ys)


def draw_drone(draw, cx, cy, size, shade, rng):
    """Quadcopter: body + 4 arms + rotor discs. Returns bbox."""
    draw.rectangle([cx - size * 0.32, cy - size * 0.20,
                    cx + size * 0.32, cy + size * 0.20], fill=shade)
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        ex, ey = cx + sx * size * 0.85, cy + sy * size * 0.55
        draw.line([cx, cy, ex, ey], fill=shade, width=max(2, int(size * 0.09)))
        r = size * rng.uniform(0.34, 0.44)
        draw.ellipse([ex - r, ey - r * 0.32, ex + r, ey + r * 0.32],
                     outline=shade, width=max(1, int(size * 0.05)))
    draw.ellipse([cx - size * 0.10, cy + size * 0.10,
                  cx + size * 0.10, cy + size * 0.30], fill=(20, 20, 24))
    return (cx - size * 1.25, cy - size * 0.85,
            cx + size * 1.25, cy + size * 0.85)


def draw_bird(draw, cx, cy, size, shade, rng):
    """Bird silhouette (the classic drone false-alarm). Returns bbox."""
    flap = rng.uniform(-0.5, 0.5)
    draw.polygon([(cx - size, cy - size * flap), (cx, cy),
                  (cx + size, cy - size * flap), (cx + size * 0.25, cy + size * 0.18),
                  (cx, cy + size * 0.30), (cx - size * 0.25, cy + size * 0.18)],
                 fill=shade)
    return (cx - size, cy - size * 0.6, cx + size, cy + size * 0.35)


def generate_one(rng: random.Random, size_px: int = 640):
    weather = rng.choice(list(SKIES))
    img = Image.new("RGB", (size_px, size_px))
    draw = ImageDraw.Draw(img, "RGBA")
    draw_sky(draw, size_px, size_px, weather, rng)
    labels = []
    dark = weather in ("night", "rain")
    for _ in range(rng.randint(1, 5)):
        cls = rng.choices([0, 1, 2], weights=[4, 4, 2])[0]
        cx = rng.uniform(70, size_px - 70)
        cy = rng.uniform(50, size_px * 0.72)
        base = rng.uniform(14, 95) * (1.6 if cls == 0 else 1.0)
        v = rng.randint(25, 70) if not dark else rng.randint(10, 40)
        shade = (v, v, v + rng.randint(0, 18), 255)
        if cls == 0:
            bbox = draw_jet(draw, cx, cy, base, rng.uniform(-35, 35)
                            + rng.choice([0, 180]), shade)
        elif cls == 1:
            bbox = draw_drone(draw, cx, cy, base * 0.55, shade, rng)
        else:
            bbox = draw_bird(draw, cx, cy, base * 0.6, shade, rng)
        x1, y1, x2, y2 = [max(0.0, min(float(size_px), v)) for v in bbox]
        if x2 - x1 < 6 or y2 - y1 < 6:
            continue
        labels.append((cls, (x1 + x2) / 2 / size_px, (y1 + y2) / 2 / size_px,
                       (x2 - x1) / size_px, (y2 - y1) / size_px))
    if weather == "fog":
        img = Image.blend(img, Image.new("RGB", img.size, (205, 215, 222)), 0.4)
    if rng.random() < 0.25:  # motion blur / defocus augmentation
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.8)))
    return img, labels


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--out", default="datasets/synthetic")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    counts = {"train": 0, "val": 0}
    objects = {c: 0 for c in CLASSES}
    for i in range(args.count):
        split = "val" if i % 5 == 4 else "train"  # 80/20
        img, labels = generate_one(rng, args.size)
        img_dir = out / "images" / split
        lbl_dir = out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        name = f"syn_{i:06d}"
        img.save(img_dir / f"{name}.jpg", quality=88)
        (lbl_dir / f"{name}.txt").write_text(
            "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                      for c, x, y, w, h in labels) + "\n", encoding="utf-8")
        counts[split] += 1
        for c, *_ in labels:
            objects[CLASSES[c]] += 1
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)),
        encoding="utf-8")
    print(f"Generated {args.count} images -> {out}  splits={counts} objects={objects}")
    print(f"Train: python tools/train.py --data {out}/data.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
