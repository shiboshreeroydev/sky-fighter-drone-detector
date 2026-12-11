"""Detectors: YOLOv8 (real), motion fallback, and a synthetic demo sky.

Class mapping follows the project description:
    YOLO class 0 -> Jet
    YOLO class 2 -> Drone (proxy class)
The mapping is configurable in config.json / constructor arguments, so a
custom-trained jet/drone model can be dropped in without code changes.
"""
from __future__ import annotations

import logging
import math
import random

import numpy as np

from .models import Detection

log = logging.getLogger("sky_detector.detector")

DEFAULT_CLASS_MAP = {0: "Jet", 2: "Drone"}


class YoloDetector:
    """YOLOv8 detector via the ultralytics library (lazy-loaded)."""

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.35,
                 class_map: dict[int, str] | None = None,
                 device: str | None = None, image_size: int = 640):
        self.model_path = model_path
        self.confidence = confidence
        self.device = device  # None = ultralytics auto (GPU if available)
        self.image_size = image_size
        self.class_map = class_map or dict(DEFAULT_CLASS_MAP)
        self._model = None
        self.available = False
        self.error: str | None = None
        try:
            from ultralytics import YOLO  # noqa: F401  (checked again in load)
            self.available = True
        except Exception as exc:  # ImportError or broken install
            self.error = f"ultralytics not available: {exc}"
            log.warning(self.error)

    def _load(self):
        if self._model is None:
            from ultralytics import YOLO
            log.info("Loading YOLO model %s ...", self.model_path)
            self._model = YOLO(self.model_path)
            log.info("YOLO model loaded.")
        return self._model

    def detect_tiled(self, frame_rgb: np.ndarray, tile: int = 640,
                     overlap: float = 0.25) -> list[Detection]:
        """SAHI-style sliced inference: YOLO on overlapping tiles so a
        20px drone in a 4K frame becomes large in its tile. Merged
        with NMS. Big accuracy win for distant drones."""
        h, w = frame_rgb.shape[:2]
        if max(h, w) <= tile:
            return self.detect(frame_rgb)
        step = int(tile * (1 - overlap))
        all_dets: list[Detection] = []
        ys = sorted(set(list(range(0, max(1, h - tile + 1), step)) + [max(0, h - tile)]))
        xs = sorted(set(list(range(0, max(1, w - tile + 1), step)) + [max(0, w - tile)]))
        for y0 in ys:
            for x0 in xs:
                crop = frame_rgb[y0:y0 + tile, x0:x0 + tile]
                for d in self.detect(crop):
                    all_dets.append(Detection(
                        d.x1 + x0, d.y1 + y0, d.x2 + x0, d.y2 + y0,
                        d.label, d.confidence, d.class_id))
        all_dets.sort(key=lambda d: -d.confidence)
        kept: list[Detection] = []
        for d in all_dets:
            dup = False
            for k in kept:
                if k.label != d.label:
                    continue
                ix = max(0.0, min(d.x2, k.x2) - max(d.x1, k.x1))
                iy = max(0.0, min(d.y2, k.y2) - max(d.y1, k.y1))
                inter = ix * iy
                union = d.area + k.area - inter
                if union > 0 and inter / union > 0.5:
                    dup = True
                    break
            if not dup:
                kept.append(d)
        return kept

    def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
        if not self.available:
            return []
        try:
            model = self._load()
            results = model.predict(frame_rgb, conf=self.confidence,
                                    imgsz=self.image_size, device=self.device,
                                    verbose=False)
        except Exception as exc:
            log.exception("YOLO inference failed: %s", exc)
            self.available = False
            self.error = str(exc)
            return []
        detections: list[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0])
                label = self.class_map.get(class_id)
                if label is None:
                    continue
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
                detections.append(Detection(
                    x1, y1, x2, y2, label,
                    confidence=float(box.conf[0]), class_id=class_id,
                ))
        return detections


class MotionDetector:
    """Fallback when YOLO is unavailable: background-subtraction blobs.

    Fast, large blobs are labelled Jet; small, slow blobs Drone. This is a
    proxy so the full pipeline (tracking/radar/firing) still works on a
    plain webcam without the ultralytics install.
    """

    def __init__(self, min_area: int = 900):
        self.min_area = min_area
        self._subtractor = None
        self.available = False
        try:
            import cv2  # noqa: F401
            self.available = True
        except Exception as exc:
            log.warning("OpenCV not available for motion detection: %s", exc)

    def detect(self, frame_rgb: np.ndarray) -> list[Detection]:
        if not self.available:
            return []
        import cv2

        if self._subtractor is None:
            self._subtractor = cv2.createBackgroundSubtractorMOG2(
                history=120, varThreshold=32, detectShadows=False)
        mask = self._subtractor.apply(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            label = "Jet" if area > 6000 else "Drone"
            detections.append(Detection(
                float(x), float(y), float(x + w), float(y + h), label,
                confidence=min(0.95, 0.45 + area / 20000.0),
                class_id=0 if label == "Jet" else 2,
            ))
        return detections[:12]


class _DemoObject:
    def __init__(self, label: str, w: int, h: int, rng: random.Random):
        self.label = label
        self.w, self.h = w, h
        self.reset(rng, anywhere=True)

    def reset(self, rng: random.Random, anywhere: bool = False):
        self.direction = rng.choice([-1, 1])
        self.x = rng.uniform(0, self.w) if anywhere else (
            -80 if self.direction > 0 else self.w + 80)
        self.y = rng.uniform(50, self.h * 0.55)
        base = rng.uniform(5.5, 8.5) if self.label == "Jet" else rng.uniform(1.6, 3.0)
        self.vx = base * self.direction
        self.vy = rng.uniform(-0.5, 0.5)
        self.phase = rng.uniform(0, math.tau)
        self.size = rng.uniform(74, 104) if self.label == "Jet" else rng.uniform(44, 62)

    def step(self, rng: random.Random):
        self.phase += 0.06
        self.x += self.vx
        self.y += self.vy + math.sin(self.phase) * (0.4 if self.label == "Drone" else 0.15)
        if self.x < -140 or self.x > self.w + 140 or self.y < 20 or self.y > self.h * 0.75:
            self.reset(rng)

    def bbox(self) -> tuple[float, float, float, float]:
        s = self.size
        return (self.x - s / 2, self.y - s / 4, self.x + s / 2, self.y + s / 4)


class DemoSky:
    """Synthetic sky simulation: renders a frame and its true detections.

    Lets the complete software run and be tested with no webcam and no
    model download. Detection boxes include realistic jitter and
    occasional dropouts so the SORT tracker is genuinely exercised.
    """

    WEATHERS = ("day", "night", "fog", "rain")

    def __init__(self, width: int = 960, height: int = 540, seed: int = 7,
                 weather: str = "day"):
        self.width, self.height = width, height
        self.weather = weather if weather in self.WEATHERS else "day"
        self.rng = random.Random(seed)
        self.objects = [
            _DemoObject("Jet", width, height, self.rng),
            _DemoObject("Jet", width, height, self.rng),
            _DemoObject("Drone", width, height, self.rng),
            _DemoObject("Drone", width, height, self.rng),
            _DemoObject("Drone", width, height, self.rng),
        ]
        self.clouds = [(self.rng.uniform(0, width), self.rng.uniform(30, 220),
                        self.rng.uniform(0.2, 0.7), self.rng.uniform(50, 130))
                       for _ in range(9)]
        self.frame_no = 0

    def next_frame(self) -> tuple[np.ndarray, list[Detection]]:
        from PIL import Image, ImageDraw

        self.frame_no += 1
        w, h = self.width, self.height
        # Vertical sky gradient.
        top = np.array([70, 140, 220], dtype=float)
        bottom = np.array([205, 232, 250], dtype=float)
        gradient = np.linspace(0, 1, h)[:, None, None]
        frame = (top[None, None, :] * (1 - gradient) + bottom[None, None, :] * gradient)
        frame = np.repeat(frame, w, axis=1).astype(np.uint8)
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img, "RGBA")

        # Sun + drifting clouds.
        draw.ellipse([w - 130, 28, w - 52, 106], fill=(255, 224, 92, 255))
        moved = []
        for cx, cy, speed, size in self.clouds:
            cx = (cx + speed) % (w + 160) - 80
            moved.append((cx, cy, speed, size))
            for dx, dy, s in [(0, 0, 1.0), (size * 0.45, 6, 0.75), (-size * 0.45, 8, 0.7)]:
                draw.ellipse([cx + dx - size * s / 2, cy + dy - size * s / 4,
                              cx + dx + size * s / 2, cy + dy + size * s / 4],
                             fill=(255, 255, 255, 205))
        self.clouds = moved
        # Ground strip.
        draw.rectangle([0, h - 46, w, h], fill=(74, 128, 74, 255))
        draw.rectangle([0, h - 52, w, h - 46], fill=(96, 156, 92, 255))

        detections: list[Detection] = []
        for obj in self.objects:
            obj.step(self.rng)
            self._draw_object(draw, obj)
            dropout = {"day": 0.06, "night": 0.14, "fog": 0.20, "rain": 0.12}[self.weather]
            if self.rng.random() < dropout:
                continue  # simulated detector dropout (worse in bad weather)
            x1, y1, x2, y2 = obj.bbox()
            jitter = lambda v: v + self.rng.uniform(-3, 3)  # noqa: E731
            detections.append(Detection(
                jitter(x1), jitter(y1), jitter(x2), jitter(y2), obj.label,
                confidence=self.rng.uniform(0.72, 0.97) *
                {"day": 1.0, "night": 0.88, "fog": 0.78, "rain": 0.85}[self.weather],
                class_id=0 if obj.label == "Jet" else 2,
            ))
        if self.weather == "night":
            overlay = Image.new("RGB", (w, h), (6, 12, 44))
            img = Image.blend(img, overlay, 0.55)
            draw = ImageDraw.Draw(img, "RGBA")
            for _ in range(90):  # stars
                sx, sy = self.rng.uniform(0, w), self.rng.uniform(0, h * 0.6)
                draw.ellipse([sx, sy, sx + 2, sy + 2], fill=(255, 255, 255, 220))
            draw.ellipse([w - 128, 30, w - 62, 96], fill=(240, 244, 255, 255))  # moon
        elif self.weather == "fog":
            overlay = Image.new("RGB", (w, h), (205, 215, 222))
            img = Image.blend(img, overlay, 0.45)
        elif self.weather == "rain":
            draw = ImageDraw.Draw(img, "RGBA")
            for _ in range(260):
                rx, ry = self.rng.uniform(0, w), self.rng.uniform(0, h)
                draw.line([rx, ry, rx - 4, ry + 16], fill=(170, 205, 255, 150), width=1)
            overlay = Image.new("RGB", (w, h), (70, 90, 120))
            img = Image.blend(img, overlay, 0.18)
        return np.asarray(img), detections

    @staticmethod
    def _draw_object(draw, obj: _DemoObject) -> None:
        x, y, s, d = obj.x, obj.y, obj.size, obj.direction
        if obj.label == "Jet":
            body = [(x + d * s * 0.55, y), (x + d * s * 0.1, y - s * 0.13),
                    (x - d * s * 0.42, y - s * 0.1), (x - d * s * 0.55, y - s * 0.3),
                    (x - d * s * 0.38, y), (x - d * s * 0.55, y + s * 0.3),
                    (x - d * s * 0.42, y + s * 0.1), (x + d * s * 0.1, y + s * 0.13)]
            draw.polygon(body, fill=(52, 64, 84, 255), outline=(20, 26, 38, 255))
            wing = [(x, y), (x - d * s * 0.28, y + s * 0.42), (x - d * s * 0.42, y + s * 0.42),
                    (x - d * s * 0.16, y)]
            draw.polygon(wing, fill=(74, 90, 114, 255))
            cx1, cx2 = sorted([x + d * s * 0.18, x + d * s * 0.42])
            draw.ellipse([cx1, y - s * 0.1, cx2, y + s * 0.02],
                         fill=(140, 205, 255, 255))
            # Contrail.
            for i in range(1, 7):
                cx = x - d * (s * 0.55 + i * 13)
                r = 3 + i * 1.6
                draw.ellipse([cx - r, y - r / 2, cx + r, y + r / 2],
                             fill=(255, 255, 255, max(20, 120 - i * 16)))
        else:
            r = s * 0.16
            for dx, dy in [(-0.38, -0.2), (0.38, -0.2), (-0.38, 0.2), (0.38, 0.2)]:
                rx, ry = x + dx * s, y + dy * s
                draw.line([x, y, rx, ry], fill=(40, 44, 52, 255), width=4)
                draw.ellipse([rx - s * 0.2, ry - 4, rx + s * 0.2, ry + 4],
                             fill=(30, 34, 42, 170))
                draw.ellipse([rx - 5, ry - 5, rx + 5, ry + 5], fill=(90, 98, 110, 255))
            draw.rectangle([x - r * 1.5, y - r, x + r * 1.5, y + r],
                           fill=(58, 66, 80, 255), outline=(22, 26, 34, 255))
            draw.ellipse([x - 6, y + r * 0.4, x + 6, y + r * 0.4 + 12],
                         fill=(255, 70, 70, 255))  # camera eye
