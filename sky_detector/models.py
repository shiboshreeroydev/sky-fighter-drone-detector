"""Core data models for the Sky Fighter Jet and Drone Detector."""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Detection:
    """One object detection in a single frame (pixel coordinates)."""

    x1: float
    y1: float
    x2: float
    y2: float
    label: str  # "Jet" or "Drone"
    confidence: float
    class_id: int = -1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class Track:
    """A tracked object maintained across frames by the SORT tracker."""

    track_id: int
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 0.0
    hits: int = 1
    age: int = 0
    time_since_update: int = 0
    velocity: tuple[float, float] = (0.0, 0.0)
    trail: list[tuple[float, float]] = field(default_factory=list)
    first_seen: float = field(default_factory=time.time)
    destroyed: bool = False
    hp: int = 1
    max_hp: int = 1

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def speed(self) -> float:
        vx, vy = self.velocity
        return (vx * vx + vy * vy) ** 0.5

    @property
    def heading_deg(self) -> float:
        import math
        vx, vy = self.velocity
        if abs(vx) < 0.01 and abs(vy) < 0.01:
            return 0.0
        return math.degrees(math.atan2(-vy, vx))

    @property
    def threat(self) -> str:
        """Simple threat grading: jets and fast/large objects rank higher."""
        score = self.confidence + min(self.speed / 40.0, 0.5)
        if self.label == "Jet":
            score += 0.35
        if score >= 1.15:
            return "HIGH"
        if score >= 0.8:
            return "MEDIUM"
        return "LOW"


@dataclass
class Event:
    """A logged system event (detection, lock, fire, hit, ...)."""

    kind: str
    message: str
    track_id: int | None = None
    label: str | None = None
    timestamp: float = field(default_factory=time.time)

    def line(self) -> str:
        stamp = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        return f"[{stamp}] {self.kind}: {self.message}"
