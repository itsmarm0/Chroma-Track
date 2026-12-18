"""Validated JSON configuration and circular OpenCV hue intervals."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class ColorRange:
    name: str
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]

    def __post_init__(self):
        if not self.name.strip():
            raise ValueError("Color name cannot be blank")
        for bound in (self.lower, self.upper):
            if len(bound) != 3 or any(type(v) is not int or not 0 <= v <= m
                                      for v, m in zip(bound, (179, 255, 255))):
                raise ValueError("HSV bounds must be integers: H 0–179, S/V 0–255")
        if self.lower[1] > self.upper[1] or self.lower[2] > self.upper[2]:
            raise ValueError("Lower S/V must not exceed upper S/V")

    def mask(self, hsv: np.ndarray) -> np.ndarray:
        lo, hi = self.lower, self.upper
        if lo[0] <= hi[0]:
            return cv2.inRange(hsv, np.array(lo), np.array(hi))
        # Red and other wraparound intervals span both ends of the hue wheel.
        a = cv2.inRange(hsv, np.array(lo), np.array((179, hi[1], hi[2])))
        b = cv2.inRange(hsv, np.array((0, lo[1], lo[2])), np.array(hi))
        return cv2.bitwise_or(a, b)


DEFAULT_COLORS = (
    ColorRange("red", (170, 100, 70), (8, 255, 255)),
    ColorRange("orange", (9, 100, 100), (19, 255, 255)),
    ColorRange("yellow", (20, 100, 100), (34, 255, 255)),
    ColorRange("green", (35, 75, 70), (84, 255, 255)),
    ColorRange("cyan", (85, 100, 80), (99, 255, 255)),
    ColorRange("blue", (100, 100, 65), (129, 255, 255)),
    ColorRange("purple", (130, 75, 65), (159, 255, 255)),
    ColorRange("pink", (160, 90, 90), (169, 255, 255)),
)


@dataclass(frozen=True)
class DetectorConfig:
    colors: tuple[ColorRange, ...] = DEFAULT_COLORS
    min_area: float = 350.0
    max_area_fraction: float = 0.50
    kernel_size: int = 5

    def __post_init__(self):
        if not self.colors or len({c.name for c in self.colors}) != len(self.colors):
            raise ValueError("Specify at least one color with unique names")
        if not 0 < self.min_area or not 0 < self.max_area_fraction <= 1:
            raise ValueError("Invalid area limits")
        if type(self.kernel_size) is not int or not 1 <= self.kernel_size <= 31 or self.kernel_size % 2 == 0:
            raise ValueError("Morphology kernel must be an odd integer from 1 to 31")


def load_config(path: str | Path | None = None) -> DetectorConfig:
    if path is None:
        return DetectorConfig()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    colors = tuple(ColorRange(c["name"], tuple(c["lower"]), tuple(c["upper"])) for c in data["colors"])
    return DetectorConfig(colors=colors, min_area=data.get("min_area", 350),
                          max_area_fraction=data.get("max_area_fraction", 0.5),
                          kernel_size=data.get("kernel_size", 5))


def sample_range(bgr: np.ndarray, name: str, tolerance: int = 10) -> ColorRange:
    if type(tolerance) is not int or not 0 <= tolerance <= 89:
        raise ValueError("Hue tolerance must be 0–89")
    h, s, v = map(int, cv2.cvtColor(np.asarray(bgr, dtype=np.uint8).reshape(1, 1, 3),
                                   cv2.COLOR_BGR2HSV)[0, 0])
    if s < 50 or v < 50:
        raise ValueError("Choose a brighter, saturated pixel for hue calibration")
    return ColorRange(name, ((h - tolerance) % 180, max(50, s - 100), max(45, v - 120)),
                      ((h + tolerance) % 180, 255, 255))
