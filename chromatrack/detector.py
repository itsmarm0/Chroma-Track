"""OpenCV segmentation, contour geometry and structured detections."""
from dataclasses import dataclass, asdict
import math

import cv2
import numpy as np

from .config import DetectorConfig


@dataclass(frozen=True)
class Detection:
    color: str
    shape: str
    bbox: tuple[int, int, int, int]  # x, y, width, height
    center: tuple[int, int]
    area: float
    circularity: float
    track_id: int | None = None

    def to_dict(self):
        return asdict(self)


def classify_shape(contour: np.ndarray) -> tuple[str, float]:
    perimeter = cv2.arcLength(contour, True)
    area = cv2.contourArea(contour)
    circularity = 4 * math.pi * area / perimeter**2 if perimeter > 0 else 0.0
    vertices = cv2.approxPolyDP(contour, 0.025 * perimeter, True)
    n = len(vertices)
    if n == 3:
        return "triangle", circularity
    if n == 4 and cv2.isContourConvex(vertices):
        _, (w, h), _ = cv2.minAreaRect(vertices)
        ratio = min(w, h) / max(w, h) if max(w, h) else 0
        # Reject rhombi/parallelograms with non-right angles.
        pts = vertices.reshape(-1, 2).astype(float)
        edges = np.roll(pts, -1, axis=0) - pts
        norms = np.linalg.norm(edges, axis=1)
        if np.all(norms > 0):
            cosines = np.abs(np.sum(edges * np.roll(edges, -1, axis=0), axis=1) /
                             (norms * np.roll(norms, -1)))
            if float(np.max(cosines)) <= 0.25:
                return ("square" if ratio >= 0.88 else "rectangle"), circularity
    if n >= 7 and circularity >= 0.78:
        _, (w, h), _ = cv2.minAreaRect(contour)
        if max(w, h) and min(w, h) / max(w, h) >= 0.82:
            return "circle", circularity
    return "polygon", circularity


class Detector:
    def __init__(self, config: DetectorConfig | None = None):
        self.config = config or DetectorConfig()
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                (self.config.kernel_size,) * 2)

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], dict[str, np.ndarray]]:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or not frame.size:
            raise ValueError("Expected a non-empty uint8 BGR image (H × W × 3)")
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        detections, masks = [], {}
        max_area = frame.shape[0] * frame.shape[1] * self.config.max_area_fraction
        claimed = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for color in self.config.colors:
            mask = color.mask(hsv)
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(claimed))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
            mask = cv2.bitwise_and(mask, cv2.bitwise_not(claimed))
            claimed = cv2.bitwise_or(claimed, mask)
            masks[color.name] = mask
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if not self.config.min_area <= area <= max_area:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                moments = cv2.moments(contour)
                center = (round(moments["m10"] / moments["m00"]),
                          round(moments["m01"] / moments["m00"])) if moments["m00"] else (x+w//2, y+h//2)
                shape, circ = classify_shape(contour)
                detections.append(Detection(color.name, shape, (x,y,w,h), center,
                                            round(float(area), 2), round(circ, 4)))
        return sorted(detections, key=lambda d: (d.color, d.center[0], d.center[1])), masks
