"""Inspection overlays, segmentation montage and deterministic colors."""
import cv2
import numpy as np
from .detector import Detection

DISPLAY_COLORS = {
    "red": (110, 116, 255), "orange": (90, 165, 255), "yellow": (90, 223, 255),
    "green": (142, 225, 107), "cyan": (242, 223, 99), "blue": (255, 175, 115),
    "purple": (241, 157, 205), "pink": (185, 160, 255),
}


def annotate(frame, detections: list[Detection]):
    canvas = frame.copy()
    for d in detections:
        x, y, w, h = d.bbox
        color = DISPLAY_COLORS.get(d.color, (220, 230, 230))
        cv2.rectangle(canvas, (x, y), (x+w-1, y+h-1), color, 2)
        cv2.drawMarker(canvas, d.center, (245, 245, 245), cv2.MARKER_CROSS, 12, 1)
        label = f"{d.color} {d.shape}" + (f" #{d.track_id}" if d.track_id is not None else "")
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)
        lx = max(0, min(x, canvas.shape[1]-tw-10))
        ly = max(th+5, y-5)
        cv2.rectangle(canvas, (lx, ly-th-5), (lx+tw+8, ly+baseline+2), (22, 29, 36), -1)
        cv2.putText(canvas, label, (lx+4, ly), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
    return canvas


def color_mask(masks):
    """Display mutually exclusive masks as a false-color BGR image."""
    result = np.zeros((*next(iter(masks.values())).shape, 3), np.uint8)
    for name, mask in masks.items():
        result[mask > 0] = DISPLAY_COLORS.get(name, (200, 200, 200))
    return result
