"""Image/video helpers and JSONL export with predictable cleanup."""
from pathlib import Path
import json
import cv2


def read_image(path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"Cannot read image: {path}")
    return frame


def write_image(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Cannot write image: {path}")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def open_capture(source):
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Cannot open video source: {source}")
    return capture


def open_writer(path, fps, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w,h))
    if not writer.isOpened():
        writer.release()
        raise OSError(f"Cannot create MP4: {path}")
    return writer
