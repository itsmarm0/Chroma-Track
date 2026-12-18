"""Lightweight, color-gated centroid association for successive frames."""
from dataclasses import dataclass, replace
from math import dist
from .detector import Detection


@dataclass
class Track:
    color: str
    center: tuple[int, int]
    missed: int = 0


class CentroidTracker:
    def __init__(self, max_distance: float = 70, max_missed: int = 5):
        if max_distance <= 0 or max_missed < 0:
            raise ValueError("Invalid tracking thresholds")
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def update(self, detections: list[Detection]) -> list[Detection]:
        candidates = sorted((dist(t.center, d.center), tid, i)
                            for tid, t in self.tracks.items()
                            for i, d in enumerate(detections) if t.color == d.color)
        matches, used = {}, set()
        for distance, tid, i in candidates:
            if distance > self.max_distance:
                break
            if tid not in used and i not in matches:
                matches[i] = tid
                used.add(tid)
        for tid in list(self.tracks):
            if tid not in used:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    del self.tracks[tid]
        result = []
        for i, detection in enumerate(detections):
            tid = matches.get(i)
            if tid is None:
                tid = self.next_id
                self.next_id += 1
            self.tracks[tid] = Track(detection.color, detection.center)
            result.append(replace(detection, track_id=tid))
        return result
