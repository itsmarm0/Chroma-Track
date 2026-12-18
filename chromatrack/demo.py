"""Synthetic inspection scenes with independent geometric ground truth."""
from pathlib import Path
import json
import math
import cv2
import numpy as np
from .detector import Detector
from .tracker import CentroidTracker
from .render import annotate, color_mask
from .io import write_image, write_json, open_writer

# Center, shape, hue, nominal width/height, orientation.
PARTS = [
    ("red", "circle", 174, (130, 155), (86,86), 0),
    ("yellow", "triangle", 27, (320, 150), (100,95), 0),
    ("blue", "rectangle", 112, (510, 150), (116,66), -15),
    ("green", "square", 63, (700, 155), (81,81), 28),
    ("red", "rectangle", 4, (130, 375), (104,62), 15),
    ("purple", "circle", 145, (320, 375), (88,88), 0),
    ("orange", "square", 15, (510, 375), (84,84), -24),
    ("cyan", "triangle", 94, (700, 375), (100,95), 0),
]


def scene(seed=42, offset=0, brightness=1.0, noise=3.0):
    rng = np.random.default_rng(seed)
    h, w = 510, 830
    # Neutral industrial inspection mat, with low-saturation texture.
    base = np.tile(np.linspace(47, 82, w, dtype=np.float32), (h, 1))
    frame = np.repeat(base[:, :, None], 3, axis=2)
    frame = np.uint8(np.clip(frame + rng.normal(0, noise, (h,w,1)), 0, 255))
    truth = []
    for i, (color, shape, hue, center, size, angle) in enumerate(PARTS):
        cx, cy = center
        cx += round(offset * (1 if i % 2 == 0 else -1))
        cy += round(offset * (0.3 if i % 3 == 0 else -0.2))
        mask = np.zeros((h,w), np.uint8)
        if shape == "circle":
            cv2.circle(mask, (cx,cy), size[0]//2, 255, -1)
        elif shape == "triangle":
            points = np.array([[cx, cy-size[1]//2], [cx-size[0]//2, cy+size[1]//2],
                               [cx+size[0]//2, cy+size[1]//2]], np.int32)
            cv2.fillConvexPoly(mask, points, 255)
        else:
            points = np.int32(np.rint(cv2.boxPoints(((cx,cy), size, angle))))
            cv2.fillConvexPoly(mask, points, 255)
        bgr = cv2.cvtColor(np.uint8([[[hue, 210, min(255, max(0, round(225*brightness)))]]]),
                           cv2.COLOR_HSV2BGR)[0,0]
        # Subtle luminance variation within each object.
        shade = np.linspace(.85, 1.0, h)[:, None]
        frame[mask > 0] = np.broadcast_to(np.uint8(np.clip(bgr * shade[:,:,None],0,255)), frame.shape)[mask > 0]
        # Ground truth is derived from the drawing mask, not detector output.
        x,y,ww,hh = cv2.boundingRect(mask)
        truth.append({"color":color,"shape":shape,"bbox":[x,y,ww,hh]})
    # Small isolated colored speckles exercise noise removal.
    for _ in range(60):
        x, y = int(rng.integers(0,w)), int(rng.integers(0,h))
        cv2.circle(frame, (x,y), 1, (0,255,255), -1)
    return frame, truth


def iou(a, b):
    ax,ay,aw,ah = a
    bx,by,bw,bh = b
    inter = max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
    union = aw*ah+bw*bh-inter
    return inter/union if union else 0.0


def evaluate(detector: Detector, output: Path, cases=24):
    tp = fp = fn = correct_shape = 0
    overlaps = []
    details = []
    for k in range(cases):
        frame, truth = scene(seed=100+k, offset=18*math.sin(k), brightness=.48+.52*(k%6)/5,
                             noise=2+(k%4)*3)
        predictions, _ = detector.detect(frame)
        pairs = sorted(((iou(p.bbox,t["bbox"]), pi, ti) for pi,p in enumerate(predictions)
                        for ti,t in enumerate(truth) if p.color == t["color"]), reverse=True)
        matched_p, matched_t = set(), set()
        for overlap, pi, ti in pairs:
            if overlap < .5:
                break
            if pi in matched_p or ti in matched_t:
                continue
            matched_p.add(pi); matched_t.add(ti)
            correct_shape += predictions[pi].shape == truth[ti]["shape"]
            overlaps.append(overlap)
        a,b,c = len(matched_p),len(predictions)-len(matched_p),len(truth)-len(matched_t)
        tp+=a;fp+=b;fn+=c
        details.append({"scene":k,"tp":a,"fp":b,"fn":c})
    metrics = {"dataset":"procedural synthetic parts; not real-world validation",
               "scenes":cases,"ground_truth_objects":tp+fn,"true_positives":tp,"false_positives":fp,
               "false_negatives":fn,"precision":tp/(tp+fp) if tp+fp else 0,
               "recall":tp/(tp+fn) if tp+fn else 0,
               "shape_accuracy_on_matches":correct_shape/tp if tp else 0,
               "mean_matched_bbox_iou":sum(overlaps)/len(overlaps) if overlaps else 0,
               "matching":"one-to-one same-color box IoU >= 0.50; shape evaluated separately",
               "cases":details}
    write_json(output, metrics)
    return metrics


def generate(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    detector = Detector()
    frame, truth = scene()
    detections, masks = detector.detect(frame)
    preview = annotate(frame, detections)
    write_image(output/"sample.png", frame)
    write_image(output/"detections.png", preview)
    write_image(output/"segmentation.png", color_mask(masks))
    write_json(output/"ground_truth.json", truth)
    write_json(output/"detections.json", [d.to_dict() for d in detections])
    writer = open_writer(output/"inspection_demo.mp4", 20, frame)
    tracker = CentroidTracker()
    try:
        with (output/"tracks.jsonl").open("w", encoding="utf-8") as log:
            for i in range(100):
                image, _ = scene(42, 38*math.sin(i/18), .80+.18*math.cos(i/24))
                found, _ = detector.detect(image)
                tracked = tracker.update(found)
                writer.write(annotate(image, tracked))
                log.write(json.dumps({"frame":i,"time_seconds":i/20,
                                      "detections":[d.to_dict() for d in tracked]})+"\n")
    finally:
        writer.release()
    return evaluate(detector, output/"evaluation.json")
