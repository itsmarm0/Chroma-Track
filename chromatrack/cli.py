"""Command-line workflows for images, file video, webcam and calibration."""
import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from .config import load_config, sample_range, ColorRange
from .detector import Detector
from .tracker import CentroidTracker
from .render import annotate, color_mask
from .io import read_image, write_image, write_json, open_capture, open_writer
from .demo import generate, evaluate

LOG = logging.getLogger("chromatrack")


def image(args):
    frame = read_image(args.source)
    found, masks = Detector(load_config(args.config)).detect(frame)
    args.output.mkdir(parents=True, exist_ok=True)
    write_image(args.output/"annotated.png", annotate(frame, found))
    write_image(args.output/"segmentation.png", color_mask(masks))
    write_json(args.output/"detections.json", [d.to_dict() for d in found])
    LOG.info("%d objects detected; outputs: %s", len(found), args.output)


def stream(args):
    source = args.source if args.command == "video" else args.index
    if args.command == "camera" and not args.show and args.max_frames is None:
        raise ValueError("Headless webcam capture requires --max-frames; use --show for interactive capture")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be positive")
    if args.command == "video" and Path(source).resolve() == (args.output/"annotated.mp4").resolve():
        raise ValueError("Input video and annotated output must be different files")
    detector = Detector(load_config(args.config))
    tracker = CentroidTracker(args.max_distance, args.max_missed)
    args.output.mkdir(parents=True, exist_ok=True)
    capture = open_capture(source)
    writer = None
    frame_count = total = 0
    start = time.perf_counter()
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
        with (args.output/"detections.jsonl").open("w", encoding="utf-8") as log:
            while args.max_frames is None or frame_count < args.max_frames:
                ok, frame = capture.read()
                if not ok:
                    if frame_count == 0 or args.command == "camera":
                        raise ValueError("Video source did not return a frame")
                    break
                detections, masks = detector.detect(frame)
                tracked = tracker.update(detections)
                rendered = annotate(frame, tracked)
                if writer is None:
                    writer = open_writer(args.output/"annotated.mp4", fps, frame)
                writer.write(rendered)
                log.write(json.dumps({"frame":frame_count,
                                      "time_seconds":round(frame_count/fps, 4),
                                      "detections":[d.to_dict() for d in tracked]})+"\n")
                frame_count += 1
                total += len(tracked)
                if args.show:
                    cv2.imshow("ChromaTrack / Inspection", rendered)
                    cv2.imshow("ChromaTrack / Segmentation", color_mask(masks))
                    if cv2.waitKey(1) & 0xff in (27, ord("q")):
                        break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if args.show:
            try: cv2.destroyAllWindows()
            except cv2.error: pass
    elapsed = time.perf_counter()-start
    summary = {"frames":frame_count,"detections_total":total,
               "elapsed_seconds":round(elapsed,3),"pipeline_fps":round(frame_count/max(elapsed,1e-9),2),
               "source_fps_nominal":fps,"unique_track_ids_issued":tracker.next_id-1}
    write_json(args.output/"summary.json", summary)
    LOG.info("Processed %d frames; outputs: %s", frame_count, args.output)


def calibrate(args):
    frame = read_image(args.source)
    x,y = args.sample
    if not (0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]):
        raise ValueError("Sample coordinates are outside the image")
    bounds = sample_range(frame[y,x], args.name, args.tolerance)
    config = {"colors":[asdict(bounds)], "min_area":350,"max_area_fraction":0.5,"kernel_size":5}
    write_json(args.output, config)
    LOG.info("Calibrated %s: %s to %s; saved %s", bounds.name, bounds.lower, bounds.upper,args.output)


def tune(args):
    """Port of the original six-trackbar calibration workflow."""
    frame = read_image(args.source)
    label = "ChromaTrack / HSV calibration"
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    initial = load_config(args.config).colors[0]
    sliders = ("Low H","Low S","Low V","High H","High S","High V")
    try:
        cv2.namedWindow(label)
        for name,value,limit in zip(sliders, initial.lower+initial.upper,(179,255,255)*2):
            cv2.createTrackbar(name,label,value,limit,lambda _: None)
        while True:
            v = [cv2.getTrackbarPos(name,label) for name in sliders]
            try:
                chosen = ColorRange(args.name,tuple(v[:3]),tuple(v[3:]))
                mask = chosen.mask(hsv)
            except ValueError:
                chosen = None
                mask = np.zeros(hsv.shape[:2],np.uint8)
            cv2.imshow(label, cv2.bitwise_and(frame,frame,mask=mask))
            cv2.imshow("Calibration mask",mask)
            key = cv2.waitKey(30)&0xff
            if key in (27, ord("q")): break
            if key == ord("s") and chosen:
                write_json(args.output,{"colors":[asdict(chosen)],"min_area":350,"max_area_fraction":0.5,"kernel_size":5})
                LOG.info("Saved calibration to %s",args.output)
    finally:
        try: cv2.destroyAllWindows()
        except cv2.error: pass


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    subs = root.add_subparsers(dest="command",required=True)
    p = subs.add_parser("image",help="Analyze a still image")
    p.add_argument("source")
    p.add_argument("--config",type=Path)
    p.add_argument("--output",type=Path,default=Path("outputs/image"))
    p.set_defaults(handler=image)
    for name in ("video","camera"):
        p = subs.add_parser(name,help=f"Analyze {name} frames with tracking")
        if name=="video": p.add_argument("source")
        else: p.add_argument("--index",type=int,default=0)
        p.add_argument("--config",type=Path)
        p.add_argument("--output",type=Path,default=Path("outputs")/name)
        p.add_argument("--show",action="store_true",help="Display live desktop windows (GUI OpenCV required)")
        p.add_argument("--max-frames",type=int)
        p.add_argument("--max-distance",type=float,default=70)
        p.add_argument("--max-missed",type=int,default=5)
        p.set_defaults(handler=stream)
    p = subs.add_parser("calibrate",help="Build a single-color config from a sampled image pixel")
    p.add_argument("source")
    p.add_argument("--sample",nargs=2,type=int,metavar=("X","Y"),required=True)
    p.add_argument("--name",default="custom")
    p.add_argument("--tolerance",type=int,default=10)
    p.add_argument("--output",type=Path,default=Path("outputs/calibrated.json"))
    p.set_defaults(handler=calibrate)
    p = subs.add_parser("tune", help="Interactive HSV trackbars: S saves, Q exits")
    p.add_argument("source")
    p.add_argument("--config",type=Path)
    p.add_argument("--name",default="custom")
    p.add_argument("--output",type=Path,default=Path("outputs/calibrated.json"))
    p.set_defaults(handler=tune)
    p = subs.add_parser("demo",help="Generate a synthetic image, tracked MP4 and evaluation")
    p.add_argument("--output",type=Path,default=Path("outputs/demo"))
    p.set_defaults(handler=lambda a: LOG.info("Demo complete: %s",generate(a.output)["ground_truth_objects"]))
    p = subs.add_parser("evaluate",help="Evaluate synthetic scenes")
    p.add_argument("--config",type=Path)
    p.add_argument("--output",type=Path,default=Path("outputs/evaluation.json"))
    p.set_defaults(handler=lambda a: LOG.info("%s", {k:v for k,v in evaluate(Detector(load_config(a.config)),a.output).items() if k!="cases"}))
    return root


def main(argv=None):
    logging.basicConfig(level=logging.INFO,format="%(levelname)s: %(message)s")
    args = parser().parse_args(argv)
    try:
        args.handler(args)
        return 0
    except (ValueError, OSError, cv2.error, KeyError, TypeError) as exc:
        LOG.error("%s",exc)
        return 1
    except KeyboardInterrupt:
        LOG.info("Stopped by user")
        return 130


if __name__=="__main__":
    sys.exit(main())
