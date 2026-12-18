import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from chromatrack.cli import main
from chromatrack.config import ColorRange, DetectorConfig, load_config, sample_range
from chromatrack.detector import Detector, Detection
from chromatrack.demo import scene, evaluate, iou
from chromatrack.io import write_image
from chromatrack.tracker import CentroidTracker


def item(x, color="yellow"):
    return Detection(color,"circle",(x,10,20,20),(x+10,20),300,.9)


class ConfigTests(unittest.TestCase):
    def test_hue_wraps_both_ends(self):
        hsv = np.array([[[0,200,200],[179,200,200],[90,200,200]]],np.uint8)
        color = ColorRange("red",(170,100,100),(8,255,255))
        self.assertEqual(color.mask(hsv).tolist(),[[255,255,0]])

    def test_sample_yellow_fix(self):
        bounds = sample_range(np.array([0,255,255]),"yellow")
        self.assertEqual((bounds.lower[0],bounds.upper[0]),(20,40))

    def test_sample_red_wrap(self):
        bounds = sample_range(np.array([0,0,255]),"red")
        self.assertEqual((bounds.lower[0],bounds.upper[0]),(170,10))

    def test_neutral_sample_rejected(self):
        with self.assertRaises(ValueError):
            sample_range(np.array([128,128,128]),"gray")

    def test_invalid_bounds(self):
        with self.assertRaises(ValueError):
            ColorRange("bad",(180,0,0),(10,255,255))
        with self.assertRaises(ValueError):
            ColorRange("bad",(0,220,0),(10,100,255))

    def test_invalid_config(self):
        for kernel in (0,2,33):
            with self.assertRaises(ValueError):
                DetectorConfig(kernel_size=kernel)
        with self.assertRaises(ValueError):
            DetectorConfig(min_area=0)

    def test_config_matches_defaults(self):
        self.assertEqual(load_config(Path("configs/default.json")),DetectorConfig())


class DetectionTests(unittest.TestCase):
    def test_all_parts_and_shapes(self):
        frame, truth = scene()
        found, masks = Detector().detect(frame)
        self.assertEqual(len(found),len(truth))
        self.assertEqual(len([d for d in found if d.color=="red"]),2)
        for target in truth:
            match = max(found,key=lambda d:iou(d.bbox,target["bbox"]))
            self.assertGreater(iou(match.bbox,target["bbox"]),.85)
            self.assertEqual((match.color,match.shape),(target["color"],target["shape"]))
        self.assertEqual(len(masks),8)

    def test_frame_is_not_mutated(self):
        frame,_=scene()
        before=frame.copy()
        Detector().detect(frame)
        np.testing.assert_array_equal(frame,before)

    def test_noise_area_filtered(self):
        frame=np.zeros((120,120,3),np.uint8)
        cv2.circle(frame,(50,50),4,(0,255,255),-1)
        self.assertEqual(Detector().detect(frame)[0],[])

    def test_neutral_background(self):
        self.assertEqual(Detector().detect(np.full((100,100,3),120,np.uint8))[0],[])

    def test_invalid_frames(self):
        for frame in (None,np.zeros((10,10)),np.zeros((10,10,3),np.float32)):
            with self.assertRaises(ValueError):
                Detector().detect(frame)

    def test_iou(self):
        self.assertAlmostEqual(iou((0,0,10,10),(5,0,10,10)),1/3)
        self.assertEqual(iou((0,0,10,10),(20,20,10,10)),0)

    def test_synthetic_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            metrics=evaluate(Detector(),Path(folder)/"metrics.json",cases=6)
            self.assertEqual(metrics["ground_truth_objects"],48)
            self.assertGreaterEqual(metrics["precision"],.95)
            self.assertGreaterEqual(metrics["recall"],.95)
            self.assertGreaterEqual(metrics["shape_accuracy_on_matches"],.95)


class TrackingTests(unittest.TestCase):
    def test_same_color_multiple_tracks(self):
        tracker=CentroidTracker(max_distance=20)
        a=tracker.update([item(10),item(80)])
        b=tracker.update([item(82),item(13)])
        self.assertEqual([x.track_id for x in b],[a[1].track_id,a[0].track_id])

    def test_short_gap_and_expiration(self):
        tracker=CentroidTracker(max_missed=1)
        old=tracker.update([item(10)])[0].track_id
        tracker.update([])
        self.assertEqual(tracker.update([item(11)])[0].track_id,old)
        tracker.update([]); tracker.update([])
        self.assertNotEqual(tracker.update([item(11)])[0].track_id,old)

    def test_association_respects_color(self):
        tracker=CentroidTracker()
        old=tracker.update([item(10)])[0].track_id
        self.assertNotEqual(tracker.update([item(10,"red")])[0].track_id,old)

    def test_distance_gate(self):
        tracker=CentroidTracker(max_distance=8)
        old=tracker.update([item(10)])[0].track_id
        self.assertNotEqual(tracker.update([item(60)])[0].track_id,old)


class CLITests(unittest.TestCase):
    def test_image_and_calibration_exports(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            frame,_=scene()
            write_image(path/"input.png",frame)
            self.assertEqual(main(["image",str(path/"input.png"),"--output",str(path/"out")]),0)
            self.assertEqual(len(json.loads((path/"out/detections.json").read_text())),8)
            self.assertTrue((path/"out/annotated.png").exists())
            self.assertEqual(main(["calibrate",str(path/"input.png"),"--sample","130","155","--output",str(path/"cal.json")]),0)
            self.assertEqual(len(load_config(path/"cal.json").colors),1)

    def test_missing_input_graceful_error(self):
        self.assertEqual(main(["image","does_not_exist.png"]),1)

    def test_video_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            frame,_=scene()
            writer=cv2.VideoWriter(str(path/"in.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),20,(frame.shape[1],frame.shape[0]))
            self.assertTrue(writer.isOpened())
            for _ in range(4): writer.write(frame)
            writer.release()
            self.assertEqual(main(["video",str(path/"in.mp4"),"--output",str(path/"out"),"--max-frames","3"]),0)
            rows=[json.loads(line) for line in (path/"out/detections.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows),3)
            self.assertEqual(len(rows[0]["detections"]),8)
            cap=cv2.VideoCapture(str(path/"out/annotated.mp4"))
            try:
                self.assertTrue(cap.read()[0])
            finally:
                cap.release()


if __name__=="__main__":
    unittest.main()
