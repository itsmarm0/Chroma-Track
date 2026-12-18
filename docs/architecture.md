# Architecture and design notes

## Components

The detector is stateless: validated configuration → BGR-to-HSV conversion → threshold intervals → morphological cleanup → contour area filter → geometric features. It never modifies the input frame. Bounding boxes use x/y/width/height in pixels. Centers use integer pixel coordinates; contour area is in square pixels. Circularity is computed from the contour area and perimeter, not a calibrated confidence score.

The tracker is stateful and receives only detections. It processes same-color candidate pairs in ascending centroid distance, assigns each track and detection at most once, keeps unmatched tracks for a limited number of frames, and allocates IDs monotonically. This intentionally simple baseline is not a robust multi-object identity system.

The renderer receives detections and creates a copy with labeled boxes and crosshair centers. Segmentation outputs are false-color views of the masks, not ground truth. I/O and CLI routines own their capture/writer resources and release them in finally blocks.

## Data contracts

Image JSON: an array of objects with `color`, `shape`, `bbox` ([x,y,w,h]), `center` ([x,y]), `area`, `circularity`, and `track_id` (null for still images). Video JSONL contains a record per frame with zero-based `frame`, nominal `time_seconds` based on reported input FPS, and a detection array. Camera time is approximate, not a wall-clock timestamp.

The video summary reports average end-to-end processing FPS for that run (including output and display if enabled). This is not a hardware-independent performance benchmark.

## Development and evaluation

The original project used fixed webcam thresholds, single-largest-contour output and interactive HSV adjustment. The migration preserves this approach while fixing the same lower/upper hue error and unsigned wraparound, consolidating shared functions, and adding separate geometry and tracking layers. Original files are stored under legacy/; they are not maintained, tested, or executed by the new pipeline.

Evaluation uses exact boxes of procedurally drawn shapes, independently of predictions. It measures one-to-one same-color matches with IoU >= 0.5, then shape agreement on the matched subset. The fixtures vary noise, brightness and translation but not the object layout or real materials. For practical visual inspection, collect an annotated independent dataset covering lighting, camera distance, overlapping objects, and backgrounds. Track identity quality would need independent ID labels and an identity metric.

Run the tests from the repository root. CI configuration is included, but GitHub Actions itself runs only after the project is uploaded. Tests are verified locally in headless OpenCV; webcam and desktop trackbars require a real display and camera.

To regenerate the optional README preview after the demo has run into examples/, install the preview requirements in a fresh environment and run:

```bash
python -m chromatrack demo --output examples
python scripts/make_preview.py
```
