# ChromaTrack — Color & Shape Detection

An OpenCV-based computer vision project for detecting, classifying, and tracking colored objects in images and video. Built with Python and NumPy, ChromaTrack extends an academic HSV color-detection project into a modular visual inspection pipeline with configurable thresholds, geometric analysis, structured output, and reproducible evaluation.

![ChromaTrack inspection results generated from an actual OpenCV run](examples/portfolio_preview.png)

[Watch the annotated tracking demo](examples/inspection_demo.mp4) · [Evaluation results](examples/evaluation.json) · [Architecture](docs/architecture.md)

## Technical features

- **HSV segmentation:** configurable color profiles, circular hue intervals, and priority-based handling of overlapping color masks.
- **Image processing:** morphological opening and closing, area filtering, contour extraction, and segmentation visualization.
- **Shape classification:** polygon approximation, oriented bounding geometry, aspect ratio, and circularity for triangles, squares, rectangles, circles, and other polygons.
- **Multi-object detection:** detects all qualifying contours rather than only the largest object of each color.
- **Object tracking:** color-gated centroid association with persistent IDs and configurable distance and missed-frame limits.
- **Calibration:** image-pixel sampling and optional interactive HSV trackbars; export calibrated color profiles to JSON.
- **Data export:** annotated images and videos, color segmentation masks, detection JSON/JSONL, and video processing summaries.
- **Quality assurance:** unit and end-to-end tests, deterministic synthetic scenes, and a GitHub Actions workflow.

## Pipeline

```mermaid
flowchart LR
    A[Image / video / webcam] --> B[BGR to HSV]
    B --> C[Color thresholding]
    C --> D[Morphological filtering]
    D --> E[Contour extraction]
    E --> F[Shape and geometry]
    F --> G[Centroid association for video]
    G --> H[Annotated output and JSON]
    F --> H
```

## Getting started

Python 3.11 or 3.12 is recommended. Run commands from the repository root.

```bash
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install the headless version (image/video analysis, tests, and generated outputs):

```bash
python -m pip install -r requirements.txt
python -m chromatrack --help
```

For live desktop windows and interactive calibration, install `requirements-gui.txt` **instead** in a fresh environment. Do not install both OpenCV distributions in the same environment.

### Analyze an image

```bash
python -m chromatrack image examples/sample.png
```

Outputs: `outputs/image/annotated.png`, `segmentation.png`, and `detections.json`.

### Analyze video

```bash
python -m chromatrack video path/to/video.mp4 --output outputs/video
```

The tool exports an annotated MP4, per-frame JSONL detections with track IDs, and a summary containing frame count and measured processing throughput.

### Live webcam analysis

With desktop OpenCV installed:

```bash
python -m chromatrack camera --index 0 --show
```

Press Q or Esc to stop and save the output. For bounded capture without display, use `--max-frames 100`. Camera permissions are required.

### Color calibration

Sample a saturated pixel from an image (x=130, y=155 is inside the bundled red part):

```bash
python -m chromatrack calibrate examples/sample.png --sample 130 155 --name red --tolerance 10
python -m chromatrack image examples/sample.png --config outputs/calibrated.json
```

For manual adjustment, use `python -m chromatrack tune examples/sample.png` with desktop OpenCV. S saves the current valid profile and Q exits. The default configuration detects eight chromatic classes. The optional `configs/extended.json` includes brown and neutral colors; these may classify background regions, so tune them to your scene. Earlier listed color ranges have priority when masks overlap.

## Evaluation

The bundled evaluation uses **24 procedurally generated scenes with 192 annotated objects**, varying translation, brightness, and background noise. Each prediction is matched one-to-one with a ground-truth object of the same color at bounding-box IoU ≥ 0.50. Shape accuracy is measured separately on matched detections.

| Metric | Result |
| --- | ---: |
| True positives | 188 |
| False positives | 0 |
| False negatives | 4 |
| Precision | 100% |
| Recall | 97.9% |
| Shape accuracy on matched objects | 100% |
| Mean matched bounding-box IoU | 0.961 |

The separate five-second synthetic tracking demonstration maintained eight unique track IDs across 100 frames. These are controlled, synthetic results, not claims about real-world accuracy or industrial readiness.

Reproduce the results and demo:

```bash
python -m chromatrack evaluate
python -m chromatrack demo --output outputs/demo
python -m unittest discover -s tests -v
```

## Repository structure

```text
chromatrack/
  cli.py          # Command-line and calibration workflows
  config.py       # Validated HSV profiles
  detector.py     # Segmentation and shape geometry
  tracker.py      # Frame-to-frame centroid association
  render.py       # Inspection overlays and masks
  io.py           # Image, video and structured output
  demo.py         # Synthetic dataset and evaluation
configs/          # Default and extended profiles
examples/         # Actual outputs, video and ground truth
tests/            # Automated tests
scripts/          # Portfolio preview generator
docs/             # Architecture and usage notes
legacy/           # Original academic scripts (reference only)
.github/workflows/ # Continuous integration
```

## Limitations and future work

HSV thresholds are sensitive to illumination, reflections, and white balance. Touching same-color objects can become a single contour. Shape labels are geometric estimates, not learned object recognition; perspective and occlusion can reduce reliability. Greedy centroid tracking can switch identities when similar objects cross or move quickly. Camera and interactive GUI workflows require local hardware/display testing. Evaluation scenes use a repeated synthetic layout, not an independent real-world dataset.

Next steps: evaluate on manually labeled camera footage, apply illumination normalization, improve contour separation and add a motion-based association method.

## Technologies

Python · OpenCV · NumPy · HSV Color Space · Image Segmentation · Contour Analysis · Object Tracking · Automated Testing · GitHub Actions
