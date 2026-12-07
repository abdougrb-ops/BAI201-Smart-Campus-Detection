# AI-Based Smart Campus Detection System (BAI 201)

YOLOv8 object detector for **Theme 1: Campus Infrastructure Detection**. It finds
**fire extinguishers**, **whiteboards** and **projectors** in still images.

| Test set (127 images, YOLOv8s, conf 0.55) | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| fire_extinguisher | 0.918 | 0.548 | 0.673 | 0.369 |
| whiteboard | 0.783 | 0.561 | 0.649 | 0.472 |
| projector | 0.656 | 0.368 | 0.447 | 0.270 |
| **all** | **0.786** | **0.493** | **0.590** | **0.370** |

The full write-up, including the unseen campus-photo check, is in
[`report/BAI201_Technical_Report.docx`](report/BAI201_Technical_Report.docx).

## Contents

| Path | What it is |
|---|---|
| `dataset/` | YOLO dataset: 880 images, 1,159 boxes, per-class 70/15/15 split (`train/`, `val/` = development, `test/`), `data.yaml` |
| `dataset/image_sources.csv` | Objects365 source file, original size and split of every image |
| `dataset/label_corrections.csv` | Every manual label correction with its reason; originals in `dataset/_orig_labels/` |
| `campus_photos/` | 27 photos taken by the group on campus (unseen check only, never used for training) |
| `scripts/` | The whole pipeline (see below) |
| `results/` | Metrics (`metrics.json`), figures, final weights `best_model.pt`, campus predictions and review, label-audit sheets |
| `runs/` | Ultralytics training / validation logs and plots |
| `BAI201_SmartCampus_Detection.ipynb` | Google Colab notebook that runs the pipeline end to end |
| `report/` | Technical report (Word) and the Node.js script that builds it |
| `explainer/How_It_Works.html` | Plain-language guide to how the system works |

## Pipeline

```bash
pip install ultralytics pandas matplotlib pyarrow requests
python scripts/build_dataset.py .          # Objects365 -> YOLO dataset + split (needs data/o365/val.parquet)
python scripts/add_whiteboards.py . 150    # whiteboard top-up
python scripts/apply_corrections.py .      # apply the logged manual label corrections
python scripts/train.py .                  # fine-tune YOLOv8n and YOLOv8s (384 px)
python scripts/evaluate.py "$(pwd)"        # pick model + threshold on dev set, test once
python scripts/confusion_at_threshold.py "$(pwd)"
python scripts/predict_campus.py .         # run on campus_photos/
python scripts/campus_review.py .          # manual verdicts + figure
python scripts/make_figures.py .
cd report && npm install docx && node build_report.js
```

To use the trained model:

```python
from ultralytics import YOLO
model = YOLO("results/best_model.pt")
model.predict("campus_photos/campus_08_whiteboard.jpg", conf=0.55, imgsz=384, save=True)
```

## Live camera

```bash
python scripts/live_camera.py              # default webcam (try --camera 1 for another camera)
python scripts/live_camera.py --conf 0.35  # lower threshold: finds more objects, more false alarms
```

Boxes, confidence, per-class counts and FPS are drawn on the feed. Keys: `q` quits, `s` saves a snapshot, `+`/`-` change the threshold.
Frames are processed in memory only and nothing is saved unless you press `s`.

## Phone app (runs on the phone)

Open **https://abdougrb-ops.github.io/BAI201-Smart-Campus-Detection/** on a phone and tap *Start camera*.
The page (`docs/`) runs YOLOv8n in the browser with ONNX Runtime Web: the 12 MB model is downloaded once and
the video never leaves the phone. *Photo* tests a saved picture; the slider sets the confidence threshold.

## Data sources and licences

- Objects365 v2 (Shao et al., 2019). Annotations are CC BY 4.0; each photo's copyright stays with its owner. They are used here for non-commercial academic work.
- Mirrors: annotations from [jxu124/objects365](https://huggingface.co/datasets/jxu124/objects365), images from [hieupth/objects365_384_squared](https://huggingface.co/datasets/hieupth/objects365_384_squared).
- YOLOv8 by Ultralytics (AGPL-3.0), pre-trained on COCO.
