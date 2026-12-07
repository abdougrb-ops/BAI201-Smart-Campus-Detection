"""
Fine-tune pre-trained YOLOv8 models (COCO weights) on the campus safety & teaching-equipment dataset.
Two model sizes are trained so the development set can be used to choose between them.

Usage: python train.py <project_dir> [model ...]    (default models: yolov8n yolov8s)
Works the same on Google Colab (pip install ultralytics, then run).
"""
import os, sys
from ultralytics import YOLO

PROJ = sys.argv[1]
MODELS = sys.argv[2:] or ["yolov8n", "yolov8s"]
DATA = os.path.join(PROJ, "dataset", "data.yaml")

for m in MODELS:
    model = YOLO(f"{m}.pt")                 # COCO pre-trained weights (transfer learning)
    model.train(
        data=DATA,
        epochs=40,
        patience=15,          # early stopping on dev-set fitness (0.1*mAP50 + 0.9*mAP50-95)
        imgsz=384,           # images are stored with long side 384 px
        batch=8,              # fits a 4 GB GPU (RTX 2050)
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        warmup_epochs=3,
        # data augmentation
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,   # colour / lighting changes
        degrees=5.0, translate=0.1, scale=0.5, fliplr=0.5,
        mosaic=1.0, close_mosaic=10, mixup=0.0,
        seed=42, deterministic=True,
        workers=2,
        project=os.path.join(PROJ, "runs"),
        name=f"{m}_campus",
        exist_ok=True,
        plots=True,
    )
