"""
Unseen-image check: run the final model on the group's own campus photos.
Put at least 5 photos (no faces!) in campus_photos/ and run:

    python predict_campus.py <project_dir>

Annotated images (boxes, labels, confidence) go to results/campus_predictions/
and a table of every detection to results/campus_predictions.csv.
"""
import csv, glob, json, os, sys
from ultralytics import YOLO

PROJ = sys.argv[1]
OUT = os.path.join(PROJ, "results")
conf = json.load(open(os.path.join(OUT, "metrics.json")))
conf = conf["dev"][conf["chosen_model"]]["best_conf"]
model = YOLO(os.path.join(OUT, "best_model.pt"))
photos = sorted(p for p in glob.glob(os.path.join(PROJ, "campus_photos", "*"))
                if p.lower().endswith((".jpg", ".jpeg", ".png")))
if not photos:
    sys.exit("No photos in campus_photos/ - add at least 5 campus photos first.")
# one photo at a time (a batch would pad all photos to one shape and shift the scores);
# 384 px = the training resolution, so objects appear at the scale the model learned
size = int(sys.argv[2]) if len(sys.argv) > 2 else 384
res = [model.predict(p, conf=conf, imgsz=size, save=True, verbose=False,
                     project=OUT, name="campus_predictions", exist_ok=True)[0] for p in photos]
with open(os.path.join(OUT, "campus_predictions.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["photo", "class", "confidence", "x1", "y1", "x2", "y2"])
    for r in res:
        for b in r.boxes:
            w.writerow([os.path.basename(r.path), model.names[int(b.cls)], round(float(b.conf), 3),
                        *[int(v) for v in b.xyxy[0].tolist()]])
        print(os.path.basename(r.path), [(model.names[int(b.cls)], round(float(b.conf), 2)) for b in r.boxes])
print(f"conf threshold used: {conf:.3f}; saved to {OUT}")
