"""
1. Development set: evaluate every trained model, pick the best one by mAP@0.5:0.95,
   and choose the confidence threshold that maximises mean F1 on the dev set.
2. Test set: evaluate the chosen model ONCE (overall + per class + confusion matrix).
3. Plot training / validation loss curves.

Usage: python evaluate.py <project_dir>
"""
import glob, json, os, shutil, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

PROJ = sys.argv[1]
DATA = os.path.join(PROJ, "dataset", "data.yaml")
OUT = os.path.join(PROJ, "results")
os.makedirs(OUT, exist_ok=True)


def summarise(m, names):
    box = m.box
    per = {names[c]: {"precision": float(box.p[i]), "recall": float(box.r[i]),
                      "mAP50": float(box.ap50[i]), "mAP50_95": float(box.ap[i])}
           for i, c in enumerate(m.box.ap_class_index)}
    return {"precision": float(box.mp), "recall": float(box.mr),
            "mAP50": float(box.map50), "mAP50_95": float(box.map), "per_class": per}


report = {"dev": {}}
best, best_score = None, -1
for w in sorted(glob.glob(os.path.join(PROJ, "runs", "*_campus", "weights", "best.pt"))):
    name = w.split(os.sep)[-3]
    model = YOLO(w)
    m = model.val(data=DATA, split="val", imgsz=384, batch=8, plots=True,
                  project=os.path.join(PROJ, "runs"), name=f"{name}_dev", exist_ok=True)
    s = summarise(m, model.names)
    # confidence threshold: argmax of the mean F1 curve on the dev set
    f1 = m.box.f1_curve.mean(0)
    px = np.linspace(0, 1, 1000)
    s["best_conf"] = float(px[int(f1.argmax())])
    s["best_f1"] = float(f1.max())
    s["speed_ms"] = m.speed
    report["dev"][name] = s
    print(name, s)
    if s["mAP50_95"] > best_score:
        best, best_score = w, s["mAP50_95"]

name = best.split(os.sep)[-3]
report["chosen_model"] = name
conf = report["dev"][name]["best_conf"]
shutil.copy2(best, os.path.join(OUT, "best_model.pt"))

# ---- TEST SET: used exactly once ----
model = YOLO(best)
m = model.val(data=DATA, split="test", imgsz=384, batch=8, plots=True,
              project=os.path.join(PROJ, "runs"), name=f"{name}_test", exist_ok=True)
report["test"] = summarise(m, model.names)
report["test"]["speed_ms"] = m.speed
cm = m.confusion_matrix.matrix  # rows = predicted, cols = true (last = background)
report["test"]["confusion_matrix"] = cm.tolist()
report["test"]["cm_labels"] = list(model.names.values()) + ["background"]
for f in ("confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png"):
    p = os.path.join(PROJ, "runs", f"{name}_test", f)
    if os.path.exists(p):
        shutil.copy2(p, os.path.join(OUT, "test_" + f))
for f in ("BoxF1_curve.png", "BoxPR_curve.png"):
    p = os.path.join(PROJ, "runs", f"{name}_dev", f)
    if os.path.exists(p):
        shutil.copy2(p, os.path.join(OUT, "dev_" + f))

# ---- loss curves ----
for run in glob.glob(os.path.join(PROJ, "runs", "*_campus")):
    rn = os.path.basename(run)
    df = pd.read_csv(os.path.join(run, "results.csv"))
    df.columns = [c.strip() for c in df.columns]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for a, k in zip(ax, ("box_loss", "cls_loss", "dfl_loss")):
        a.plot(df["epoch"], df[f"train/{k}"], label="training")
        a.plot(df["epoch"], df[f"val/{k}"], label="validation (dev)")
        a.set_title(k); a.set_xlabel("epoch"); a.grid(alpha=.3); a.legend()
    fig.suptitle(f"{rn}: training vs validation loss")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"loss_{rn}.png"), dpi=150); plt.close(fig)
    fig, a = plt.subplots(figsize=(6, 3.8))
    a.plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP@0.5")
    a.plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95")
    a.set_xlabel("epoch"); a.grid(alpha=.3); a.legend(); a.set_title(f"{rn}: dev-set mAP per epoch")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"map_{rn}.png"), dpi=150); plt.close(fig)
    report.setdefault("epochs", {})[rn] = int(df["epoch"].max())

json.dump(report, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
print(json.dumps({k: v for k, v in report.items() if k != "test"}, indent=1))
print("TEST", json.dumps({k: v for k, v in report["test"].items() if k != "confusion_matrix"}, indent=1))
