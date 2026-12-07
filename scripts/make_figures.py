"""Report figures: pipeline diagram, annotated sample grid, per-class instance chart.
Usage: python make_figures.py <project_dir>"""
import glob, json, os, random, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

PROJ = sys.argv[1]
OUT = os.path.join(PROJ, "results"); os.makedirs(OUT, exist_ok=True)
NAMES = ["fire_extinguisher", "whiteboard", "projector"]
COL = {"fire_extinguisher": "#d62a2a", "whiteboard": "#2a78d6", "projector": "#1fa37a"}

# ---- 1. pipeline diagram ----
fig, ax = plt.subplots(figsize=(12, 3.3)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 3.3)
stages = [
    ("1. DATA", "Objects365 boxes\nfilter 3 classes, drop crowd\n& tiny boxes, check labels\nde-duplicate, un-letterbox\nper-class 70/15/15 split", "#e8f1fb"),
    ("2. TRAINING", "YOLOv8n / YOLOv8s\nCOCO pre-trained weights\naugmentation (mosaic, HSV,\nscale, flip)\nAdamW, 384 px, early stop", "#fdf0e6"),
    ("3. EVALUATION", "Dev set: choose model size\n+ confidence threshold (max F1)\nTest set (once): P, R,\nmAP@0.5, mAP@0.5:0.95,\nconfusion matrix", "#e6f6f0"),
    ("4. INFERENCE", "New campus photo / camera\n-> letterbox 640 -> YOLOv8\n-> NMS + threshold\n-> boxes, labels, scores\n-> per-room equipment\n   & safety checklist", "#f1ecfa"),
]
for i, (t, body, c) in enumerate(stages):
    x = 0.15 + i * 3.0
    ax.add_patch(FancyBboxPatch((x, 0.2), 2.55, 2.9, boxstyle="round,pad=0.05", fc=c, ec="#555", lw=1.2))
    ax.text(x + 1.275, 2.75, t, ha="center", va="center", fontsize=11, weight="bold")
    ax.text(x + 1.275, 1.4, body, ha="center", va="center", fontsize=8.6, linespacing=1.45)
    if i < 3:
        ax.annotate("", xy=(x + 2.95, 1.65), xytext=(x + 2.62, 1.65), arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#333"))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "pipeline.png"), dpi=170); plt.close(fig)

# ---- 2. annotated samples from the training set ----
random.seed(7)
imgs = sorted(glob.glob(os.path.join(PROJ, "dataset", "train", "images", "*.jpg")))
pick, seen = [], set()
random.shuffle(imgs)
# privacy: only show sample images in which a COCO person detector finds nobody
from ultralytics import YOLO
_det = YOLO(os.path.join(PROJ, "yolov8n.pt"))
def has_person(p):
    r = _det.predict(p, classes=[0], conf=0.25, verbose=False)[0]
    return len(r.boxes) > 0
for p in imgs:
    if has_person(p):
        continue
    lab = os.path.join(PROJ, "dataset", "train", "labels", os.path.basename(p)[:-4] + ".txt")
    cls = {NAMES[int(l.split()[0])] for l in open(lab) if l.strip()}
    if len(pick) < 8 and (cls - seen or seen == set(NAMES)):
        pick.append((p, lab)); seen |= cls
    if len(pick) == 8:
        break
fig, axs = plt.subplots(2, 4, figsize=(14, 6.4))
for a, (p, lab) in zip(axs.flat, pick):
    im = Image.open(p); W, H = im.size; a.imshow(im); a.axis("off")
    for l in open(lab):
        c, x, y, w, h = l.split(); c = NAMES[int(c)]; x, y, w, h = map(float, (x, y, w, h))
        a.add_patch(Rectangle(((x - w / 2) * W, (y - h / 2) * H), w * W, h * H, fill=False, ec=COL[c], lw=2))
        a.text((x - w / 2) * W, (y - h / 2) * H, c, color="white", fontsize=7, va="bottom", bbox=dict(fc=COL[c], ec="none", pad=1))
fig.tight_layout(); fig.savefig(os.path.join(OUT, "dataset_samples.png"), dpi=130); plt.close(fig)

# ---- 3. instances per class per split ----
st = json.load(open(os.path.join(PROJ, "dataset", "split_stats.json")))
fig, a = plt.subplots(figsize=(7, 3.4))
splits = ["train", "val", "test"]; lab = {"train": "Training", "val": "Development", "test": "Test"}
bottom = [0] * 3
for s, col in zip(splits, ["#2a78d6", "#eb6d2a", "#1fa37a"]):
    v = [st[s]["instances"].get(n, 0) for n in NAMES]
    a.bar(NAMES, v, bottom=bottom, label=lab[s], color=col)
    bottom = [b + x for b, x in zip(bottom, v)]
a.axhline(300, ls="--", color="#c00", lw=1); a.text(2.45, 305, "300 minimum", color="#c00", fontsize=8, ha="right", va="bottom")
a.set_ylabel("annotated instances"); a.legend(frameon=False); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "class_instances.png"), dpi=150); plt.close(fig)
print("figures written")
