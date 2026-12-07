"""Figures for the 'How it works' explainer PDF."""
import glob, os, random, sys, csv
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from ultralytics import YOLO

P = "C:/Users/abder/Desktop/BAI201_Project"
OUT = f"{P}/explainer/figs"; os.makedirs(OUT, exist_ok=True)
NAMES = ["fire_extinguisher", "whiteboard", "projector"]
COL = {0: "#d62728", 1: "#1f77b4", 2: "#2ca02c"}
random.seed(7)
person = YOLO(f"{P}/yolov8n.pt")
best = f"{P}/results/best_model.pt"
if not os.path.exists(best):
    best = f"{P}/runs/yolov8n_campus/weights/best.pt"
model = YOLO(best)
import json
_M = json.load(open(f"{P}/results/metrics.json")); CONF = _M["dev"][_M["chosen_model"]]["best_conf"]

def labels(img):
    lp = img.replace("images", "labels").rsplit(".", 1)[0] + ".txt"
    out = []
    if os.path.exists(lp):
        for l in open(lp):
            c, x, y, w, h = l.split(); out.append((int(c), float(x), float(y), float(w), float(h)))
    return out

def no_person(p):
    return len(person.predict(p, classes=[0], conf=0.08, verbose=False)[0].boxes) == 0

def rgb(p): return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

def pick(split, n, need=None, minboxes=1):
    imgs = sorted(glob.glob(f"{P}/dataset/{split}/images/*.jpg")); random.shuffle(imgs)
    got = []
    for p in imgs:
        L = labels(p)
        if len(L) < minboxes: continue
        if need is not None and need not in {c for c, *_ in L}: continue
        if not no_person(p): continue
        got.append(p)
        if len(got) == n: break
    return got

def draw(ax, img, boxes, conf=None, lw=2.5):
    H, W = img.shape[:2]; ax.imshow(img); ax.axis("off")
    for i, (c, x, y, w, h) in enumerate(boxes):
        ax.add_patch(Rectangle(((x - w / 2) * W, (y - h / 2) * H), w * W, h * H, fill=False, ec=COL[c], lw=lw))
        t = NAMES[c] + (f" {conf[i]:.2f}" if conf is not None else "")
        ax.text((x - w / 2) * W, (y - h / 2) * H, t, color="white", fontsize=9, va="bottom",
                bbox=dict(fc=COL[c], ec="none", pad=1.5))

# 1. A labelled image + the YOLO label text
p = pick("train", 1, minboxes=2)[0]
img = rgb(p); L = labels(p); H, W = img.shape[:2]
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
draw(a, img, L); a.set_title("What a human-labelled training image looks like", fontsize=12, pad=16)
c, x, y, w, h = L[0]
a.plot(x * W, y * H, "o", color="yellow", ms=9, mec="black")
a.annotate("centre (x, y)", (x * W, y * H), (x * W + 30, y * H + 40), color="black", fontsize=10,
           bbox=dict(fc="yellow", ec="none", pad=2), arrowprops=dict(arrowstyle="->"))
b.axis("off")
txt = "Label file  " + os.path.basename(p).replace(".jpg", ".txt") + "\n\n" + \
      "class   x      y      width  height\n" + "\n".join(
          f"{c:<7} {x:.3f}  {y:.3f}  {w:.3f}  {h:.3f}" for c, x, y, w, h in L[:6]) + \
      "\n\n0 = fire_extinguisher, 1 = whiteboard, 2 = projector\nAll numbers are fractions of the image\n(0 = left/top edge, 1 = right/bottom)."
b.text(0, 0.95, txt, family="monospace", fontsize=10.5, va="top",
       bbox=dict(fc="#f4f4f4", ec="#999", pad=10))
plt.tight_layout(); plt.savefig(f"{OUT}/f1_label.png", dpi=150); plt.close()

# 2. IoU illustration
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (dx, dy) in zip(axs, [(2.6, 2.0), (1.4, 1.0), (0.4, 0.3)]):
    g = (1, 1, 4, 4); pr = (1 + dx, 1 + dy, 4, 4)
    ix = max(0, min(g[0] + g[2], pr[0] + pr[2]) - max(g[0], pr[0])); iy = max(0, min(g[1] + g[3], pr[1] + pr[3]) - max(g[1], pr[1]))
    inter = ix * iy; iou = inter / (32 - inter)
    ax.add_patch(Rectangle(g[:2], 4, 4, fc="#2ca02c33", ec="#2ca02c", lw=2.5, label="true box"))
    ax.add_patch(Rectangle(pr[:2], 4, 4, fc="#d6272833", ec="#d62728", lw=2.5, ls="--", label="predicted box"))
    if inter: ax.add_patch(Rectangle((max(g[0], pr[0]), max(g[1], pr[1])), ix, iy, fc="#ffbf00aa", ec="none"))
    ax.set_xlim(0, 8.5); ax.set_ylim(0, 8); ax.set_aspect("equal"); ax.axis("off")
    verdict = "counts as correct at mAP@0.5" if iou >= 0.5 else "too far off: counts as a miss"
    ax.set_title(f"IoU = {iou:.2f}\n{verdict}", fontsize=11, color="green" if iou >= 0.5 else "red")
axs[0].legend(loc="upper left", fontsize=9, frameon=False)
plt.suptitle("IoU = overlap area (yellow) ÷ total area covered by both boxes", fontsize=12.5, y=1.02)
plt.tight_layout(); plt.savefig(f"{OUT}/f2_iou.png", dpi=150, bbox_inches="tight"); plt.close()

# 3. Grids at three scales + anchor-free box regression
cands = pick("val", 25, minboxes=1)
def central(p):
    c, x, y, w, h = max(labels(p), key=lambda b: b[3] * b[4])
    return (w * h if 0.25 < x < 0.75 and 0.25 < y < 0.75 and w < 0.7 and h < 0.7 else 0)
p = max(cands, key=central)
img = cv2.resize(rgb(p), (640, 640))
fig, axs = plt.subplots(1, 4, figsize=(15, 4.2))
for ax, s, n in zip(axs[:3], [8, 16, 32], ["80×80 grid\n(small objects)", "40×40 grid\n(medium objects)", "20×20 grid\n(large objects)"]):
    ax.imshow(img); ax.axis("off")
    for k in range(0, 641, s):
        ax.axhline(k, color="white", lw=0.35 if s == 8 else 0.7, alpha=0.8); ax.axvline(k, color="white", lw=0.35 if s == 8 else 0.7, alpha=0.8)
    ax.set_title(f"Stride {s}: {n}", fontsize=10.5, pad=8)
ax = axs[3]; ax.imshow(img); ax.axis("off")
c, x, y, w, h = max(labels(p), key=lambda b: b[3] * b[4])
x1, y1, x2, y2 = (x - w / 2) * 640, (y - h / 2) * 640, (x + w / 2) * 640, (y + h / 2) * 640
cx, cy = (int(x * 640) // 32) * 32 + 16, (int(y * 640) // 32) * 32 + 16
ax.add_patch(Rectangle((cx - 16, cy - 16), 32, 32, fc="yellow", alpha=0.6, ec="black"))
ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=COL[c], lw=2.5))
for (tx, ty), lab in zip([(x1, cy), (x2, cy), (cx, y1), (cx, y2)], ["left", "right", "top", "bottom"]):
    ax.annotate("", (tx, ty), (cx, cy), arrowprops=dict(arrowstyle="->", color="yellow", lw=2))
    ax.text((tx + cx) / 2, (ty + cy) / 2, lab, color="black", fontsize=8.5, ha="center", bbox=dict(fc="yellow", ec="none", pad=1))
ax.set_title("One cell predicts 4 distances\n+ a score for each class", fontsize=10.5)
plt.tight_layout(); plt.savefig(f"{OUT}/f3_grid.png", dpi=140, bbox_inches="tight"); plt.close()

# 4. NMS: raw candidates vs final
for p in pick("test", 30, minboxes=2):
    if len(model.predict(p, conf=0.29, verbose=False)[0].boxes) >= 2: break
img = rgb(p)
raw = model.predict(p, conf=0.05, iou=0.99, max_det=300, verbose=False)[0].boxes
fin = model.predict(p, conf=0.29, iou=0.7, verbose=False)[0].boxes
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, bx, title in [(axs[0], raw, f"Before: {len(raw)} overlapping candidate boxes"), (axs[1], fin, f"After confidence filter + NMS: {len(fin)} final box" + ("es" if len(fin) != 1 else ""))]:
    ax.imshow(img); ax.axis("off"); ax.set_title(title, fontsize=12, pad=16)
    for b in bx:
        x1, y1, x2, y2 = b.xyxy[0].tolist(); c = int(b.cls); s = float(b.conf)
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=COL[c], lw=0.8 if bx is raw else 2.5, alpha=max(0.35, s) if bx is raw else 1))
        if bx is fin:
            ax.text(x1, y1, f"{NAMES[c]} {s:.2f}", color="white", fontsize=9, va="bottom", bbox=dict(fc=COL[c], ec="none", pad=1.5))
plt.tight_layout(); plt.savefig(f"{OUT}/f4_nms.png", dpi=140); plt.close()

# 5. Convolution / feature maps
p = pick("train", 1, need=1)[0]
g = cv2.cvtColor(cv2.resize(cv2.imread(p), (400, 300)), cv2.COLOR_BGR2GRAY).astype(float)
kv = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]); kh = kv.T
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
axs[0].imshow(cv2.resize(rgb(p), (400, 300))); axs[0].set_title("Input image", fontsize=11)
axs[1].imshow(kv, cmap="coolwarm"); axs[1].set_title("A 3×3 filter (kernel)", fontsize=11)
for (i, j), v in np.ndenumerate(kv): axs[1].text(j, i, str(v), ha="center", va="center", fontsize=14)
axs[2].imshow(np.abs(cv2.filter2D(g, -1, kv)), cmap="magma"); axs[2].set_title("Feature map: vertical edges", fontsize=11)
axs[3].imshow(np.abs(cv2.filter2D(g, -1, kh)), cmap="magma"); axs[3].set_title("Feature map: horizontal edges", fontsize=11)
for a in axs: a.axis("off")
plt.tight_layout(); plt.savefig(f"{OUT}/f5_conv.png", dpi=140); plt.close()

# 5b. Real YOLO backbone feature maps
feats = {}
net = model.model
hooks = [net.model[i].register_forward_hook(lambda m, i_, o, k=i: feats.__setitem__(k, o)) for i in (1, 4, 8)]
import torch
x = cv2.resize(rgb(p), (640, 640)).astype(np.float32) / 255.0
with torch.no_grad(): net.float().eval()(torch.from_numpy(x).permute(2, 0, 1)[None])
[h.remove() for h in hooks]
fig, axs = plt.subplots(3, 6, figsize=(14, 7))
for r, (k, name) in enumerate([(1, "early layer: edges & colours"), (4, "middle layer: textures & parts"), (8, "deep layer: whole-object patterns")]):
    f = (feats[k][0] if not isinstance(feats[k], (list, tuple)) else feats[k][0]).detach().float().cpu().numpy()
    idx = np.argsort(f.reshape(f.shape[0], -1).std(1))[::-1][:6]
    for cidx, ch in enumerate(idx):
        axs[r, cidx].imshow(f[ch], cmap="viridis"); axs[r, cidx].axis("off")
    axs[r, 0].set_title(f"{name}  ({f.shape[1]}×{f.shape[2]} px, {f.shape[0]} channels)", fontsize=10.5, loc="left")
plt.tight_layout(); plt.savefig(f"{OUT}/f5b_featmaps.png", dpi=130); plt.close()

# 6. Mosaic augmentation (own, person-free)
ps = pick("train", 4)
canvas = np.zeros((640, 640, 3), np.uint8); boxes = []
cx, cy = 300, 340
quads = [(0, 0, cx, cy), (cx, 0, 640, cy), (0, cy, cx, 640), (cx, cy, 640, 640)]
for p, (x1, y1, x2, y2) in zip(ps, quads):
    im = cv2.resize(rgb(p), (x2 - x1, y2 - y1)); canvas[y1:y2, x1:x2] = im
    for c, x, y, w, h in labels(p):
        boxes.append((c, (x1 + x * (x2 - x1)) / 640, (y1 + y * (y2 - y1)) / 640, w * (x2 - x1) / 640, h * (y2 - y1) / 640))
hsv = cv2.cvtColor(canvas, cv2.COLOR_RGB2HSV).astype(float); hsv[..., 2] *= 0.7
dark = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
im0 = rgb(ps[0]); draw(axs[0], im0, labels(ps[0])); axs[0].set_title("Original image", fontsize=11, pad=14)
draw(axs[1], canvas, boxes); axs[1].set_title("Mosaic: 4 images stitched into one", fontsize=11, pad=14)
fl = dark[:, ::-1]; draw(axs[2], fl, [(c, 1 - x, y, w, h) for c, x, y, w, h in boxes]); axs[2].set_title("+ flipped + darker (new lighting)", fontsize=11, pad=14)
plt.tight_layout(); plt.savefig(f"{OUT}/f6_aug.png", dpi=130, bbox_inches="tight"); plt.close()

# 7. Loss + mAP curves
for run in ["yolov8n_campus", "yolov8s_campus"]:
    rows = list(csv.DictReader(open(f"{P}/runs/{run}/results.csv")))
    rows = [{k.strip(): float(v) for k, v in r.items()} for r in rows]
    e = [r["epoch"] for r in rows]
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, k, t in zip(axs[:2], ["box_loss", "cls_loss"], ["Box loss (how wrong the box position is)", "Class loss (how wrong the label is)"]):
        ax.plot(e, [r[f"train/{k}"] for r in rows], lw=2, label="training set")
        ax.plot(e, [r[f"val/{k}"] for r in rows], lw=2, label="validation set")
        ax.set_title(t, fontsize=11); ax.set_xlabel("epoch"); ax.grid(alpha=.3); ax.legend()
    axs[2].plot(e, [r["metrics/mAP50(B)"] for r in rows], lw=2, label="mAP@0.5")
    axs[2].plot(e, [r["metrics/mAP50-95(B)"] for r in rows], lw=2, label="mAP@0.5:0.95")
    axs[2].set_title("Accuracy on validation set (higher = better)", fontsize=11); axs[2].set_xlabel("epoch"); axs[2].grid(alpha=.3); axs[2].legend()
    plt.suptitle(run.split("_")[0].upper().replace("YOLOV8", "YOLOv8"), fontsize=12, y=1.03)
    plt.tight_layout(); plt.savefig(f"{OUT}/f7_curves_{run}.png", dpi=130, bbox_inches="tight"); plt.close()

# 8. Ground truth vs prediction on unseen test images
def good(p, cls):
    r = model.predict(p, conf=CONF, imgsz=384, verbose=False)[0]
    return sum(int(b.cls) == cls for b in r.boxes) >= 1 and len(r.boxes) >= 1
ps = []
for cls in (0, 1, 2):
    for p in pick("test", 40, need=cls):
        if p not in ps and good(p, cls): ps.append(p); break
fig, axs = plt.subplots(2, 3, figsize=(15, 9))
for j, p in enumerate(ps):
    im = rgb(p); draw(axs[0, j], im, labels(p))
    r = model.predict(p, conf=CONF, imgsz=384, verbose=False)[0]
    Hh, Ww = im.shape[:2]
    pb = [(int(b.cls), *(b.xywhn[0].tolist())) for b in r.boxes]; pc = [float(b.conf) for b in r.boxes]
    draw(axs[1, j], im, pb, conf=pc)
axs[0, 0].set_title("Correct answer (human labels)", fontsize=12, loc="left", pad=16)
axs[1, 0].set_title("Model prediction (never saw these images)", fontsize=12, loc="left", pad=16)
plt.tight_layout(); plt.savefig(f"{OUT}/f8_predictions.png", dpi=120); plt.close()
print("figures done", best)
