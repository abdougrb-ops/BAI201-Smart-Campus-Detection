"""Test-set confusion matrix at the confidence threshold fixed on the dev set
(Ultralytics' val() builds its matrix at conf=0.001, which floods it with low-score boxes).
No tuning happens here: the model and threshold were both chosen on the dev set."""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO

P = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/abder/Desktop/BAI201_Project"
M = json.load(open(f"{P}/results/metrics.json"))
conf = M["dev"][M["chosen_model"]]["best_conf"]
model = YOLO(f"{P}/results/best_model.pt"); names = list(model.names.values()); K = len(names)
cm = np.zeros((K + 1, K + 1), int)  # rows = predicted, cols = true; index K = background

def iou(a, b):
    x1, y1 = np.maximum(a[:, None, :2], b[None, :, :2]).transpose(2, 0, 1)
    x2, y2 = np.minimum(a[:, None, 2:], b[None, :, 2:]).transpose(2, 0, 1)
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)

for img in sorted(glob.glob(f"{P}/dataset/test/images/*.jpg")):
    r = model.predict(img, conf=conf, imgsz=384, verbose=False)[0]
    H, W = r.orig_shape
    gt = [l.split() for l in open(img.replace("images", "labels").rsplit(".", 1)[0] + ".txt")]
    gc = np.array([int(g[0]) for g in gt], int)
    gb = np.array([[(float(x) - float(w) / 2) * W, (float(y) - float(h) / 2) * H, (float(x) + float(w) / 2) * W, (float(y) + float(h) / 2) * H]
                   for _, x, y, w, h in gt]).reshape(-1, 4)
    pc = r.boxes.cls.numpy().astype(int); pb = r.boxes.xyxy.numpy(); ps = r.boxes.conf.numpy()
    order = np.argsort(-ps); pc, pb = pc[order], pb[order]
    used = np.zeros(len(gc), bool)
    if len(pb) and len(gb):
        I = iou(pb, gb)
    for i in range(len(pc)):
        j = -1
        if len(gb):
            cand = [(I[i, k], k) for k in range(len(gc)) if not used[k] and I[i, k] >= 0.5]
            same = [c for c in cand if gc[c[1]] == pc[i]]
            if same: j = max(same)[1]
            elif cand: j = max(cand)[1]
        if j >= 0:
            used[j] = True; cm[pc[i], gc[j]] += 1
        else:
            cm[pc[i], K] += 1
    for k in np.where(~used)[0]:
        cm[K, gc[k]] += 1

tp = np.diag(cm)[:K]; fp = cm[:K].sum(1) - tp; fn = cm[:, :K].sum(0) - tp
op = {n: {"TP": int(tp[i]), "FP": int(fp[i]), "FN": int(fn[i]),
          "precision": float(tp[i] / max(tp[i] + fp[i], 1)), "recall": float(tp[i] / max(tp[i] + fn[i], 1))} for i, n in enumerate(names)}
op["all"] = {"TP": int(tp.sum()), "FP": int(fp.sum()), "FN": int(fn.sum()),
             "precision": float(tp.sum() / max(tp.sum() + fp.sum(), 1)), "recall": float(tp.sum() / max(tp.sum() + fn.sum(), 1))}
M["test"]["cm_conf"] = conf
M["test"]["confusion_matrix_at_conf"] = cm.tolist()
M["test"]["operating_point"] = op
json.dump(M, open(f"{P}/results/metrics.json", "w"), indent=1)

labels = names + ["background"]
fig, axs = plt.subplots(1, 2, figsize=(12, 5))
norm = cm / np.maximum(cm.sum(0, keepdims=True), 1)
for ax, data, t, fmt in [(axs[0], cm, "Counts", "d"), (axs[1], norm, "Normalised by true class (columns sum to 1)", ".2f")]:
    show = data.astype(float).copy()
    ax.imshow(show if fmt == ".2f" else np.log1p(show), cmap="Blues")
    for (i, j), v in np.ndenumerate(data):
        if fmt == ".2f" and j == K: continue
        ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=11,
                color="white" if (norm[i, j] if fmt == ".2f" else np.log1p(v) / np.log1p(data.max())) > 0.55 else "black")
    ax.set_xticks(range(K + 1), labels); ax.set_yticks(range(K + 1), labels)
    ax.set_xlabel("True class"); ax.set_ylabel("Predicted class"); ax.set_title(t, fontsize=11)
plt.suptitle(f"Test-set confusion matrix at confidence threshold {conf:.2f} (IoU ≥ 0.5)", fontsize=12)
plt.tight_layout(); plt.savefig(f"{P}/results/test_confusion_matrix_at_threshold.png", dpi=150); plt.close()
print(conf); print(cm); print(json.dumps(op, indent=1))
