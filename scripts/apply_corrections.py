"""Apply manual label corrections from dataset/label_corrections.csv (idempotent: originals kept in dataset/_orig_labels).
Then rewrite split_stats.csv/json.  Usage: python apply_corrections.py <project_dir>"""
import csv, json, os, shutil, sys, glob
from collections import Counter
PROJ = sys.argv[1]; D = os.path.join(PROJ, "dataset"); NAMES = ["fire_extinguisher", "whiteboard", "projector"]
orig = os.path.join(D, "_orig_labels")
rows = list(csv.DictReader(open(os.path.join(D, "label_corrections.csv"))))
for r in rows:
    lab = os.path.join(D, r["split"], "labels", r["image_id"] + ".txt")
    img = os.path.join(D, r["split"], "images", r["image_id"] + ".jpg")
    keep = os.path.join(orig, r["split"], r["image_id"] + ".txt")
    os.makedirs(os.path.dirname(keep), exist_ok=True)
    if not os.path.exists(keep) and os.path.exists(lab): shutil.copy2(lab, keep)
for r in rows:  # rebuild from originals so re-running is safe
    lab = os.path.join(D, r["split"], "labels", r["image_id"] + ".txt")
    keep = os.path.join(orig, r["split"], r["image_id"] + ".txt")
    if os.path.exists(keep): shutil.copy2(keep, lab)
by = {}
for r in rows: by.setdefault((r["split"], r["image_id"]), []).append(r)
removed_imgs = 0; removed_boxes = 0
for (s, i), rs in by.items():
    lab = os.path.join(D, s, "labels", i + ".txt"); img = os.path.join(D, s, "images", i + ".jpg")
    if any(r["action"] == "drop_image" for r in rs):
        for p in (lab, img):
            if os.path.exists(p): os.remove(p)
        removed_imgs += 1; continue
    lines = open(lab).read().splitlines()
    drop = {int(r["box_index"]) for r in rs if r["action"] == "drop_box"}
    removed_boxes += len(drop)
    open(lab, "w").write("".join(l + "\n" for j, l in enumerate(lines) if j not in drop))
st = {}
for s in ("train", "val", "test"):
    imgs = Counter(); inst = Counter(); n = 0
    for lab in glob.glob(os.path.join(D, s, "labels", "*.txt")):
        if not os.path.exists(lab.replace("labels", "images")[:-4] + ".jpg"): continue
        n += 1; c = [NAMES[int(l.split()[0])] for l in open(lab) if l.strip()]
        inst.update(c); imgs.update(set(c))
    st[s] = {"n_images": n, "images": imgs, "instances": inst}
json.dump(st, open(os.path.join(D, "split_stats.json"), "w"), indent=2)
with open(os.path.join(D, "split_stats.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["class", "split", "images", "instances"])
    for k in NAMES:
        for s in st: w.writerow([k, s, st[s]["images"][k], st[s]["instances"][k]])
    for s in st: w.writerow(["ALL", s, st[s]["n_images"], sum(st[s]["instances"].values())])
for c in glob.glob(os.path.join(D, "*", "labels.cache")): os.remove(c)
print(f"removed {removed_boxes} boxes, {removed_imgs} images"); print(open(os.path.join(D, "split_stats.csv")).read())
