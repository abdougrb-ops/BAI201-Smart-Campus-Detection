"""
Top-up step added after the manual label audit.

The audit showed that Objects365's "Blackboard/Whiteboard" class also covers shop
price boards, chalk menus and street A-frame signs; removing those left fewer than
300 whiteboard instances. This script adds images that are very likely to show a
real writing board: unused Objects365 val images that contain a whiteboard box of
at least 1% of the image AND a "Board Eraser" or "Marker" box, and no food/produce.
New images are fetched exactly like build_dataset.py (same crop, same box filter)
and placed into train/val/test with the same per-class relative-deficit rule, so
the existing split (and the audit log that refers to it) is left untouched.
The added images are then audited like the rest (audit_all.py, label_corrections.csv).

Usage: python add_whiteboards.py <project_dir> [n_images]
"""
import csv, io, json, os, random, sys, zipfile
from collections import Counter
import concurrent.futures as cf

import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as B
from httpzip import HTTPFile

PROJ = sys.argv[1]
N_ADD = int(sys.argv[2]) if len(sys.argv) > 2 else 150
D = os.path.join(PROJ, "dataset")
FOOD = {"Apple", "Bread", "Tomato", "Orange/Tangerine", "Green Vegetables", "Banana", "Pepper", "Pumpkin",
        "Lemon", "Carrot", "Potato", "Grape", "Scale", "Canned", "Plate", "Bowl/Basin", "Cake", "Donut",
        "Sausage", "Egg", "Strawberry", "Watermelon", "Pineapple", "Mango", "Onion", "Cucumber", "Broccoli",
        "Corn", "Pear", "Peach", "Cabbage", "Garlic", "Lettuce", "Eggplant", "Mushroom", "Avocado"}

used = {os.path.basename(p)[:-4] for s in ("train", "val", "test", "_all")
        for p in os.listdir(os.path.join(D, s, "images")) for p in [p]}
per_img, info = B.load_boxes()
t = pq.read_table(os.path.join(B.RAW, "val.parquet"), columns=["image_info", "anns_info"]).to_pylist()
cand = []
for r in t:
    iid = "o365_%08d" % r["image_info"]["id"]
    if iid in used or iid not in per_img:
        continue
    cats = {a["category"] for a in r["anns_info"]}
    if not ({"Board Eraser", "Marker"} & cats) or (FOOD & cats):
        continue
    wb = [b for b in per_img[iid] if b["cls"] == "whiteboard" and not b["small"]]
    if any((b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]) >= 0.01 for b in wb):
        cand.append(iid)
random.Random(7).shuffle(cand)
chosen = cand[:N_ADD]
print("candidates", len(cand), "chosen", len(chosen))

zips, where = {}, {}
for p in B.ZIP_PARTS:
    z = zipfile.ZipFile(io.BufferedReader(HTTPFile(B.ZIP_URL.format(p)), buffer_size=1 << 16))
    zips[p] = z
    for n in z.namelist():
        where[os.path.basename(n)] = (p, n)

import zlib
def fetch(i):
    dst = os.path.join(D, "_all", "images", i + ".jpg")
    if os.path.exists(dst):
        return i, True
    inf = info[i]
    p, member = where[os.path.basename(inf["file_name"])]
    raw = zips[p].fp.raw
    zi = zips[p].getinfo(member)
    f = HTTPFile.__new__(HTTPFile)
    f.s, f.url, f.size, f.pos = raw.s, raw.url, raw.size, 0
    try:
        f.seek(zi.header_offset); h = f.read(30)
        f.seek(zi.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little"))
        data = f.read(zi.compress_size)
        if zi.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        im = Image.open(io.BytesIO(data)).convert("RGB")
        W, H = inf["width"], inf["height"]; s = B.SIDE / max(W, H)
        w, h = round(W * s), round(H * s); ox, oy = (B.SIDE - w) // 2, (B.SIDE - h) // 2
        im.crop((ox, oy, ox + w, oy + h)).save(dst, quality=95)
        return i, True
    except Exception as e:
        print("fetch failed", i, e); return i, False

with cf.ThreadPoolExecutor(8) as ex:
    ok = [i for i, g in ex.map(fetch, chosen) if g]
print("fetched", len(ok))

# near-duplicate check against every image already in the dataset
hashes = [B.ahash(Image.open(os.path.join(D, s, "images", f))) for s in ("train", "val", "test")
          for f in os.listdir(os.path.join(D, s, "images"))]
import numpy as np
keep = []
for i in ok:
    h = B.ahash(Image.open(os.path.join(D, "_all", "images", i + ".jpg")))
    if any(np.count_nonzero(h != g) <= 10 for g in hashes):
        print("near-duplicate removed", i); continue
    hashes.append(h); keep.append(i)

st = json.load(open(os.path.join(D, "split_stats.json")))
ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
have = {s: Counter(st[s]["instances"]) for s in ratios}
labels = {i: [(B.CID[b["cls"]], (b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2,
               b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]) for b in per_img[i] if not b["small"]] for i in keep}
total = Counter({k: sum(have[s][k] for s in ratios) for k in B.NAMES})
total.update(B.NAMES[r[0]] for i in keep for r in labels[i])
rows = []
for i in keep:
    c = Counter(B.NAMES[r[0]] for r in labels[i])
    s = max(ratios, key=lambda s: sum((ratios[s] * total[k] - have[s][k]) / (ratios[s] * total[k]) for k in c))
    have[s].update(c)
    import shutil
    shutil.copy2(os.path.join(D, "_all", "images", i + ".jpg"), os.path.join(D, s, "images", i + ".jpg"))
    open(os.path.join(D, s, "labels", i + ".txt"), "w").write("".join("%d %.6f %.6f %.6f %.6f\n" % r for r in labels[i]))
    rows.append([i, info[i]["file_name"], info[i]["width"], info[i]["height"], s])
with open(os.path.join(D, "image_sources.csv"), "a", newline="") as f:
    csv.writer(f).writerows(rows)
with open(os.path.join(D, "added_whiteboard_images.txt"), "w") as f:
    f.write("\n".join(r[4] + "/" + r[0] for r in rows) + "\n")
print("added", len(rows), {s: sum(1 for r in rows if r[4] == s) for s in ratios})
