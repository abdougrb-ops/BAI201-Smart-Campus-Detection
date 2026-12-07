"""
BAI201 - Smart Campus Detection: classroom safety & teaching equipment
Build a YOLO-format dataset from the Objects365 v2 validation release
(its own split is discarded; we make our own 70/15/15 split).

Classes (Objects365 label -> our label):
  Fire Extinguisher     (186) -> fire_extinguisher
  Blackboard/Whiteboard (101) -> whiteboard
  Projector             (218) -> projector

Why Objects365: it is the only large public detection set that labels all three
classes, and every image is labelled exhaustively for all 365 categories, so an
unlabelled extinguisher/projector/board in a chosen image is rare.

Sources
  annotations : huggingface.co/datasets/jxu124/objects365 (validation parquet)
  images      : huggingface.co/datasets/hieupth/objects365_384_squared
                (letterboxed to 384x384; we crop the padding back off so every
                image has its original aspect ratio, long side 384 px). Single
                images are read out of the remote zip with HTTP Range requests.

Steps
  1. Keep boxes of our 3 classes; drop crowd boxes (iscrowd=1) and skip any image
     that has one, so no object inside a crowd box is counted as background.
  2. Drop tiny boxes (< 0.2% of image area, ~17x17 px at 384 px).
  3. Select images greedily (rarest class first) until each class has >= TARGET
     instances, then top up to >= 660 images.
  4. Fetch, un-letterbox, save; remove near-duplicates (perceptual hash).
  5. Per-class stratified 70/15/15 split at image level; data.yaml + stats.

Usage: python build_dataset.py <project_dir>
"""
import csv, io, json, os, random, shutil, sys, zipfile, concurrent.futures as cf
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from httpzip import HTTPFile

PROJ = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(PROJ, "data", "o365")
OUT = os.path.join(PROJ, "dataset")
SEED = 42
TARGET = 420
MIN_IMAGES = 660
MIN_AREA = 0.002       # ~17x17 px at 384 px; 0.5% would leave only 274 extinguishers
SIDE = 384
ZIP_URL = "https://huggingface.co/datasets/hieupth/objects365_384_squared/resolve/main/images_part{}.zip"
ZIP_PARTS = ["019", "020"]          # the val images live in these two parts

CLASSES = {"Fire Extinguisher": "fire_extinguisher", "Blackboard/Whiteboard": "whiteboard", "Projector": "projector"}
NAMES = ["fire_extinguisher", "whiteboard", "projector"]
CID = {n: i for i, n in enumerate(NAMES)}


def load_boxes():
    t = pq.read_table(os.path.join(RAW, "val.parquet"), columns=["image_info", "anns_info"]).to_pylist()
    per_img, info = {}, {}
    for r in t:
        inf = r["image_info"]
        W, H = inf["width"], inf["height"]
        boxes, crowd = [], False
        for a in r["anns_info"]:
            if a["category"] not in CLASSES:
                continue
            if a["iscrowd"]:
                crowd = True
                continue
            x0, y0, x1, y1 = a["bbox"]           # xyxy pixels
            x0, x1 = max(0, x0) / W, min(W, x1) / W
            y0, y1 = max(0, y0) / H, min(H, y1) / H
            if x1 <= x0 or y1 <= y0:
                continue
            boxes.append({"cls": CLASSES[a["category"]], "box": (x0, y0, x1, y1),
                          "small": (x1 - x0) * (y1 - y0) < MIN_AREA})
        if boxes and not crowd:
            key = "o365_%08d" % inf["id"]
            per_img[key] = boxes
            info[key] = inf
    return per_img, info


def select(per_img):
    rng = random.Random(SEED)
    ids = sorted(per_img)
    rng.shuffle(ids)
    counts, chosen, seen = Counter(), [], set()
    def take(i):
        chosen.append(i); seen.add(i)
        counts.update(b["cls"] for b in per_img[i] if not b["small"])
    avail = lambda c: sum(1 for i in ids for b in per_img[i] if b["cls"] == c and not b["small"])
    for cls in sorted(NAMES, key=avail):
        for i in ids:
            if counts[cls] >= TARGET:
                break
            # cap whiteboard-heavy images so one class cannot swamp the others
            if i not in seen and any(b["cls"] == cls and not b["small"] for b in per_img[i]):
                if cls != "whiteboard" or counts["whiteboard"] < TARGET:
                    take(i)
    for i in ids:
        if len(chosen) >= MIN_IMAGES:
            break
        if i not in seen and any(not b["small"] for b in per_img[i]) and not any(b["cls"] == "whiteboard" for b in per_img[i]):
            take(i)
    return chosen, counts


def ahash(im, n=16):
    a = np.asarray(im.convert("L").resize((n, n)), dtype=np.float32)
    return (a > a.mean()).flatten()


def main():
    img_dir = os.path.join(OUT, "_all", "images")
    os.makedirs(img_dir, exist_ok=True)
    per_img, info = load_boxes()
    print("candidate images:", len(per_img))
    chosen, counts = select(per_img)
    print("selected", len(chosen), "images; instances:", dict(counts))

    # map member names -> zip part
    zips, where = {}, {}
    for p in ZIP_PARTS:
        z = zipfile.ZipFile(io.BufferedReader(HTTPFile(ZIP_URL.format(p)), buffer_size=1 << 16))
        zips[p] = z
        for n in z.namelist():
            where[os.path.basename(n)] = (p, n)

    def fetch(i):
        dst = os.path.join(img_dir, i + ".jpg")
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            return i, True
        inf = info[i]
        fn = os.path.basename(inf["file_name"])
        if fn not in where:
            return i, False
        p, member = where[fn]
        try:
            # zipfile objects are not thread-safe: read the member's bytes directly
            # with a private cursor on the same remote file (local header -> data)
            raw = zips[p].fp.raw
            zi = zips[p].getinfo(member)
            f = HTTPFile.__new__(HTTPFile)
            f.s, f.url, f.size, f.pos = raw.s, raw.url, raw.size, 0
            f.seek(zi.header_offset)
            hdr = f.read(30)
            name_len = int.from_bytes(hdr[26:28], "little"); extra_len = int.from_bytes(hdr[28:30], "little")
            f.seek(zi.header_offset + 30 + name_len + extra_len)
            data = f.read(zi.compress_size)
            if zi.compress_type == zipfile.ZIP_DEFLATED:
                import zlib
                data = zlib.decompress(data, -15)
            im = Image.open(io.BytesIO(data)).convert("RGB")
            W, H = inf["width"], inf["height"]
            s = SIDE / max(W, H)
            w, h = round(W * s), round(H * s)
            ox, oy = (SIDE - w) // 2, (SIDE - h) // 2
            im.crop((ox, oy, ox + w, oy + h)).save(dst, quality=95)
            return i, True
        except Exception as e:
            print("fetch failed", i, e)
            return i, False

    with cf.ThreadPoolExecutor(8) as ex:
        ok = []
        for k, (i, good) in enumerate(ex.map(fetch, chosen)):
            if good:
                ok.append(i)
            if k % 50 == 0:
                print("fetched", k, "/", len(chosen), flush=True)
    print("downloaded", len(ok))

    hashes, keep = [], []
    for i in ok:
        h = ahash(Image.open(os.path.join(img_dir, i + ".jpg")))
        if any(np.count_nonzero(h != g) <= 10 for g in hashes):
            print("near-duplicate removed", i)
            continue
        hashes.append(h)
        keep.append(i)

    labels = {}
    for i in keep:
        labels[i] = [(CID[b["cls"]], (b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2,
                      b["box"][2] - b["box"][0], b["box"][3] - b["box"][1]) for b in per_img[i] if not b["small"]]

    # ---- iterative per-class stratified split at image level ----
    rng = random.Random(SEED)
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    total = Counter(NAMES[r[0]] for i in keep for r in labels[i])
    have = {s: Counter() for s in ratios}
    n_have = Counter()
    assign = {}
    order = keep[:]
    rng.shuffle(order)
    order.sort(key=lambda i: min((total[NAMES[r[0]]] for r in labels[i]), default=10 ** 9))
    for i in order:
        c = Counter(NAMES[r[0]] for r in labels[i])
        def deficit(s):
            # relative shortfall of each class this image contains, so the three
            # classes are balanced equally whatever their totals
            return sum((ratios[s] * total[k] - have[s][k]) / (ratios[s] * total[k]) for k in c)
        s = max(ratios, key=deficit)
        assign[i] = s
        have[s].update(c)
        n_have[s] += 1

    stats = {s: {"images": Counter(), "inst": Counter(), "n_img": 0} for s in ratios}
    for s in ratios:
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(OUT, s, sub), exist_ok=True)
    for i, s in assign.items():
        shutil.copy2(os.path.join(img_dir, i + ".jpg"), os.path.join(OUT, s, "images", i + ".jpg"))
        with open(os.path.join(OUT, s, "labels", i + ".txt"), "w") as f:
            for r in labels[i]:
                f.write("%d %.6f %.6f %.6f %.6f\n" % r)
        stats[s]["n_img"] += 1
        for k in set(NAMES[r[0]] for r in labels[i]):
            stats[s]["images"][k] += 1
        stats[s]["inst"].update(NAMES[r[0]] for r in labels[i])

    with open(os.path.join(OUT, "data.yaml"), "w") as f:
        f.write(f"path: {OUT.replace(os.sep, '/')}\ntrain: train/images\nval: val/images\ntest: test/images\n")
        f.write("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    with open(os.path.join(OUT, "split_stats.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "split", "images", "instances"])
        for k in NAMES:
            for s in ratios:
                w.writerow([k, s, stats[s]["images"][k], stats[s]["inst"][k]])
        for s in ratios:
            w.writerow(["ALL", s, stats[s]["n_img"], sum(stats[s]["inst"].values())])
    with open(os.path.join(OUT, "image_sources.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "objects365_file", "orig_width", "orig_height", "our_split"])
        for i, s in sorted(assign.items()):
            w.writerow([i, info[i]["file_name"], info[i]["width"], info[i]["height"], s])
    json.dump({s: {"n_images": stats[s]["n_img"], "images": stats[s]["images"], "instances": stats[s]["inst"]} for s in ratios},
              open(os.path.join(OUT, "split_stats.json"), "w"), indent=2)
    print(json.dumps({s: {"n": stats[s]["n_img"], **stats[s]["inst"]} for s in ratios}, indent=1))


if __name__ == "__main__":
    main()
