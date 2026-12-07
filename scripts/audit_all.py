"""Full manual label audit: render EVERY dataset image with its boxes (numbered by
line index in the label file) into numbered grid sheets for visual review.
Findings go into dataset/label_corrections.csv, applied by apply_corrections.py.
Usage: python audit_all.py <project_dir> [list_file]"""
import glob, os, sys
from PIL import Image, ImageDraw

PROJ = sys.argv[1]
NAMES = ["fire_extinguisher", "whiteboard", "projector"]
SHORT = ["EXT", "WB", "PRJ"]
COL = ["#ff2020", "#1e6bff", "#00c060"]
T, COLS, ROWS = 360, 5, 4
out = os.path.join(PROJ, "results", "label_audit")
os.makedirs(out, exist_ok=True)
imgs = []
for s in ("train", "val", "test"):
    imgs += sorted(glob.glob(os.path.join(PROJ, "dataset", s, "images", "*.jpg")))
PREFIX = "full"
if len(sys.argv) > 2:  # optional list of split/image_id lines (e.g. the whiteboard top-up)
    want = {l.strip() for l in open(sys.argv[2]) if l.strip()}
    imgs = [p for p in imgs if p.split(os.sep)[-3] + "/" + os.path.basename(p)[:-4] in want]
    PREFIX = "added"
index = open(os.path.join(out, f"{PREFIX}_sheet_index.csv"), "w")
index.write("sheet,tile,split,image_id\n")
per = COLS * ROWS
for g in range(0, len(imgs), per):
    sheet = Image.new("RGB", (COLS * T, ROWS * (T + 18)), "white")
    d = ImageDraw.Draw(sheet)
    for k, p in enumerate(imgs[g:g + per]):
        split = p.split(os.sep)[-3]
        iid = os.path.basename(p)[:-4]
        im = Image.open(p).convert("RGB")
        W, H = im.size
        s = (T - 4) / max(W, H)
        im = im.resize((round(W * s), round(H * s)))
        x0, y0 = (k % COLS) * T + 2, (k // COLS) * (T + 18) + 18
        sheet.paste(im, (x0, y0))
        d.text((x0, y0 - 16), f"{k}: {split}/{iid}", fill="black")
        lab = os.path.join(PROJ, "dataset", split, "labels", iid + ".txt")
        for j, l in enumerate(open(lab).read().splitlines()):
            c, x, y, w, h = l.split(); c = int(c); x, y, w, h = map(float, (x, y, w, h))
            bx = [x0 + (x - w / 2) * im.width, y0 + (y - h / 2) * im.height,
                  x0 + (x + w / 2) * im.width, y0 + (y + h / 2) * im.height]
            d.rectangle(bx, outline=COL[c], width=2)
            d.rectangle([bx[0], bx[1], bx[0] + 34, bx[1] + 11], fill=COL[c])
            d.text((bx[0] + 1, bx[1]), f"{j}{SHORT[c]}", fill="white")
        index.write(f"{g // per},{k},{split},{iid}\n")
    sheet.save(os.path.join(out, f"{PREFIX}_{g // per:02d}.jpg"), quality=88)
print(len(imgs), "images on", (len(imgs) + per - 1) // per, "sheets")
