"""Manual review of the unseen campus predictions (made by predict_campus.py).
Each photo was inspected by eye; the verdicts below are our judgement of the saved
prediction images. Writes results/campus_review.csv and two grid figures for the report.
Usage: python campus_review.py <project_dir>"""
import csv, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter

P = sys.argv[1]
R = os.path.join(P, "results")
# photo number: (verdict, note)   verdict in {correct, missed}; "+FP" marks an extra wrong box
V = {
    1: ("missed+FP", "front extinguisher missed; small box on the cut-off edge of a second one"),
    2: ("missed", "close-up, extinguisher fills the frame"),
    3: ("missed", "red and black CO2 extinguishers in a cabinet with a hose reel"),
    4: ("missed", "red and black CO2 extinguishers, partly cut off"),
    5: ("missed", "close-up in cabinet"),
    6: ("correct", "slim extinguisher found; partly visible one on the left missed"),
    7: ("correct", "whiteboard"),
    8: ("correct", "whiteboard"),
    9: ("missed", "ceiling projector seen from directly below"),
    10: ("missed", "ceiling projector seen from directly below"),
    11: ("missed", "ceiling projector, close-up from below"),
    12: ("missed+FP", "projector missed; a small wall-mounted device labelled projector"),
    13: ("correct", "front extinguisher found; CO2 extinguisher behind it missed"),
    14: ("correct", "front extinguisher found; CO2 extinguisher behind it missed"),
    15: ("missed", "pole-mounted projector against a dark ceiling"),
    16: ("missed", "close-up of projector from below"),
    17: ("missed", "back of projector with cables"),
    18: ("missed", "projector against a dark open ceiling"),
    19: ("missed", "whiteboard next to a projected web page"),
    20: ("missed", "whiteboard at a steep angle, projection overlapping"),
    21: ("correct", "whiteboard next to a projected web page"),
    22: ("missed", "ceiling projector from below"),
    23: ("missed", "ceiling projector from directly below"),
    24: ("missed+FP", "projector missed; white ceiling tiles labelled whiteboard"),
    25: ("missed+FP", "projector missed; white ceiling tiles labelled whiteboard"),
    26: ("missed", "ceiling projector from below"),
    27: ("correct+FP", "extinguisher found; extra box on a small red valve"),
    28: ("missed", "extinguisher next to a hose reel in a red cabinet"),
    29: ("correct", "whiteboard"),
}
det = {}
for row in csv.DictReader(open(os.path.join(R, "campus_predictions.csv"))):
    det.setdefault(row["photo"], []).append(f'{row["class"]} {float(row["confidence"]):.2f}')
files = sorted(f for f in os.listdir(os.path.join(R, "campus_predictions")) if f.lower().endswith(".jpg"))
rows = []
for f in files:
    n = int(f.split("_")[1]); exp = f.split("_")[2][:-4]
    exp = "fire_extinguisher" if exp == "extinguisher" else exp
    v, note = V[n]
    rows.append([f, exp, "; ".join(det.get(f, [])) or "none", v, note])
with open(os.path.join(R, "campus_review.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["photo", "object_in_photo", "detections", "verdict", "note"]); w.writerows(rows)

# privacy: photo 20 shows part of a projected web page; blur the projected area
# (x range as a fraction of the width) in every figure we publish.
# Photos 19 and 21 were removed from the set because the projected page showed a person's photo.
BLUR = {20: (0.0, 0.25)}

def load(f):
    im = Image.open(os.path.join(R, "campus_predictions", f)).convert("RGB")
    n = int(f.split("_")[1])
    if n in BLUR:
        x0, x1 = int(BLUR[n][0] * im.width), int(BLUR[n][1] * im.width)
        box = (x0, 0, x1, im.height)
        im.paste(im.crop(box).filter(ImageFilter.GaussianBlur(45)), box)
    return im

def grid(sel, out, title, cols=5):
    n = len(sel); rws = (n + cols - 1) // cols
    fig, axs = plt.subplots(rws, cols, figsize=(cols * 2.2, rws * 2.25))
    for a in axs.flat: a.axis("off")
    for a, r in zip(axs.flat, sel):
        im = load(r[0]); im.thumbnail((500, 500))
        a.imshow(im); a.set_xlim(-0.5, max(im.size) - 0.5); a.set_ylim(max(im.size) - 0.5, -0.5)  # same tile size
        dx, dy = (max(im.size) - im.width) / 2, (max(im.size) - im.height) / 2
        a.images[0].set_extent((dx - 0.5, dx + im.width - 0.5, dy + im.height - 0.5, dy - 0.5))
        ok = r[3].startswith("correct")
        a.set_title(f"#{int(r[0].split('_')[1])}  {r[3].replace('+FP', ' + false box')}", fontsize=8,
                    color="#1a7f37" if ok else "#c62828")
    fig.suptitle(title, fontsize=11); fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)

grid(rows, os.path.join(R, "campus_grid.png"),
     "All unseen campus photos (green = object found, red = missed)", cols=6)
for n in BLUR:  # also blur the saved prediction files themselves
    f = next((x for x in files if int(x.split("_")[1]) == n), None)
    if f: load(f).save(os.path.join(R, "campus_predictions", f), quality=92)
for c in ("fire_extinguisher", "whiteboard", "projector"):
    s = [r for r in rows if r[1] == c]
    print(c, sum(r[3].startswith("correct") for r in s), "/", len(s))
print("false boxes:", sum("+FP" in r[3] for r in rows))
