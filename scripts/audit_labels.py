"""Visual label audit: draw boxes on a random sample of images (all splits) in grids for manual review.
Usage: python audit_labels.py <project_dir> [n_images]"""
import glob, os, random, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
PROJ = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
NAMES = ["fire_extinguisher", "whiteboard", "projector"]; COL = ["#d62a2a", "#2a78d6", "#1fa37a"]
imgs = sorted(glob.glob(os.path.join(PROJ, "dataset", "*", "images", "*.jpg")))
imgs = [p for p in imgs if os.sep + "_all" + os.sep not in p]
random.seed(123); sample = random.sample(imgs, N)
out = os.path.join(PROJ, "results", "label_audit"); os.makedirs(out, exist_ok=True)
for g in range(0, N, 12):
    fig, axs = plt.subplots(3, 4, figsize=(16, 10))
    for k, (a, p) in enumerate(zip(axs.flat, sample[g:g + 12])):
        im = Image.open(p); W, H = im.size; a.imshow(im); a.axis("off"); a.set_title(f"#{g+k} {os.path.basename(p)[:8]}", fontsize=8)
        for l in open(p.replace("images", "labels")[:-4] + ".txt"):
            c, x, y, w, h = l.split(); c = int(c); x, y, w, h = map(float, (x, y, w, h))
            a.add_patch(Rectangle(((x-w/2)*W, (y-h/2)*H), w*W, h*H, fill=False, ec=COL[c], lw=2))
            a.text((x-w/2)*W, (y-h/2)*H, NAMES[c], color="white", fontsize=7, bbox=dict(fc=COL[c], ec="none", pad=1))
    fig.tight_layout(); fig.savefig(os.path.join(out, f"audit_{g//12}.jpg"), dpi=70); plt.close(fig)
print("ok")
