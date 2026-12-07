"""Builds explainer/How_It_Works.html (then printed to PDF with Edge)."""
import json, os, base64, csv
P = "C:/Users/abder/Desktop/BAI201_Project"
F = f"{P}/explainer/figs"
M = json.load(open(f"{P}/results/metrics.json"))
S = json.load(open(f"{P}/dataset/split_stats.json"))
ch = M["chosen_model"]; dev = M["dev"]; test = M["test"]
other = [k for k in dev if k != ch][0]

def img(path, cap, w=100):
    b = base64.b64encode(open(path, "rb").read()).decode()
    ext = path.rsplit(".", 1)[1].replace("jpg", "jpeg")
    return f'<figure><img src="data:image/{ext};base64,{b}" style="width:{w}%"><figcaption>{cap}</figcaption></figure>'

def pct(x): return f"{100*x:.1f}%"
def nice(k): return k.replace("_campus", "").replace("yolov8", "YOLOv8")

pc_rows = "".join(
    f"<tr><td>{c}</td><td>{v['precision']:.3f}</td><td>{v['recall']:.3f}</td><td>{v['mAP50']:.3f}</td><td>{v['mAP50_95']:.3f}</td></tr>"
    for c, v in test["per_class"].items())
dev_rows = "".join(
    f"<tr><td>{nice(k)}</td><td>{v['precision']:.3f}</td><td>{v['recall']:.3f}</td><td>{v['mAP50']:.3f}</td><td>{v['mAP50_95']:.3f}</td><td>{v['speed_ms']['inference']:.0f} ms</td></tr>"
    for k, v in dev.items())
best_cls = max(test["per_class"], key=lambda c: test["per_class"][c]["mAP50"])
worst_cls = min(test["per_class"], key=lambda c: test["per_class"][c]["mAP50"])
for k in ('train','val','test'): S[k]['ni']=S[k]['n_images']; S[k]['nt']=sum(S[k]['instances'].values())
tot=1

H = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>How the Smart Campus Detector Works</title>
<style>
@page {{ size: A4; margin: 16mm 15mm 16mm 15mm; }}
body {{ font-family: "Segoe UI", Arial, sans-serif; font-size: 10.6pt; line-height: 1.5; color: #222; }}
h1 {{ font-size: 25pt; margin: 0 0 4px; color: #123a63; }}
h2 {{ font-size: 15.5pt; color: #fff; background: #123a63; padding: 6px 12px; border-radius: 6px; margin: 26px 0 10px; page-break-after: avoid; }}
h3 {{ font-size: 12pt; color: #123a63; margin: 16px 0 4px; page-break-after: avoid; }}
figure {{ margin: 10px 0 14px; text-align: center; page-break-inside: avoid; }}
figure img {{ border: 1px solid #ddd; border-radius: 4px; }}
figcaption {{ font-size: 9pt; color: #555; margin-top: 4px; font-style: italic; }}
table {{ border-collapse: collapse; width: 100%; margin: 8px 0 12px; font-size: 9.8pt; page-break-inside: avoid; }}
th {{ background: #dbe9f6; text-align: left; }} th, td {{ border: 1px solid #bbb; padding: 4px 8px; }}
.box {{ background: #f3f7fb; border-left: 5px solid #123a63; padding: 8px 12px; margin: 10px 0; border-radius: 4px; page-break-inside: avoid; }}
.key {{ background: #fff6dd; border-left: 5px solid #e0a800; padding: 8px 12px; margin: 10px 0; border-radius: 4px; page-break-inside: avoid; }}
code, pre {{ font-family: Consolas, monospace; font-size: 9.2pt; background: #f4f4f4; }}
pre {{ padding: 8px 10px; border-radius: 4px; border: 1px solid #ddd; white-space: pre-wrap; page-break-inside: avoid; }}
.cover {{ text-align: center; padding-top: 30px; }} .sub {{ color: #555; font-size: 12pt; }}
.toc li {{ margin: 2px 0; }} .pb {{ page-break-before: always; }}
</style></head><body>

<div class="cover">
<h1>How the Smart Campus Detector Works</h1>
<div class="sub">BAI 201 project, Theme 1 (Campus Infrastructure): a plain-language guide to YOLO, bounding boxes, training and results</div>
</div>
{img(f"{P}/explainer/figs/f8_predictions.png", "The finished model at work: top row = the correct answer drawn by humans, bottom row = what our model predicted on photos it had never seen.")}
<div class="box"><b>In one sentence:</b> we taught a neural network called <b>YOLOv8</b> to look at a photo and draw a labelled box around every
<b style="color:#d62728">fire extinguisher</b>, <b style="color:#1f77b4">whiteboard</b> and <b style="color:#2ca02c">projector</b> in it, by showing it
{S['train']['ni']} example photos where humans had already drawn those boxes.</div>
<h3>Contents</h3>
<ol class="toc"><li>The big picture</li><li>Languages and tools we used</li><li>What is YOLO?</li><li>How the boxes are made</li>
<li>How the model learns (training)</li><li>How we measure if it is good</li><li>Our results</li><li>Using the model on a new photo</li><li>Glossary</li></ol>

<h2 class="pb">1. The big picture</h2>
<p>The project is a pipeline: data goes in at the top, a trained detector comes out at the bottom. Every step is a Python script you can rerun.</p>
{img("C:/Users/abder/Desktop/BAI201_How_It_Works.png", "The full pipeline, from raw data to detections on a new photo.", 78)}

<h2 class="pb">2. Languages and tools we used</h2>
<table><tr><th>Tool</th><th>Type</th><th>What we used it for</th></tr>
<tr><td><b>Python 3.13</b></td><td>Programming language</td><td>Everything to do with data and AI: downloading images, cleaning labels, training, evaluating, making charts. Python is the standard language for AI because of its huge library ecosystem.</td></tr>
<tr><td><b>PyTorch</b></td><td>Deep-learning library (Python)</td><td>The engine underneath YOLO. It stores the network's numbers (weights), does the maths on images, and computes how to adjust the weights during training.</td></tr>
<tr><td><b>Ultralytics YOLOv8</b></td><td>Object-detection library (Python)</td><td>Gives us the YOLOv8 model, the training loop, data augmentation and the metrics (precision, recall, mAP) in a few lines of code.</td></tr>
<tr><td><b>OpenCV &amp; Pillow</b></td><td>Image libraries (Python)</td><td>Reading, resizing and saving photos; drawing boxes; image filters.</td></tr>
<tr><td><b>NumPy</b></td><td>Maths library (Python)</td><td>Fast number arrays. An image is just a grid of numbers (height × width × 3 colours).</td></tr>
<tr><td><b>Matplotlib</b></td><td>Charting library (Python)</td><td>All the graphs and figures: loss curves, the confusion matrix, this guide's pictures.</td></tr>
<tr><td><b>JavaScript (Node.js) + docx</b></td><td>Programming language + library</td><td>Generating the final Word technical report automatically from our results.</td></tr>
<tr><td><b>CSV / YAML / TXT</b></td><td>Data formats</td><td>Objects365 annotations (Parquet/JSON), the dataset config <code>data.yaml</code>, one label <code>.txt</code> per image.</td></tr>
<tr><td><b>Jupyter / Google Colab</b></td><td>Notebook</td><td>A notebook version of the pipeline so it can also run on a free cloud GPU.</td></tr>
</table>
<p>The core of training is genuinely this short:</p>
<pre>from ultralytics import YOLO
model = YOLO("yolov8n.pt")                 # start from a model pre-trained on COCO
model.train(data="dataset/data.yaml",      # our 3-class dataset
            epochs=40, imgsz=640, batch=8, optimizer="AdamW", lr0=0.001)
results = model("classroom_photo.jpg")       # detect objects in a new photo</pre>
<p>Our scripts (<code>scripts/</code> folder): <code>build_dataset.py</code> (download + split), <code>audit_labels.py</code> / <code>apply_corrections.py</code> (label checking),
<code>train.py</code>, <code>evaluate.py</code>, <code>make_figures.py</code>, <code>predict_campus.py</code>.</p>

<h2 class="pb">3. What is YOLO?</h2>
<p><b>YOLO</b> stands for <b>"You Only Look Once"</b>. It is a family of object detectors first published by Joseph Redmon in 2016. Older detectors (like R-CNN)
first guessed thousands of regions that <i>might</i> contain an object, then classified each region separately: accurate but slow. YOLO instead looks at the
<b>whole image once</b> and predicts all boxes and labels in a single pass through one neural network. That makes it fast enough for live video, which is
why it is the most popular detector for real-world projects. We used <b>YOLOv8</b> (Ultralytics, 2023).</p>
<h3>3.1 A neural network made of filters</h3>
<p>YOLO is a <b>convolutional neural network (CNN)</b>. Its basic building block is a small filter (e.g. 3×3 numbers) that slides across the image and
reacts strongly to a certain pattern. The filter below reacts to vertical edges. The result is called a <b>feature map</b>.</p>
{img(f"{F}/f5_conv.png", "A hand-made 3×3 filter applied to a training image. Bright = strong response. A CNN learns thousands of such filters by itself.")}
<p>YOLOv8 stacks about 70–170 layers of these filters (depending on size). Early layers find simple things (edges, colours), deeper layers combine them into
textures, parts (shelf rows, keyboard keys, table legs) and finally whole objects. Here are real feature maps from inside our trained model:</p>
{img(f"{F}/f5b_featmaps.png", "Six channels from three depths of our trained YOLOv8. Notice the maps get smaller (coarser) but more abstract as we go deeper.")}
<h3>3.2 The three parts of YOLOv8</h3>
<table><tr><th>Part</th><th>Job</th></tr>
<tr><td><b>Backbone</b> (CSPDarknet)</td><td>Turns the 640×640 photo into feature maps, shrinking it step by step (640 → 320 → 160 → 80 → 40 → 20).</td></tr>
<tr><td><b>Neck</b> (PAN-FPN)</td><td>Mixes fine detail from shallow layers with "meaning" from deep layers, so both small and large objects can be found.</td></tr>
<tr><td><b>Head</b> (decoupled, anchor-free)</td><td>For every position on three grids, predicts (a) where a box would be and (b) how likely each class is. Box and class are predicted by separate branches.</td></tr></table>
<h3>3.3 Model sizes</h3>
<p>YOLOv8 comes in sizes n, s, m, l, x. Bigger = more filters = usually more accurate but slower. We trained the two smallest, because we trained on a laptop CPU:
<b>YOLOv8n</b> (nano, 3.2 million weights) and <b>YOLOv8s</b> (small, 11.2 million weights).</p>
<h3>3.4 Transfer learning</h3>
<p>We did not start from random numbers. Both models were first trained by Ultralytics on <b>COCO</b> (118,000 images, 80 everyday classes; none of our three classes is among them).
They already know edges, textures and object shapes; we only had to <b>fine-tune</b> them on our 3 classes. That is why a few hundred images is enough.</p>

<h2 class="pb">4. How the boxes are made</h2>
<h3>4.1 How a box is written down</h3>
<p>A box is just four numbers. In YOLO format each image has a text file with one line per object: <code>class x_center y_center width height</code>,
all as fractions of the image size. This is what the model learns to reproduce.</p>
{img(f"{F}/f1_label.png", "A training image with its human labels, and the matching label file.")}
<p>Our labels came from <b>Objects365</b>, a public dataset where humans drew the boxes. We converted them from corner coordinates to YOLO's
format, and then <b>checked every image by eye</b>, removing 73 wrong boxes and 84 images (mostly café menus, price boards and street signs wrongly called "whiteboard").</p>
<h3>4.2 How the model predicts boxes</h3>
<p>After the backbone and neck, the image is represented by three grids of cells. Each cell is responsible for objects whose centre falls inside it:</p>
{img(f"{F}/f3_grid.png", "The three prediction grids for a 640×640 input, and how one cell describes a box.")}
<p>For every cell (80×80 + 40×40 + 20×20 = <b>8,400 cells</b>), the head outputs:</p>
<ul><li><b>4 distances</b>: from the cell centre to the left, top, right and bottom edges of the box. This is called <i>anchor-free</i> prediction: YOLOv8 does not
use pre-set template boxes like older YOLO versions. (Technically each distance is predicted as a small probability distribution and its average is used: "Distribution Focal Loss".)</li>
<li><b>3 class scores</b>: one per class (fire extinguisher, whiteboard, projector), each between 0 and 1. The highest one is the box's label and its value is the <b>confidence</b>.</li></ul>
<h3>4.3 Cleaning up: confidence threshold and NMS</h3>
<p>8,400 cells means 8,400 candidate boxes, most of them useless or duplicates. Two filters turn them into the final answer:</p>
<ol><li><b>Confidence threshold</b>: throw away boxes whose best class score is low. We chose our threshold ({dev[ch]['best_conf']:.2f}) on the validation set, at the point where
precision and recall are best balanced (the highest F1 score).</li>
<li><b>Non-Maximum Suppression (NMS)</b>: many neighbouring cells find the same whiteboard. NMS keeps the highest-confidence box and deletes every other box of the same class
that overlaps it too much (IoU above 0.7, see next figure).</li></ol>
{img(f"{F}/f4_nms.png", "Real output of our model on a test image, before and after filtering.")}
<h3>4.4 IoU: how much do two boxes overlap?</h3>
<p><b>Intersection over Union (IoU)</b> is the key measurement for boxes. It is used in NMS, in training and in scoring.</p>
{img(f"{F}/f2_iou.png", "IoU from 0 (no overlap) to 1 (perfect match).")}

<h2 class="pb">5. How the model learns (training)</h2>
<h3>5.1 The data split</h3>
<table><tr><th>Set</th><th>Images</th><th>Objects</th><th>Purpose</th></tr>
<tr><td>Training (70%)</td><td>{S['train']['ni']}</td><td>{S['train']['nt']}</td><td>The model learns from these.</td></tr>
<tr><td>Validation (15%)</td><td>{S['val']['ni']}</td><td>{S['val']['nt']}</td><td>Checked after every epoch; used to choose the best model and the confidence threshold.</td></tr>
<tr><td>Test (15%)</td><td>{S['test']['ni']}</td><td>{S['test']['nt']}</td><td>Locked away and used exactly once at the end, so the final score is honest.</td></tr></table>
<p>The split is done per class (each class is 70/15/15) and per image (no photo appears in two sets), so the model is never tested on something it has seen.</p>
<h3>5.2 The training loop</h3>
<p>Training repeats the same four steps thousands of times:</p>
<div class="box"><ol style="margin:0">
<li><b>Guess:</b> feed a batch of 8 training images through the network; it outputs boxes and class scores.</li>
<li><b>Compare:</b> a <i>loss function</i> measures how wrong the guesses are compared with the human labels (one number: lower = better).</li>
<li><b>Work out blame:</b> <i>backpropagation</i> calculates, for each of the millions of weights, which direction would have made the loss smaller.</li>
<li><b>Adjust:</b> the <i>optimizer</i> (AdamW) nudges every weight a tiny step in that direction. The step size is the <i>learning rate</i> (0.001, slowly decreased over time).</li>
</ol></div>
<p>One pass over all {S['train']['ni']} training images = one <b>epoch</b> (67 batches). We trained for <b>40 epochs</b>, about 2,700 weight updates.</p>
<h3>5.3 Matching predictions to labels</h3>
<p>To compute the loss, YOLOv8 must decide which of the 8,400 predictions should be responsible for each real object. It uses a <b>Task-Aligned Assigner</b>: for each
real box it picks the cells whose predictions have both a high class score <i>and</i> a high IoU with the real box. Those cells are taught to predict that object;
all other cells are taught to say "nothing here".</p>
<h3>5.4 The three losses</h3>
<table><tr><th>Loss</th><th>Measures</th></tr>
<tr><td><b>Box loss</b> (CIoU)</td><td>How badly the predicted box overlaps the real one (based on IoU, plus centre distance and shape).</td></tr>
<tr><td><b>Class loss</b> (binary cross-entropy)</td><td>How wrong the class scores are (e.g. said "whiteboard 0.8" when it was a projection screen).</td></tr>
<tr><td><b>DFL</b> (distribution focal loss)</td><td>Fine-tunes how sharp and precise each box edge is.</td></tr></table>
<h3>5.5 Data augmentation</h3>
<p>To stop the model from simply memorising the training photos, every image is randomly changed each time it is shown: combined with 3 others (<b>mosaic</b>),
flipped, scaled, shifted, slightly rotated, and given different brightness and colour. This makes the model robust to the different lighting and angles it will meet on campus.</p>
{img(f"{F}/f6_aug.png", "Augmentation on our own (person-free) training images. The boxes are moved along with the pixels automatically.")}
<h3>5.6 Watching it learn</h3>
{img(f"{F}/f7_curves_{ch}.png", f"Training curves for {nice(ch)}, our chosen model. Losses go down; accuracy goes up and then levels off.")}
<p>If the training loss keeps falling but the validation loss starts rising, the model is <b>overfitting</b> (memorising instead of learning). That is why we keep the
weights from the epoch with the best validation score (<code>best.pt</code>), not simply the last one.</p>
<p>Training settings: image size 384×384 (the size our image copy was stored at; smaller is also faster on a CPU), batch 8, 40 epochs, AdamW optimizer, learning rate 0.001 with cosine decay, 3 warm-up epochs, early-stopping patience 15, random seed 42.
Hardware: laptop CPU only (≈ 35 min for YOLOv8n, ≈ 1.5 h for YOLOv8s).</p>

<h2 class="pb">6. How we measure if it is good</h2>
<p>A predicted box counts as a <b>true positive (TP)</b> if it has the right class and IoU ≥ 0.5 with a real box. Otherwise it is a <b>false positive (FP)</b>.
A real object with no matching prediction is a <b>false negative (FN)</b>.</p>
<table><tr><th>Metric</th><th>Formula</th><th>Plain meaning</th></tr>
<tr><td><b>Precision</b></td><td>TP / (TP + FP)</td><td>When the model draws a box, how often is it right?</td></tr>
<tr><td><b>Recall</b></td><td>TP / (TP + FN)</td><td>Of all the real objects, how many did it find?</td></tr>
<tr><td><b>F1</b></td><td>2·P·R / (P + R)</td><td>A single balance of precision and recall (used to pick our confidence threshold).</td></tr>
<tr><td><b>AP</b></td><td>area under the precision–recall curve</td><td>Precision averaged over every possible confidence threshold, for one class.</td></tr>
<tr><td><b>mAP@0.5</b></td><td>mean AP over the 3 classes</td><td>Overall score where "correct" means IoU ≥ 0.5 (roughly right place).</td></tr>
<tr><td><b>mAP@0.5:0.95</b></td><td>mAP averaged over IoU 0.50, 0.55 … 0.95</td><td>Stricter: also rewards boxes that fit the object tightly. The main COCO metric.</td></tr></table>
<p>Raising the confidence threshold gives fewer, safer boxes (higher precision, lower recall); lowering it finds more objects but with more mistakes. The F1 curve shows that trade-off:</p>
{img(f"{P}/results/dev_BoxF1_curve.png", "F1 score against confidence threshold on the validation set. We pick the peak.", 70)}
<p>The <b>confusion matrix</b> shows which classes get mixed up. "background" means an object was missed (bottom row) or a box was drawn where nothing was labelled (right column).</p>
{img(f"{P}/results/test_confusion_matrix_at_threshold.png", f"Confusion matrix on the test set at our threshold ({dev[ch]['best_conf']:.2f}). Left: counts. Right: share of each true class.", 92)}

<h2 class="pb">7. Our results</h2>
<h3>7.1 Choosing a model (validation set)</h3>
<table><tr><th>Model</th><th>Precision</th><th>Recall</th><th>mAP@0.5</th><th>mAP@0.5:0.95</th><th>Speed per image (CPU)</th></tr>{dev_rows}</table>
<p>We chose <b>{nice(ch)}</b> because it had the higher mAP@0.5:0.95 on the validation set{"" if dev[ch]['speed_ms']['inference']>dev[other]['speed_ms']['inference'] else " and is also faster"}.</p>
<h3>7.2 Final test (run once, on {S['test']['ni']} unseen images)</h3>
<table><tr><th>Class</th><th>Precision</th><th>Recall</th><th>mAP@0.5</th><th>mAP@0.5:0.95</th></tr>{pc_rows}
<tr style="font-weight:bold"><td>All classes</td><td>{test['precision']:.3f}</td><td>{test['recall']:.3f}</td><td>{test['mAP50']:.3f}</td><td>{test['mAP50_95']:.3f}</td></tr></table>
<div class="key"><b>What this means:</b> on photos it had never seen, when the model draws a box it is right about {pct(test['precision'])} of the time, and it finds about
{pct(test['recall'])} of all objects. <b>{best_cls.capitalize()}</b> is the easiest class and <b>{worst_cls}</b> the hardest. Projectors are hard because they are small, plain boxes that look
very different from each angle and resemble speakers or air-conditioning units; extinguishers have a distinctive red shape but are often tiny in the photo,
so the model is very precise on them but misses the smallest ones. Most errors are missed objects, not mix-ups between classes.</div>
{img(f"{P}/results/test_BoxPR_curve.png", "Precision–recall curve per class on the test set. The area under each curve is that class's AP.", 70)}
<h3>7.3 Why not higher?</h3>
<ul><li>Small dataset (880 images), small images (384 px) and short training (40 epochs, CPU only). Published models use tens of thousands of images and hundreds of epochs on GPUs.</li>
<li>Objects365 labels are not exhaustive: some real extinguishers and projectors in the photos have no box, so correct detections can be scored as "false positives".</li>
<li>Extinguishers and projectors are tiny in most training photos, so the smallest ones are hard to see at 384 px.</li></ul>
<h3>7.4 Our own campus photos</h3>
<p>On the 27 photos we took on campus the model found 3 of 4 whiteboards and 4 of 10 extinguishers, but none of the 13 ceiling projectors. The reason is <b>scale and viewpoint</b>:
in training, extinguishers and projectors usually cover less than 1% of the photo, while our close-ups make them fill 10–50% of it, and our projectors were shot from directly below.
When we shrank our photos so the objects looked training-sized, the model found 4 projectors and 6 extinguishers. Lesson: the training photos must look like the photos the system will really get.</p>
<p>Improvements: label a few hundred campus photos and fine-tune on them, train on a GPU at a higher resolution, and try the bigger YOLOv8m.</p>

<h2 class="pb">8. Using the model on a new photo</h2>
<pre>from ultralytics import YOLO
model = YOLO("results/best_model.pt")
results = model.predict("campus_photos/campus_08_whiteboard.jpg", imgsz=384, conf={dev[ch]['best_conf']:.2f})
results[0].show()            # shows the photo with boxes
for b in results[0].boxes:   # or read the numbers
    print(model.names[int(b.cls)], float(b.conf), b.xyxy.tolist())</pre>
<p>Inside, the steps are exactly sections 3–4: resize the photo to 384×384 → backbone → neck → head (8,400 candidate boxes) → confidence filter → NMS → final boxes
scaled back to the original photo size. On this laptop's CPU it takes about {dev[ch]['speed_ms']['inference']:.0f} ms per photo; on a GPU or an edge device like an NVIDIA Jetson
it would run in real time on a video feed.</p>
<p><b>Real campus use:</b> fire-safety audits (is every extinguisher in its place?) and an inventory of whiteboards and projectors per room. The system only detects objects;
it is not trained on people and never identifies anyone. Photos are processed on the device and not stored (privacy by design, in line with the UAE PDPL).</p>

<h2>9. Glossary</h2>
<table>
<tr><td><b>Bounding box</b></td><td>A rectangle around an object, described by 4 numbers.</td></tr>
<tr><td><b>Class</b></td><td>The type of object (fire extinguisher, whiteboard, projector).</td></tr>
<tr><td><b>Confidence</b></td><td>The model's score (0–1) for how sure it is about a box.</td></tr>
<tr><td><b>CNN</b></td><td>Convolutional neural network: a network made of sliding filters, the standard for images.</td></tr>
<tr><td><b>Weights</b></td><td>The millions of numbers inside the network that are adjusted during training. Saved in a <code>.pt</code> file.</td></tr>
<tr><td><b>Epoch</b></td><td>One full pass over the training set.</td></tr>
<tr><td><b>Batch</b></td><td>The group of images processed together before one weight update (8 here).</td></tr>
<tr><td><b>Loss</b></td><td>A number measuring how wrong the predictions are; training tries to make it small.</td></tr>
<tr><td><b>Learning rate</b></td><td>How big each weight adjustment is.</td></tr>
<tr><td><b>Overfitting</b></td><td>Memorising the training images instead of learning general patterns.</td></tr>
<tr><td><b>Transfer learning / fine-tuning</b></td><td>Starting from a model trained on a big dataset (COCO) and adapting it to a new task.</td></tr>
<tr><td><b>Augmentation</b></td><td>Randomly altering training images (flip, scale, colour, mosaic) to get more variety.</td></tr>
<tr><td><b>IoU</b></td><td>Intersection over Union: overlap between two boxes (0–1).</td></tr>
<tr><td><b>NMS</b></td><td>Non-Maximum Suppression: removes duplicate boxes for the same object.</td></tr>
<tr><td><b>mAP</b></td><td>Mean Average Precision: the standard overall accuracy score for detectors.</td></tr>
<tr><td><b>Inference</b></td><td>Using the trained model to make predictions on new images.</td></tr>
</table>
</body></html>"""
open(f"{P}/explainer/How_It_Works.html", "w", encoding="utf-8").write(H)
print("html ok")
