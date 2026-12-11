// Builds one Word file per group member for the rewrite: their sections, the facts to keep,
// the current text (grey, reference only) and space for their own version.
const fs = require("fs"), path = require("path");
const { Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, BorderStyle, ShadingType } = require("docx");
const S = require("./text_static.js");
const D = require("./text_results.js");

const OUT = path.join(process.env.USERPROFILE, "Desktop", "BAI201_Report_Rewrite");
fs.mkdirSync(OUT, { recursive: true });
const FONT = "Times New Roman";
const clean = (t) => String(t).replace(/\*\*/g, "").replace(/\*/g, "");
const run = (t, o = {}) => new TextRun({ text: t, font: FONT, size: 22, ...o });
const P = (t, o = {}) => new Paragraph({ spacing: { after: 100 }, children: [run(t, o)] });
const B = (t) => new Paragraph({ bullet: { level: 0 }, spacing: { after: 40 }, children: [run(t)] });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 300, after: 120 }, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 240, after: 100 }, children: [new TextRun(t)] });
const grey = (t) => new Paragraph({ spacing: { after: 80 }, shading: { type: ShadingType.CLEAR, fill: "F2F2F2" },
  children: [run(clean(t), { color: "666666", size: 20 })] });
const isPair = (y) => Array.isArray(y) && y.length === 2 && typeof y[0] === "string" && typeof y[1] === "string" && y[0].length < 120;
const flat = (x) => typeof x === "string" ? [clean(x)] : isPair(x) ? [clean(x[0]) + " " + clean(x[1])] : x.flatMap(flat);
const box = () => [
  new Paragraph({ spacing: { before: 120, after: 60 }, children: [run("YOUR VERSION (write here in your own words):", { bold: true, color: "1F4E79" })] }),
  ...[1, 2, 3, 4].map(() => new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" } }, spacing: { after: 200 }, children: [run("")] })),
];
const disc = (names) => D.discussion.filter(([h]) => names.some((n) => h.startsWith(n)));

function section(title, facts, current, figs) {
  const out = [H2(title)];
  if (figs) out.push(P("Figures/tables in this section (keep them, write the text around them): " + figs, { italics: true }));
  out.push(P("Facts and numbers to keep:", { bold: true }), ...facts.map(B));
  out.push(P("Current text (reference only, do NOT copy it; use it to check you covered everything):", { bold: true, size: 20 }));
  out.push(...flat(current).map((t) => grey(t.replace(/^• /, "- "))));
  out.push(...box());
  return out;
}

const RULES = [
  "Write in your own words. Do not copy, paraphrase line by line or run the old text through a tool: read the facts, close the grey text, and explain it as you would to a classmate.",
  "Do NOT change any number. If a number looks wrong, ask Abderrahmane instead of changing it.",
  "Keep the section, figure and table numbers exactly as they are; other sections refer to them.",
  "Keep every citation listed for your sections, e.g. (Ren et al., 2017). Do not add new sources unless you also send the full APA reference.",
  "Keep about the same length as the current text (word target below). The whole report must stay within 20 pages.",
  "Send your text back by the agreed time as this Word file or plain text. Do not worry about layout, figures or formatting; they are added when the report is assembled.",
];

const people = [
  {
    file: "Part_A_Thaer_Intro_LitReview_Model.docx", who: "Thaer Othman", part: "A", words: "about 1,800",
    extra: "Extra job: when everyone's parts are in, read the whole report once and check that numbers match between sections.",
    secs: [
      ["Abstract (write this LAST)", [
        "About 230 words. Summarise the whole project: Theme 1, three classes (fire_extinguisher, whiteboard, projector).",
        "Dataset: 880 images, 1,159 boxes from Objects365; checked by eye; 73 wrong boxes and 84 images removed; per-class 70/15/15 split.",
        "YOLOv8n and YOLOv8s trained 40 epochs on CPU; YOLOv8s chosen on dev set (mAP@0.5:0.95 0.398 vs 0.389); threshold 0.55 at peak dev F1.",
        "Test (once): precision 0.786, recall 0.493, mAP@0.5 0.590, mAP@0.5:0.95 0.370. AP@0.5: extinguisher 0.673, whiteboard 0.649, projector 0.447.",
        "27 own campus photos: whiteboards 3 of 4, extinguishers 4 of 10, projectors 0 of 13; explained by scale and viewpoint difference.",
      ], D.abstract],
      ["1. Introduction & Problem Definition", [
        "Problem: facilities staff check equipment by walking round; slow, missing items go unnoticed.",
        "The three classes and their definitions (keep the three bullet points).",
        "AI task = supervised object detection: boxes, class labels, confidence scores; harder than classification.",
        "Link to the course (CLO-1): decision-making under uncertainty, the confidence threshold decides when to act.",
        "Why no door-sign class: no large public dataset, and 300 checked instances per class are required.",
      ], S.intro],
      ["2. Literature Review (exactly 10 works)", [
        "Keep exactly these 10 citations, one paragraph each: Ren et al., 2017; Redmon et al., 2016; Liu et al., 2016; Lin et al., 2017 (focal loss); Jocher et al., 2023; Lin et al., 2014 (COCO); Shao et al., 2019; Padilla et al., 2020; Shorten & Khoshgoftaar, 2019; Minderer et al., 2022.",
        "For each work: what it does AND how it shaped our project (the brief asks for this link).",
        "Numbers: Faster R-CNN about 5-7 fps; first YOLO 45 fps; Objects365 about 2 million images, 30 million boxes, 365 categories; dataset of 880 images.",
        "End with a short paragraph explaining why this led us to fine-tune YOLOv8 on Objects365, with Faster R-CNN as the main alternative (Section 4.2).",
      ], [S.lit, S.litSummary]],
      ["4.1 System pipeline", [
        "Four stages: data, training, evaluation, inference (Figure 3).",
        "All stages are Python scripts in the repository; run on a laptop CPU or Google Colab.",
      ], S.methodPipeline, "Figure 3"],
      ["4.2 Model selection and justification", [
        "Three needs: low-cost hardware, accurate on medium/small objects, trainable in a few hours on our hardware (laptop CPU; RTX 2050 not usable).",
        "Why not Faster R-CNN (slow), SSD / RetinaNet (older, lower accuracy for speed); why YOLOv8 (speed/accuracy, COCO weights, one tool).",
        "YOLOv8n: 3.2 M parameters, 8.7 GFLOPs. YOLOv8s: 11.2 M parameters, 28.6 GFLOPs. Choice between them made on the dev set.",
      ], S.modelChoice, "Table 2"],
      ["4.6 Inference on new images", [
        "predict_campus.py loads best_model.pt, keeps detections above the dev-set threshold, NMS at IoU 0.7.",
        "Saves each photo with boxes, labels, confidence scores, plus a CSV; same call works on a video stream.",
      ], S.inference],
      ["9. Conclusions", [
        "Short (about 110 words). What was built, final test numbers (mAP@0.5 0.590, mAP@0.5:0.95 0.370, precision 0.786, recall 0.493).",
        "Campus result and its cause (scale and viewpoint); what would make it usable (campus images, GPU training).",
      ], D.conclusion],
    ],
  },
  {
    file: "Part_B_Mehdi_Dataset_Training.docx", who: "Mehdi Guidoum", part: "B", words: "about 1,800",
    secs: [
      ["3.1 Source and licence", [
        "All 880 images from Objects365 v2 (Shao et al., 2019): about 2 million Flickr photos, 30 million boxes, 365 categories, exhaustive labels.",
        "Categories renamed: Fire Extinguisher -> fire_extinguisher, Blackboard/Whiteboard -> whiteboard, Projector -> projector. Images from the 80,000-image validation release; replaced by our own split.",
        "Official server about 20 KB/s; used two Hugging Face mirrors (jxu124, 2023; hieupth, 2024); 384 x 384 letterboxed images in ZIPs; only about 1,000 images (60 MB) downloaded instead of 80 GB.",
        "Licence: CC BY 4.0 for the annotations, each photo's copyright stays with its owner; academic use with credit allowed; image_sources.csv traces every image.",
        "Why a public dataset: 300 instances per class and 600 scenes required; wider variety than one campus. The 27 campus photos are kept out of the dataset.",
      ], D.dataSource],
      ["3.2 Selection, cleaning and annotation checks", [
        "Step 1: filtered to 3 classes; crowd boxes removed (whole image dropped); boxes under 0.2% of image (about 17 x 17 px) removed; 0.5% would leave only 274 extinguishers; 2,608 candidate images.",
        "Step 2: random (seed 42), rarest class first, until 420 instances per class -> 824 images; un-letterboxed; perceptual hash (16 x 16, Hamming <= 10) removed 10 near-duplicates.",
        "Step 3: all 814 images checked by eye on contact sheets; examples of wrong labels (menu/price boards, heads, sausages, games console, cart...); 70 boxes and 68 images removed; about 85% of changes were whiteboards.",
        "Step 4: whiteboards down to 193; added images with a whiteboard >= 1% of the image plus Board Eraser or Marker, no food; 150 added; 3 more boxes and 16 more images removed.",
        "157 logged corrections (label_corrections.csv); originals kept; boxes removed rather than redrawn and why; class definitions.",
        "Final: 880 images, 1,159 instances: 406 fire extinguishers, 355 whiteboards, 398 projectors (Figure 1).",
      ], D.dataCleaning, "Figure 1"],
      ["3.3 Per-class split", [
        "Image-level split, no image or near-duplicate in two sets; iterative stratification explained in simple words.",
        "Dev set only for early stopping, n vs s choice and threshold; test set used once.",
        "Every class meets 210/45/45; lowest count is 57 (Table 1, Figure 2).",
      ], D.dataSplit, "Table 1, Figure 2"],
      ["4.3 Preprocessing and data augmentation", [
        "Padding cropped off using original width/height (longer side 384 px); RGB; boxes converted to YOLO format (normalised 0-1).",
        "Input size 384 x 384 (larger would only enlarge the same pixels and be about 2.8 times slower on CPU).",
        "Augmentation: mosaic (off for last 10 epochs), scale +/-50%, translate +/-10%, rotate +/-5 degrees, horizontal flip 0.5, HSV h 0.015 / s 0.7 / v 0.4; why (campus lighting).",
      ], S.preprocessing],
      ["4.4 Training setup", [
        "Fine-tuned from COCO weights, all layers, Ultralytics 8.4; laptop CPU with 12 logical cores; RTX 2050 unusable (no CUDA build, slow internet); Colab notebook reproduces it.",
        "Loss = box (CIoU) + classification (binary cross-entropy) + DFL; early stopping on fitness 0.1 x mAP@0.5 + 0.9 x mAP@0.5:0.95; best.pt kept.",
      ], D.training, "Table 3"],
      ["5.1 Training and validation loss curves", [
        "Dev classification loss 4.9 -> 1.4 (YOLOv8s), mostly in the first 7 epochs; training box loss 1.58 -> 0.91; faster drop after epoch 30 (mosaic off).",
        "Dev losses level off after about epoch 33 (box about 1.37, DFL about 1.24); gap = starting to memorise the 615 training images, but no clear overfitting.",
        "Best dev mAP@0.5:0.95 at epoch 38 (YOLOv8s) and 36 (YOLOv8n); 40 epochs about right; training interrupted at epoch 35 and resumed from checkpoint.",
        "YOLOv8n curves are in Appendix B (Figure 10).",
      ], D.lossText, "Figures 4 and 5"],
    ],
  },
  {
    file: "Part_C_Abderrahmane_Results_Discussion.docx", who: "Abderrahmane Gherbaoui", part: "C", words: "about 1,850",
    secs: [
      ["4.5 Tuning on the development set", [
        "Two decisions on the dev set only: model size (higher dev mAP@0.5:0.95, rewards tight boxes) and confidence threshold (max all-classes F1 over 1,000 thresholds).",
        "40 epochs, patience 15, best.pt = epoch selection; inference size 384.",
      ], D.tuning],
      ["5.2 Development-set results (tuning)", [
        "YOLOv8s vs YOLOv8n: mAP@0.5:0.95 0.398 vs 0.389; mAP@0.5 0.641 vs 0.613; recall 0.547 vs 0.526; precision 0.708 vs 0.721.",
        "Gain from projectors (0.650 vs 0.571) and extinguishers (0.691 vs 0.662); speed 29 ms vs 11 ms per image.",
        "Threshold 0.55 at F1 peak 0.62.",
      ], D.devText, "Table 4, Figure 6"],
      ["5.3 Test-set results (final, official)", [
        "127 test images, evaluated once: precision 0.786, recall 0.493, mAP@0.5 0.590, mAP@0.5:0.95 0.370; drop of about 0.05 vs dev is normal.",
        "Per class: extinguisher AP@0.5 0.673, precision 0.918; whiteboard 0.649, AP@0.5:0.95 0.472; projector 0.447, recall 0.368.",
        "Confusion matrix recomputed at 0.55, IoU 0.5: 83 correct, 12 false positives, 93 missed (precision 87.4%, recall 47.2%); misses 30/27/36; false alarms 2/6/4; no confusion between classes.",
        "Of 12 false positives, 8 are real unlabelled objects, 4 genuine mistakes; 47% of missed extinguishers < 0.5% of image vs 22% of found ones; projectors median about 0.8%.",
      ], [D.testText, D.cmText], "Tables 5 and 6, Figures 7 and 8"],
      ["5.4 Unseen campus-image check", [
        "27 own photos (2 more left out: projected web page showed a person's photo); never used for training or tuning; run one by one at 0.55 and 384 px; reviewed by eye.",
        "Found: whiteboards 3 of 4, extinguishers 4 of 10, projectors 0 of 13; 5 false boxes (ceiling tiles x2, wall device, red valve, cut-off extinguisher edge).",
        "Why: in training, median extinguisher box 0.6% and projector 0.8% of the image; 1% / none over 10%; our close-ups 10-50%; whiteboards 44% over 10%.",
        "Shrink test (photo in middle of grey canvas 3x size): projectors 4 of 13, extinguishers 6 of 10, whiteboards dropped 3 -> 1.",
        "Viewpoint (projectors from below), CO2 extinguishers in cabinets (none detected), whiteboard at steep angle; what this means for deployment.",
      ], [D.campusText, D.campusAnalysis], "Figure 9, Table 7 (Appendix B)"],
      ["6. Discussion (all paragraphs except Limitations and Improvements)", [
        "Best/worst classes and why (shape, size, the whiteboard definition problem, projector viewing angle, not in COCO).",
        "Error analysis from the confusion matrix (93 missed vs 12 false positives; two-thirds of false positives are annotation gaps).",
        "Dev vs test close (0.641 vs 0.590; 0.398 vs 0.370) = no overfitting; YOLOv8s about 2.7 times slower than YOLOv8n.",
        "Transfer to campus; threshold for safety use (lower threshold, e.g. 70% recall; Figure 8).",
      ], disc(["Best", "Error", "Development", "Model size", "Transfer", "Choosing"])],
    ],
  },
  {
    file: "Part_D_Shohrukh_Ethics_Deployment.docx", who: "Shohrukh Soliev", part: "D", words: "about 1,650",
    extra: "This part is worth 5 of the 20 marks (ethics 3, deployment 2). The rubric rewards discussion that is specific to OUR system, not general AI ethics.",
    secs: [
      ["6. Discussion: Limitations and Improvements (two paragraphs only)", [
        "Limitations (5): CPU only (40 epochs, 384 px, two small models, one seed); single public source stored at 384 px; Objects365 labels not complete; no close-ups, CO2 extinguishers in cabinets or projectors from below; still images only, no check of pressure gauge or position.",
        "Improvements: label 200-300 campus photos; scale augmentation with large objects; GPU at 640 px or more; try YOLOv8m; complete missing labels; lower threshold for safety use.",
      ], disc(["Limitations", "Improvements"])],
      ["7. Ethical Reflection & Societal Impact", [
        "Framework: the five principles of Floridi & Cowls (2019), building on Jobin et al. (2019): beneficence, non-maleficence, autonomy, justice, explicability. Keep the 7 sub-parts and their order.",
        "Privacy: on-device processing, keep only counts, no raw video, run when rooms are empty, no person/face class; own photos in public areas, respecting signs, no faces, plates or personal data; UAE PDPL (United Arab Emirates, 2021).",
        "Safety: support, not replace, inspections required by the UAE Fire and Life Safety Code (General Command of Civil Defence, 2018).",
        "Provenance and consent: Objects365 from Flickr; CC BY 4.0 annotations, photo copyright with owners; licence is not consent; people not a target class; image_sources.csv (Gebru et al., 2021).",
        "Bias: Flickr, well-lit, East Asian/North American/European scenes; UAE extinguishers and recessed cabinets rare; risk for some buildings.",
        "Misuse (attendance, tracking, surveillance) and safeguards; accountability (development team vs facilities department); impact on students and staff (positive and negative).",
      ], [S.ethicsIntro, S.ethics]],
      ["8. Real-World Implementation & Future Trends", [
        "Deployment: edge device (Raspberry Pi 5 + Hailo-8L or Jetson Orin Nano), nightly check, counts only to a dashboard, no images leave the device; cheaper first step: phone app.",
        "Speed: YOLOv8n 8.7 GFLOPs at 640 px (about a third at 384 px); Jetson with TensorRT well over 30 fps (Ultralytics, n.d.); export to ONNX/TensorRT/INT8.",
        "Maintenance: monthly check, retrain each semester, version control, staff feedback, hardware care.",
        "Privacy constraints: privacy impact assessment by the data-protection officer; no cameras in prayer rooms, toilets, staff offices.",
        "Four model limits to fix first; extinguisher threshold lower than other classes.",
        "Future trends: cheaper edge AI chips; open-vocabulary and vision-language models (Minderer et al., 2022; Liu et al., 2024) and their privacy risk.",
      ], S.deploy],
    ],
  },
];

(async () => {
  for (const p of people) {
    const kids = [
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [run("BAI 201 Technical Report: rewrite plan", { bold: true, size: 32 })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [run(`Part ${p.part}: ${p.who}  (target length ${p.words})`, { size: 26 })] }),
      H1("Rules for everyone"), ...RULES.map(B),
      ...(p.extra ? [P(p.extra, { bold: true })] : []),
      H1("Your sections"), ...p.secs.map(([t]) => B(t)),
      P("Who does what: A Thaer (intro, literature review, model choice, conclusions, final check); B Mehdi (dataset, preprocessing, training, loss curves); C Abderrahmane (tuning, results, campus check, discussion); D Shohrukh (limitations, ethics, deployment).", { italics: true, size: 20 }),
      ...p.secs.flatMap(([t, f, c, figs]) => section(t, f, c, figs)),
    ];
    const doc = new Document({ styles: { default: { document: { run: { font: FONT } } } }, sections: [{ children: kids }] });
    fs.writeFileSync(path.join(OUT, p.file), await Packer.toBuffer(doc));
    console.log("written", p.file);
  }
})();
