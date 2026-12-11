// Builds BAI201_Technical_Report.docx from text_static.js, text_results.js and the result files.
const fs = require("fs"), path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, ImageRun, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, LevelFormat, PageBreak, Footer, PageNumber, TableOfContents,
} = require("docx");

const P = path.resolve(__dirname, "..");
const R = (f) => path.join(P, "results", f);
const S = require("./text_static.js");
const D = require("./text_results.js");
const M = JSON.parse(fs.readFileSync(R("metrics.json")));
const ST = JSON.parse(fs.readFileSync(path.join(P, "dataset", "split_stats.json")));
const NAMES = ["fire_extinguisher", "whiteboard", "projector"];
const FONT = "Times New Roman";

// ---------- helpers ----------
const run = (t, o = {}) => new TextRun({ text: t, font: FONT, size: 24, ...o });
function para(text, o = {}) {
  // **bold** segments supported
  const parts = String(text).split(/(\*\*[^*]+\*\*)/).filter(Boolean)
    .map((s) => s.startsWith("**") ? run(s.slice(2, -2), { bold: true }) : run(s));
  return new Paragraph({ children: parts, spacing: { after: 140, line: 300 }, alignment: AlignmentType.JUSTIFIED, ...o });
}
const bullet = (t) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 80, line: 290 },
  children: String(t).replace(/^• /, "").split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((s) => s.startsWith("**") ? run(s.slice(2, -2), { bold: true }) : run(s)) });
const body = (arr, o = {}) => arr.map((t) => t.startsWith("• ") ? bullet(t) : para(t, o));
const LEFT = { alignment: AlignmentType.LEFT };
const lead = ([h, t]) => new Paragraph({ spacing: { after: 140, line: 300 }, alignment: AlignmentType.JUSTIFIED, children: [run(h + " ", { bold: true }), run(t)] });
const h1 = (t, newPage = false) => new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: newPage, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
let figN = 0, tabN = 0;
function img(file, widthIn, caption) {
  const buf = fs.readFileSync(file);
  // read PNG/JPG size
  let w, h;
  if (buf[0] === 0x89) { w = buf.readUInt32BE(16); h = buf.readUInt32BE(20); }
  else { let i = 2; while (i < buf.length) { const m = buf[i + 1], len = buf.readUInt16BE(i + 2); if (m >= 0xc0 && m <= 0xc3) { h = buf.readUInt16BE(i + 5); w = buf.readUInt16BE(i + 7); break; } i += 2 + len; } }
  const W = widthIn * 96, H = W * h / w;
  figN++;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: buf[0] === 0x89 ? "png" : "jpg", data: buf, transformation: { width: W, height: H } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [run(`Figure ${figN}. `, { bold: true, size: 20 }), run(caption, { italics: true, size: 20 })] }),
  ];
}
const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(rows, widths, caption, opts = {}) {
  tabN++;
  const total = widths.reduce((a, b) => a + b, 0);
  const t = new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
    rows: rows.map((r, i) => new TableRow({ tableHeader: i === 0, children: r.map((c, j) => new TableCell({
      borders, width: { size: widths[j], type: WidthType.DXA }, margins: { top: 50, bottom: 50, left: 90, right: 90 },
      shading: i === 0 ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : (opts.boldLast && i === rows.length - 1 ? { fill: "F2F2F2", type: ShadingType.CLEAR, color: "auto" } : undefined),
      children: [new Paragraph({ alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
        children: [run(String(c), { size: 20, bold: i === 0 || (opts.boldLast && i === rows.length - 1) })] })],
    })) })),
  });
  return [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 80 }, keepNext: true,
    children: [run(`Table ${tabN}. `, { bold: true, size: 20 }), run(caption, { italics: true, size: 20 })] }), t, new Paragraph({ spacing: { after: 120 }, children: [] })];
}
const f3 = (x) => (x * 1).toFixed(3);
const pct = (x) => (x * 100).toFixed(1) + "%";

// ---------- dynamic tables ----------
const lab = { train: "Training", val: "Development", test: "Test" };
const splitRows = [["Class", "Split", "Images", "Instances", "% of class instances"]];
for (const n of NAMES) {
  const tot = ["train", "val", "test"].reduce((a, s) => a + (ST[s].instances[n] || 0), 0);
  for (const s of ["train", "val", "test"]) splitRows.push([n, lab[s], ST[s].images[n] || 0, ST[s].instances[n] || 0, pct((ST[s].instances[n] || 0) / tot)]);
  splitRows.push([n, "Total", "", tot, "100%"]);
}
const totImg = ["train", "val", "test"].reduce((a, s) => a + ST[s].n_images, 0);
const totInst = ["train", "val", "test"].reduce((a, s) => a + Object.values(ST[s].instances).reduce((x, y) => x + y, 0), 0);
splitRows.push(["All classes", "Train / Dev / Test", `${ST.train.n_images} / ${ST.val.n_images} / ${ST.test.n_images}`, totInst, `${totImg} images`]);

const dev = M.dev, chosen = M.chosen_model;
const devRows = [["Model", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95", "Best conf. (max F1)", "Inference ms/img (CPU)"]];
for (const [k, v] of Object.entries(dev)) devRows.push([k.replace("_campus", "") + (k === chosen ? " (chosen)" : ""), f3(v.precision), f3(v.recall), f3(v.mAP50), f3(v.mAP50_95), `${v.best_conf.toFixed(2)} (F1 ${v.best_f1.toFixed(2)})`, v.speed_ms.inference.toFixed(1)]);
const T = M.test;
const testRows = [["Class", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"]];
for (const n of NAMES) { const c = T.per_class[n]; testRows.push([n, f3(c.precision), f3(c.recall), f3(c.mAP50), f3(c.mAP50_95)]); }
testRows.push(["All (overall)", f3(T.precision), f3(T.recall), f3(T.mAP50), f3(T.mAP50_95)]);
const cmL = T.cm_labels;
const cmRows = [["Predicted \\ True", ...cmL]];
T.confusion_matrix_at_conf.forEach((r, i) => cmRows.push([cmL[i], ...r.map((x) => Math.round(x))]));


// ---------- document ----------
const children = [];
// title page
children.push(
  new Paragraph({ spacing: { before: 600, after: 300 }, alignment: AlignmentType.CENTER,
    children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(__dirname, "cud_logo.png")), transformation: { width: 170, height: 170 }, altText: { title: "CUD logo", description: "Canadian University Dubai logo", name: "cud_logo" } })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 }, children: [run("BAI 201 – Introduction to Artificial Intelligence", { size: 28 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [run("Computer Vision Object Detection", { size: 40, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [run("AI-Based Smart Campus Detection System", { size: 32 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 900 }, children: [run("Theme 1: Campus Infrastructure Detection (fire extinguisher, whiteboard, projector)", { size: 26, italics: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [run("Technical Report", { size: 26, bold: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [run("Group members: Abderrahmane Gherbaoui (20240005995), Thaer Othman (20250007014), Mehdi Guidoum (20250007423), Shohrukh Soliev (20250006956)", { size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [run("Instructor: Dr. Najla Al Futaisi", { size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: [run("Submission date: 12 December 2026", { size: 24 })] }),
  new Paragraph({ children: [new PageBreak()] }),
);
// abstract + toc
children.push(h1("Abstract"), ...body(D.abstract));
children.push(new Paragraph({ spacing: { before: 200, after: 120 }, children: [run("Contents", { bold: true, size: 28 })] }),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }));

// 1
children.push(h1("1. Introduction & Problem Definition"), ...body(S.intro));
// 2
children.push(h1("2. Literature Review"), ...S.lit.map(lead), para(S.litSummary));
// 3
children.push(h1("3. Dataset"));
children.push(h2("3.1 Source and licence"), ...body(D.dataSource));
children.push(h2("3.2 Selection, cleaning and annotation checks"), ...body(D.dataCleaning));
children.push(...img(R("dataset_samples.png"), 6.3, "Random training images with their bounding boxes after cleaning (red = fire extinguisher, blue = whiteboard, green = projector)."));
children.push(h2("3.3 Per-class split"), ...body(D.dataSplit));
children.push(...table(splitRows, [1700, 1800, 1500, 1500, 2300], "Images and annotated instances per class in each set (an image is counted once for every class it contains).", { boldLast: true }));
children.push(...img(R("class_instances.png"), 4.8, "Annotated instances per class, stacked by split. Every class is above the 300-instance minimum."));
// 4
children.push(h1("4. Methodology & Implementation"));
children.push(h2("4.1 System pipeline"), para(S.methodPipeline), ...img(R("pipeline.png"), 6.5, "System pipeline: data, training, evaluation and inference stages."));
children.push(h2("4.2 Model selection and justification"), ...body(S.modelChoice));
children.push(...table([
  ["Model", "Type", "COCO mAP@0.5:0.95", "Speed", "Fit for this project"],
  ["Faster R-CNN R50-FPN", "Two-stage", "≈37–40", "Slow (≈5–20 fps GPU)", "Most accurate on small objects; too slow to train on CPU or run on edge devices"],
  ["SSD300 (VGG16)", "One-stage", "≈23–25", "Fast", "Fast, but weakest accuracy, older design"],
  ["RetinaNet R50-FPN", "One-stage + focal loss", "≈36–39", "Medium", "Good accuracy, heavier than YOLOv8n/s"],
  ["YOLOv8n / YOLOv8s", "One-stage, anchor-free", "37.3 / 44.9", "Very fast (real time on CPU-class edge HW for n)", "Best speed/accuracy, pre-trained, one tool for train/val/predict → chosen"],
], [1900, 1500, 1500, 1700, 2700], "Detector options from the brief (COCO figures from the original papers and the Ultralytics documentation)."));
children.push(h2("4.3 Preprocessing and data augmentation"), ...body(S.preprocessing));
children.push(h2("4.4 Training setup"), ...body(D.training));
children.push(...table(D.trainTable, [3000, 5600], "Key training settings (identical for both model sizes)."));
children.push(h2("4.5 Tuning on the development set"), ...body(D.tuning));
children.push(h2("4.6 Inference on new images"), para(S.inference));
// 5
children.push(h1("5. Results"));
children.push(h2("5.1 Training and validation loss curves"), ...body(D.lossText));
for (const k of [chosen]) children.push(...img(R(`loss_${k}.png`), 6.5, `${k.replace("_campus", "")}: training and validation (development-set) box, classification and DFL losses per epoch.`));
children.push(...img(R(`map_${chosen}.png`), 3.8, `${chosen.replace("_campus", "")}: development-set mAP per epoch.`));
children.push(h2("5.2 Development-set results (tuning)"), ...body(D.devText));
children.push(...table(devRows, [1700, 1050, 1000, 1050, 1250, 1500, 1350], "Overall development-set metrics for both trained models."));
if (fs.existsSync(R("dev_BoxF1_curve.png"))) children.push(...img(R("dev_BoxF1_curve.png"), 3.8, "F1 score against confidence threshold on the development set (chosen model); the threshold at the peak of the all-classes curve is used for inference."));
children.push(h2("5.3 Test-set results (final, official)"), ...body(D.testText));
children.push(...table(testRows, [2200, 1600, 1600, 1600, 1600], `Test-set metrics, overall and per class (${chosen.replace("_campus", "")}, evaluated once).`, { boldLast: true }));
children.push(...table(cmRows, [1800, ...cmL.map(() => 1700)], `Test-set confusion matrix at the operating threshold (counts; rows = predicted class, columns = true class; confidence ≥ ${T.cm_conf.toFixed(2)}, IoU ≥ 0.5).`));
children.push(...img(R("test_confusion_matrix_at_threshold.png"), 5.6, "Test-set confusion matrix at the operating threshold: counts (left) and normalised by true class (right)."));
children.push(...img(R("test_BoxPR_curve.png"), 3.8, "Precision–recall curves per class on the test set."));
children.push(...body(D.cmText));
const appendixB = [];
const rev_n = fs.existsSync(R("campus_review.csv")) ? fs.readFileSync(R("campus_review.csv"), "utf8").split(/\r?\n/).filter((l) => l.trim()).length - 1 : 0;
children.push(h2("5.4 Unseen campus-image check"), ...body(D.campusText, LEFT));
if (fs.existsSync(R("campus_review.csv"))) {
  const rows = [["#", "Object in photo", "Model output (conf.)", "Verdict", "Note"]];
  fs.readFileSync(R("campus_review.csv"), "utf8").trim().split(/\r?\n/).slice(1).forEach((l) => {
    const c = l.match(/("([^"]|"")*"|[^,]*)(,|$)/g).map((x) => x.replace(/,$/, "").replace(/^"|"$/g, "").replace(/""/g, '"'));
    rows.push([String(parseInt(c[0].split("_")[1])), c[1], c[2], c[3].replace("+FP", " + false box"), c[4]]);
  });
  appendixB.push(...table(rows, [500, 1700, 2100, 1500, 3200], "Manual review of every unseen campus photo."));
  children.push(...img(R("campus_grid.png"), 6.3, "Predictions on all " + rev_n + " unseen campus photos (threshold " + T.cm_conf.toFixed(2) + ", 384 px; boxes show class and confidence). The projected web page in photo 20 is blurred for privacy."));
}
children.push(...body(D.campusAnalysis));
// 6
children.push(h1("6. Discussion"), ...D.discussion.map((x) => Array.isArray(x) ? lead(x) : para(x)));
// 7
children.push(h1("7. Ethical Reflection & Societal Impact"), para(S.ethicsIntro), ...S.ethics.map(lead));
// 8
children.push(h1("8. Real-World Implementation & Future Trends"), ...S.deploy.map(lead));
// 9
children.push(h1("9. Conclusions"), ...body(D.conclusion));
// 10
children.push(h1("10. References", true));
for (const r of D.references) children.push(new Paragraph({ spacing: { after: 120, line: 280 }, indent: { left: 720, hanging: 720 },
  children: r.split(/(\*[^*]+\*)/).filter(Boolean).map((s) => s.startsWith("*") ? run(s.slice(1, -1), { italics: true }) : run(s)) }));
// appendix
children.push(h1("Appendix A. Deliverables and code repository", true), ...body(D.appendix, LEFT));
children.push(h1("Appendix B. Additional results", true));
for (const k of Object.keys(dev).filter((k) => k !== chosen)) children.push(...img(R(`loss_${k}.png`), 6.5, `${k.replace("_campus", "")} (not chosen): training and validation (development-set) box, classification and DFL losses per epoch.`));
children.push(...appendixB);

const doc = new Document({
  creator: "BAI201 Group", title: "AI-Based Smart Campus Detection System",
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 320, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: "2F5496" }, paragraph: { spacing: { before: 220, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] }] },
  features: { updateFields: true },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(__dirname, "BAI201_Technical_Report.docx"), b); console.log("report written"); });
