"""Live camera demo: run the trained detector on a webcam (or phone/IP camera) feed.

    python scripts/live_camera.py                 # default webcam
    python scripts/live_camera.py --camera 1      # second camera
    python scripts/live_camera.py --camera http://192.168.1.5:8080/video   # phone IP-camera app
    python scripts/live_camera.py --conf 0.35     # lower threshold = finds more, more false alarms

Keys: q / Esc = quit, s = save a snapshot to results/live_snapshots/, + / - = raise / lower the threshold.
Privacy: frames are processed in memory only; nothing is stored unless you press s.
"""
import argparse, json, os, time
import cv2
from ultralytics import YOLO

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = json.load(open(os.path.join(PROJ, "results", "metrics.json")))
ap = argparse.ArgumentParser()
ap.add_argument("--camera", default="0", help="camera index (0, 1, ...) or stream URL")
ap.add_argument("--conf", type=float, default=M["dev"][M["chosen_model"]]["best_conf"],
                help="confidence threshold (default: the one chosen on the dev set)")
ap.add_argument("--imgsz", type=int, default=384, help="inference size (384 = training size)")
ap.add_argument("--weights", default=os.path.join(PROJ, "results", "best_model.pt"))
a = ap.parse_args()

model = YOLO(a.weights)
COL = {0: (40, 39, 214), 1: (180, 119, 31), 2: (44, 160, 44)}  # BGR: red, blue, green
src = int(a.camera) if a.camera.isdigit() else a.camera
cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) and os.name == "nt" else cv2.VideoCapture(src)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    raise SystemExit(f"Could not open camera {a.camera}. Try --camera 1, or close other apps using the camera.")

conf, fps, t0 = a.conf, 0.0, time.time()
win = "Smart Campus Detector - q to quit"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
while True:
    ok, frame = cap.read()
    if not ok:
        print("Camera stopped sending frames."); break
    r = model.predict(frame, conf=conf, imgsz=a.imgsz, verbose=False)[0]
    counts = {n: 0 for n in model.names.values()}
    for b in r.boxes:
        c = int(b.cls); x1, y1, x2, y2 = map(int, b.xyxy[0].tolist()); name = model.names[c]
        counts[name] += 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), COL[c], 3)
        label = f"{name} {float(b.conf):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), COL[c], -1)
        cv2.putText(frame, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    now = time.time(); fps = 0.9 * fps + 0.1 / max(now - t0, 1e-6); t0 = now
    panel = [f"FPS {fps:.1f}   threshold {conf:.2f}  (+/-)"] + [f"{n}: {k}" for n, k in counts.items()]
    cv2.rectangle(frame, (0, 0), (360, 30 + 28 * len(panel)), (0, 0, 0), -1)
    for i, t in enumerate(panel):
        cv2.putText(frame, t, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.imshow(win, frame)
    k = cv2.waitKey(1) & 0xFF
    if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
        break
    if k == ord("s"):
        d = os.path.join(PROJ, "results", "live_snapshots"); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, time.strftime("snap_%Y%m%d_%H%M%S.jpg")); cv2.imwrite(p, frame); print("saved", p)
    if k in (ord("+"), ord("=")): conf = min(0.95, conf + 0.05)
    if k in (ord("-"), ord("_")): conf = max(0.05, conf - 0.05)
cap.release(); cv2.destroyAllWindows()
