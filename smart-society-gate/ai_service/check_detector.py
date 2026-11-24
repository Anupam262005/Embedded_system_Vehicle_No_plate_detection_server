"""Check whether a YOLO weights file finds the number plate.

Usage (run from your project root, inside the .venv):
    python check_detector.py ai_service/models/best.pt photo1.jpg photo2.jpg
    python check_detector.py old_best.pt new_best.pt --imgs photo1.jpg   (compare two weights)

For every image it prints each box (confidence, size) and saves:
    detcheck_<weights>_<image>.jpg   -> image with the boxes drawn
    detcheck_<weights>_<image>_crop0.png -> the best plate crop (this is what the OCR receives)
"""
import os
import sys

import cv2
from ultralytics import YOLO


def run(weights, images):
    model = YOLO(weights)
    wname = os.path.splitext(os.path.basename(weights))[0] + f"_{os.path.getsize(weights) // 1_000_000}MB"
    print(f"\n=== {weights} ({os.path.getsize(weights):,} bytes) classes={model.names} ===")
    for path in images:
        img = cv2.imread(path)
        if img is None:
            print(f"{path}: cannot read image")
            continue
        H, W = img.shape[:2]
        # conf=0.05 so weak detections are visible too; the service itself uses DET_CONF_MIN (0.25)
        res = model(img, conf=0.05, imgsz=640, verbose=False)[0]
        boxes = sorted(((b.xyxy[0].tolist(), float(b.conf[0])) for b in res.boxes), key=lambda x: -x[1])
        print(f"\n{path}  ({W}x{H})  -> {len(boxes)} box(es)")
        out = img.copy()
        for i, ((x1, y1, x2, y2), conf) in enumerate(boxes[:5]):
            frac = (x2 - x1) / W
            print(f"  #{i}: conf={conf:.3f}  box=({int(x1)},{int(y1)})-({int(x2)},{int(y2)})  "
                  f"size={int(x2 - x1)}x{int(y2 - y1)}px  width={frac:.0%} of image"
                  f"{'  <-- below 0.25, service would ignore it' if conf < 0.25 else ''}")
            color = (0, 200, 0) if i == 0 else (0, 140, 255)
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
            cv2.putText(out, f"{conf:.2f}", (int(x1), max(int(y1) - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            if i == 0:
                cv2.imwrite(f"detcheck_{wname}_{os.path.basename(path)}_crop0.png",
                            img[max(int(y1), 0):int(y2), max(int(x1), 0):int(x2)])
        stem = os.path.basename(path)
        cv2.imwrite(f"detcheck_{wname}_{stem}.jpg", out)
    print()


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) < 2:
        print(__doc__)
        sys.exit(1)
    weights = [a for a in args if a.lower().endswith(".pt")]
    images = [a for a in args if not a.lower().endswith(".pt") and a != "--imgs"]
    for w in weights:
        run(w, images)