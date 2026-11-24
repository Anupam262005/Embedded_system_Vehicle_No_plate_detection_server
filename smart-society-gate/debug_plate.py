# """Find out WHICH stage fails for a plate photo, and draw the YOLO boxes in the terminal.

# Stages checked (in order):
#   1. DETECTOR  - does YOLO find a box?  how confident?  is it below DET_CONF_MIN?
#   2. CROP      - is the crop big / bright / sharp enough for OCR?
#   3. TIDY      - did tidy_plate_crop() isolate the characters?
#   4. OCR       - what does EasyOCR read in every pass (recognize / readtext / variants)?
#   5. CLEANUP   - raw text -> clean_plate() -> valid Indian format? known state code?
#   6. REGISTRY  - (optional) does it match a plate in vehicles.csv, exact or fuzzy?

# Usage (project root, inside .venv):
#     python debug_plate.py photo.jpg
#     python debug_plate.py photo1.jpg photo2.jpg --expect UP70AB1234
#     python debug_plate.py photo.jpg --weights ai_service/models/best.pt --csv vehicles.csv
#     python debug_plate.py photo.jpg --width 120        # terminal preview width in characters
#     python debug_plate.py photo.jpg --no-preview       # skip terminal image

# Outputs go to ./debug_out/ : annotated image, raw crop, tidy crop, every OCR variant.
# """
# import argparse
# import csv
# import os
# import shutil
# import sys

# import cv2
# import numpy as np

# # ---------------------------------------------------------------- terminal image
# def show_in_terminal(img, max_width=None, title=""):
#     """Draw an image in the terminal using ANSI true-colour half-blocks (no extra packages).
#     Works in Windows Terminal, VS Code terminal, iTerm2, GNOME Terminal, macOS Terminal (256 fallback not needed on modern ones)."""
#     if img.ndim == 2:                                     # grayscale -> 3 channels
#         img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
#     cols = shutil.get_terminal_size((100, 30)).columns
#     width = min(max_width or cols - 2, cols - 2)
#     h, w = img.shape[:2]
#     new_w = width
#     new_h = max(int(h * new_w / w) // 2 * 2, 2)          # even number of pixel rows
#     small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
#     if title:
#         print(f"\n--- {title} ({w}x{h}) ---")
#     out = []
#     for y in range(0, new_h, 2):
#         line = []
#         for x in range(new_w):
#             b1, g1, r1 = small[y, x]
#             b2, g2, r2 = small[y + 1, x]
#             line.append(f"\x1b[38;2;{r1};{g1};{b1}m\x1b[48;2;{r2};{g2};{b2}m▀")
#         out.append("".join(line) + "\x1b[0m")
#     print("\n".join(out))


# # ---------------------------------------------------------------- helpers
# def load_registered(csv_path):
#     if not csv_path or not os.path.isfile(csv_path):
#         return []
#     with open(csv_path, newline="", encoding="utf-8") as f:
#         return [row["plate_number"] for row in csv.DictReader(f)]


# def draw_box(img, box, label, color, thick=3):
#     x1, y1, x2, y2 = map(int, box)
#     cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
#     (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
#     ty = max(y1 - 6, th + 6)
#     cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 6, ty + 4), color, -1)
#     cv2.putText(img, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)


# def verdict(ok, msg_ok, msg_bad):
#     return f"  [{'OK  ' if ok else 'FAIL'}] {msg_ok if ok else msg_bad}"


# # ---------------------------------------------------------------- main per-image debug
# def debug_image(path, reader, pr, det_min, imgsz, expect, registered, width, preview, outdir):
#     img = cv2.imread(path)
#     if img is None:
#         print(f"\n{path}: cannot read image")
#         return
#     H, W = img.shape[:2]
#     stem = os.path.splitext(os.path.basename(path))[0]
#     print("\n" + "=" * 78)
#     print(f"IMAGE: {path}  ({W}x{H})" + (f"   expected: {expect}" if expect else ""))
#     print("=" * 78)

#     # ---------------- 1. DETECTOR
#     if reader.model is None:
#         print("  [FAIL] No YOLO weights loaded -> OCR-only fallback mode (detector not used)")
#         return
#     res = reader.model(img, conf=0.05, imgsz=imgsz, verbose=False)[0]
#     boxes = sorted(((b.xyxy[0].tolist(), float(b.conf[0])) for b in res.boxes), key=lambda x: -x[1])
#     print(f"\n[1] DETECTOR   imgsz={imgsz}  service threshold DET_CONF_MIN={det_min}")
#     if not boxes:
#         print("  [FAIL] YOLO found NO box even at conf=0.05  -> DETECTOR is the problem")
#         print("         Fixes: retrain with more similar photos, raise DET_IMGSZ (1280), check lighting/angle")
#         if preview:
#             show_in_terminal(img, width, "original (no detection)")
#         return

#     annotated = img.copy()
#     for i, (box, conf) in enumerate(boxes[:5]):
#         x1, y1, x2, y2 = box
#         keep = conf >= det_min
#         colour = (0, 200, 0) if (i == 0 and keep) else (0, 140, 255) if keep else (0, 0, 255)
#         draw_box(annotated, box, f"#{i} {conf:.2f}", colour)
#         print(f"  box #{i}: conf={conf:.3f}  ({int(x1)},{int(y1)})-({int(x2)},{int(y2)})  "
#               f"{int(x2-x1)}x{int(y2-y1)}px = {(x2-x1)/W:.0%} of image width"
#               f"{'' if keep else '   <-- BELOW threshold, service ignores it'}")
#     cv2.imwrite(f"{outdir}/{stem}_boxes.jpg", annotated)
#     if preview:
#         show_in_terminal(annotated, width, "YOLO boxes (green=best, orange=other, red=below threshold)")

#     best_conf = boxes[0][1]
#     print(verdict(best_conf >= det_min, f"best box conf {best_conf:.3f} >= {det_min}",
#                   f"best box conf {best_conf:.3f} < {det_min} -> DETECTOR too weak (service says NO_PLATE)"))
#     if best_conf < det_min:
#         return

#     # ---------------- 2. CROP (same padding the service uses)
#     (x1, y1, x2, y2), conf = boxes[0]
#     px, py = int((x2 - x1) * 0.08), int((y2 - y1) * 0.12)
#     x1, y1 = max(int(x1) - px, 0), max(int(y1) - py, 0)
#     x2, y2 = min(int(x2) + px, W), min(int(y2) + py, H)
#     crop = img[y1:y2, x1:x2]
#     cv2.imwrite(f"{outdir}/{stem}_crop.png", crop)
#     gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
#     ch, cw = gray.shape
#     bright = float(gray.mean())
#     sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
#     print(f"\n[2] CROP       {cw}x{ch}px  brightness={bright:.0f}  sharpness(Laplacian var)={sharp:.1f}")
#     print(verdict(cw >= pr.MIN_CROP_W and ch >= pr.MIN_CROP_H,
#                   f"size ok (min {pr.MIN_CROP_W}x{pr.MIN_CROP_H})",
#                   f"crop too SMALL (min {pr.MIN_CROP_W}x{pr.MIN_CROP_H}) -> car too far / low resolution camera"))
#     print(verdict(bright >= pr.MIN_BRIGHTNESS, "brightness ok", "crop too DARK -> add light / IR illumination"))
#     print(verdict(sharp >= pr.MIN_SHARPNESS, "sharpness ok",
#                   "crop too BLURRY -> motion blur / focus; shorten exposure, fix camera focus"))
#     if preview:
#         show_in_terminal(crop, width, "plate crop sent to OCR")
#     if cw < pr.MIN_CROP_W or ch < pr.MIN_CROP_H or bright < pr.MIN_BRIGHTNESS or sharp < pr.MIN_SHARPNESS:
#         return

#     # ---------------- 3. TIDY
#     tidy, ok, cboxes = pr.tidy_plate_crop(crop)
#     print(f"\n[3] TIDY       tidy_plate_crop applied={ok}  character blobs found={len(cboxes)}")
#     print(verdict(ok, "characters isolated", "tidy skipped (<4 character blobs) -> raw crop used; "
#                                               "OCR may read border/IND/sticker as text"))
#     work = tidy if ok else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
#     cv2.imwrite(f"{outdir}/{stem}_tidy.png", work)
#     if preview and ok:
#         show_in_terminal(work, width, "tidy crop (what OCR actually sees)")
#     h2, w2 = work.shape
#     if w2 < 400:
#         work = cv2.resize(work, None, fx=400 / w2, fy=400 / w2, interpolation=cv2.INTER_CUBIC)

#     # ---------------- 4. OCR - every pass separately
#     print(f"\n[4] OCR        (each preprocessing pass shown separately)")
#     reads = []
#     def show(name, r):
#         if not r or (len(r) > 1 and r[1] is None):
#             print(f"  {name:<22} -> (nothing read)")
#             return
#         text, mn, avg = r[0], r[1], r[2]
#         reads.append((name, text, mn, avg))
#         flag = "valid" if pr.valid_format(text) else "INVALID format"
#         print(f"  {name:<22} -> {text or '(empty)':<12} min_conf={mn:.2f} avg_conf={avg:.2f}  {flag}")

#     for tag, cand in (("recognize/plain", work), ("recognize/blur", cv2.GaussianBlur(work, (5, 5), 0))):
#         show(tag, reader._recognize_line(cand))
#     for i, v in enumerate(reader._variants(work)):
#         name = ["readtext/plain", "readtext/CLAHE", "readtext/unsharp", "readtext/Otsu"][i]
#         cv2.imwrite(f"{outdir}/{stem}_{name.replace('/', '_')}.png", v)
#         show(name, reader._ocr_once(v))
#     if not reads:
#         print("  [FAIL] EasyOCR read nothing in any pass -> OCR problem (crop is probably unreadable)")
#         return

#     # ---------------- 5. what the service would finally return
#     text, mn, avg, reason = reader._read_crop(crop)
#     print(f"\n[5] FINAL      service result: '{text}'  min_conf={mn:.2f}  avg_conf={avg:.2f}")
#     print(verdict(pr.valid_format(text), "valid Indian plate format", "format INVALID -> gateway says UNREADABLE"))
#     print(verdict(pr.state_ok(text), f"state code '{text[:2]}' known", f"state code '{text[:2]}' not in STATE_CODES"))
#     print(verdict(mn >= 0.50, f"OCR min_conf {mn:.2f} >= CONF_MIN 0.50",
#                   f"OCR min_conf {mn:.2f} < CONF_MIN 0.50 -> gateway says UNREADABLE "
#                   f"(avg_conf is {avg:.2f}; the MIN is used, one bad char drags it down)"))

#     if expect:
#         e = pr.normalize(expect)
#         if text == e:
#             print(f"  [OK  ] matches expected plate {e}")
#         else:
#             diff = "".join(("^" if a != b else " ") for a, b in zip(text.ljust(len(e)), e.ljust(len(text))))
#             print(f"  [FAIL] expected {e}\n         got      {text}\n                  {diff}")
#             raw_hits = [r for r in reads if r[1] == e]
#             if raw_hits:
#                 print(f"         but pass '{raw_hits[0][0]}' DID read it right -> voting/cleanup picked the wrong one")
#             else:
#                 print("         no OCR pass read it correctly -> OCR/crop quality problem (not cleanup)")

#     # ---------------- 6. REGISTRY
#     if registered and text:
#         from gateway.plate_match import match_registered
#         m = match_registered(text, registered)
#         print("\n[6] REGISTRY")
#         if m is None:
#             print("  [FAIL] no exact or fuzzy match in vehicles.csv")
#         else:
#             plate, cost, exact = m
#             print(f"  [OK  ] {'EXACT' if exact else f'FUZZY (cost {cost:.1f})'} match -> {plate}")
#     print(f"\n  files saved in {outdir}/  ({stem}_boxes.jpg, _crop.png, _tidy.png, per-pass images)")


# def main():
#     ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
#     ap.add_argument("images", nargs="+")
#     ap.add_argument("--weights", default=os.getenv("YOLO_WEIGHTS", "ai_service/models/best.pt"))
#     ap.add_argument("--csv", default="vehicles.csv")
#     ap.add_argument("--expect", help="true plate text, to see exactly which characters differ")
#     ap.add_argument("--width", type=int, default=100, help="terminal preview width in characters")
#     ap.add_argument("--no-preview", action="store_true")
#     ap.add_argument("--out", default="debug_out")
#     ap.add_argument("--gpu", action="store_true")
#     args = ap.parse_args()

#     sys.path.insert(0, os.getcwd())
#     from ai_service import plate_reader as pr

#     os.makedirs(args.out, exist_ok=True)
#     det_min = float(os.getenv("DET_CONF_MIN", "0.25"))
#     imgsz = int(os.getenv("DET_IMGSZ", "960"))
#     print("Loading YOLO + EasyOCR ...")
#     reader = pr.PlateReader(args.weights, det_min, args.gpu)
#     registered = load_registered(args.csv)
#     for p in args.images:
#         debug_image(p, reader, pr, det_min, imgsz, args.expect, registered,
#                     args.width, not args.no_preview, args.out)


# if __name__ == "__main__":
#     main()







"""Find out WHICH stage fails for a plate photo, and draw the YOLO boxes in the terminal.

Stages checked (in order):
  1. DETECTOR  - does YOLO find a box?  how confident?  is it below DET_CONF_MIN?
  2. CROP      - is the crop big / bright / sharp enough for OCR?
  3. TIDY      - did tidy_plate_crop() isolate the characters?
  4. OCR       - what does EasyOCR read in every pass (recognize / readtext / variants)?
  5. FINAL     - exact text the service returns + confidence checks
  6. REGISTRY  - (optional) is that exact text in vehicles.csv?

Usage (project root, inside .venv):
    python debug_plate.py photo.jpg
    python debug_plate.py photo1.jpg photo2.jpg --expect UP70AB1234
    python debug_plate.py photo.jpg --weights ai_service/models/best.pt --csv vehicles.csv
    python debug_plate.py photo.jpg --width 120        # terminal preview width in characters
    python debug_plate.py photo.jpg --no-preview       # skip terminal image

Outputs go to ./debug_out/ : annotated image, raw crop, tidy crop, every OCR variant.
"""
import argparse
import csv
import os
import shutil
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------- terminal image
def show_in_terminal(img, max_width=None, title=""):
    """Draw an image in the terminal using ANSI true-colour half-blocks (no extra packages).
    Works in Windows Terminal, VS Code terminal, iTerm2, GNOME Terminal, macOS Terminal (256 fallback not needed on modern ones)."""
    if img.ndim == 2:                                     # grayscale -> 3 channels
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cols = shutil.get_terminal_size((100, 30)).columns
    width = min(max_width or cols - 2, cols - 2)
    h, w = img.shape[:2]
    new_w = width
    new_h = max(int(h * new_w / w) // 2 * 2, 2)          # even number of pixel rows
    small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if title:
        print(f"\n--- {title} ({w}x{h}) ---")
    out = []
    for y in range(0, new_h, 2):
        line = []
        for x in range(new_w):
            b1, g1, r1 = small[y, x]
            b2, g2, r2 = small[y + 1, x]
            line.append(f"\x1b[38;2;{r1};{g1};{b1}m\x1b[48;2;{r2};{g2};{b2}m▀")
        out.append("".join(line) + "\x1b[0m")
    print("\n".join(out))


# ---------------------------------------------------------------- helpers
def load_registered(csv_path):
    if not csv_path or not os.path.isfile(csv_path):
        return []
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [row["plate_number"] for row in csv.DictReader(f)]


def draw_box(img, box, label, color, thick=3):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    ty = max(y1 - 6, th + 6)
    cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 6, ty + 4), color, -1)
    cv2.putText(img, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)


def verdict(ok, msg_ok, msg_bad):
    return f"  [{'OK  ' if ok else 'FAIL'}] {msg_ok if ok else msg_bad}"


# ---------------------------------------------------------------- main per-image debug
def debug_image(path, reader, pr, det_min, imgsz, expect, registered, width, preview, outdir):
    img = cv2.imread(path)
    if img is None:
        print(f"\n{path}: cannot read image")
        return
    H, W = img.shape[:2]
    stem = os.path.splitext(os.path.basename(path))[0]
    print("\n" + "=" * 78)
    print(f"IMAGE: {path}  ({W}x{H})" + (f"   expected: {expect}" if expect else ""))
    print("=" * 78)

    # ---------------- 1. DETECTOR
    if reader.model is None:
        print("  [FAIL] No YOLO weights loaded -> OCR-only fallback mode (detector not used)")
        return
    res = reader.model(img, conf=0.05, imgsz=imgsz, verbose=False)[0]
    boxes = sorted(((b.xyxy[0].tolist(), float(b.conf[0])) for b in res.boxes), key=lambda x: -x[1])
    print(f"\n[1] DETECTOR   imgsz={imgsz}  service threshold DET_CONF_MIN={det_min}")
    if not boxes:
        print("  [FAIL] YOLO found NO box even at conf=0.05  -> DETECTOR is the problem")
        print("         Fixes: retrain with more similar photos, raise DET_IMGSZ (1280), check lighting/angle")
        if preview:
            show_in_terminal(img, width, "original (no detection)")
        return

    annotated = img.copy()
    for i, (box, conf) in enumerate(boxes[:5]):
        x1, y1, x2, y2 = box
        keep = conf >= det_min
        colour = (0, 200, 0) if (i == 0 and keep) else (0, 140, 255) if keep else (0, 0, 255)
        draw_box(annotated, box, f"#{i} {conf:.2f}", colour)
        print(f"  box #{i}: conf={conf:.3f}  ({int(x1)},{int(y1)})-({int(x2)},{int(y2)})  "
              f"{int(x2-x1)}x{int(y2-y1)}px = {(x2-x1)/W:.0%} of image width"
              f"{'' if keep else '   <-- BELOW threshold, service ignores it'}")
    cv2.imwrite(f"{outdir}/{stem}_boxes.jpg", annotated)
    if preview:
        show_in_terminal(annotated, width, "YOLO boxes (green=best, orange=other, red=below threshold)")

    best_conf = boxes[0][1]
    print(verdict(best_conf >= det_min, f"best box conf {best_conf:.3f} >= {det_min}",
                  f"best box conf {best_conf:.3f} < {det_min} -> DETECTOR too weak (service says NO_PLATE)"))
    if best_conf < det_min:
        return

    # ---------------- 2. CROP (same padding the service uses)
    (x1, y1, x2, y2), conf = boxes[0]
    px, py = int((x2 - x1) * 0.08), int((y2 - y1) * 0.12)
    x1, y1 = max(int(x1) - px, 0), max(int(y1) - py, 0)
    x2, y2 = min(int(x2) + px, W), min(int(y2) + py, H)
    crop = img[y1:y2, x1:x2]
    cv2.imwrite(f"{outdir}/{stem}_crop.png", crop)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    ch, cw = gray.shape
    bright = float(gray.mean())
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    print(f"\n[2] CROP       {cw}x{ch}px  brightness={bright:.0f}  sharpness(Laplacian var)={sharp:.1f}")
    print(verdict(cw >= pr.MIN_CROP_W and ch >= pr.MIN_CROP_H,
                  f"size ok (min {pr.MIN_CROP_W}x{pr.MIN_CROP_H})",
                  f"crop too SMALL (min {pr.MIN_CROP_W}x{pr.MIN_CROP_H}) -> car too far / low resolution camera"))
    print(verdict(bright >= pr.MIN_BRIGHTNESS, "brightness ok", "crop too DARK -> add light / IR illumination"))
    print(verdict(sharp >= pr.MIN_SHARPNESS, "sharpness ok",
                  "crop too BLURRY -> motion blur / focus; shorten exposure, fix camera focus"))
    if preview:
        show_in_terminal(crop, width, "plate crop sent to OCR")
    if cw < pr.MIN_CROP_W or ch < pr.MIN_CROP_H or bright < pr.MIN_BRIGHTNESS or sharp < pr.MIN_SHARPNESS:
        return

    # ---------------- 3. TIDY
    tidy, ok, cboxes = pr.tidy_plate_crop(crop)
    print(f"\n[3] TIDY       tidy_plate_crop applied={ok}  character blobs found={len(cboxes)}")
    print(verdict(ok, "characters isolated", "tidy skipped (<4 character blobs) -> raw crop used; "
                                              "OCR may read border/IND/sticker as text"))
    work = tidy if ok else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(f"{outdir}/{stem}_tidy.png", work)
    if preview and ok:
        show_in_terminal(work, width, "tidy crop (what OCR actually sees)")
    h2, w2 = work.shape
    if w2 < 400:
        work = cv2.resize(work, None, fx=400 / w2, fy=400 / w2, interpolation=cv2.INTER_CUBIC)

    # ---------------- 4. OCR - every pass separately
    print(f"\n[4] OCR        (each preprocessing pass shown separately)")
    reads = []
    def show(name, r):
        if not r or (len(r) > 1 and r[1] is None):
            print(f"  {name:<22} -> (nothing read)")
            return
        text, mn, avg = r[0], r[1], r[2]
        reads.append((name, text, mn, avg))
        flag = "valid" if pr.valid_format(text) else "INVALID format"
        print(f"  {name:<22} -> {text or '(empty)':<12} min_conf={mn:.2f} avg_conf={avg:.2f}  {flag}")

    for tag, cand in (("recognize/plain", work), ("recognize/blur", cv2.GaussianBlur(work, (5, 5), 0))):
        show(tag, reader._recognize_line(cand))
    for i, v in enumerate(reader._variants(work)):
        name = ["readtext/plain", "readtext/CLAHE", "readtext/unsharp", "readtext/Otsu"][i]
        cv2.imwrite(f"{outdir}/{stem}_{name.replace('/', '_')}.png", v)
        show(name, reader._ocr_once(v))
    if not reads:
        print("  [FAIL] EasyOCR read nothing in any pass -> OCR problem (crop is probably unreadable)")
        return

    # ---------------- 5. what the service would finally return
    text, mn, avg, reason = reader._read_crop(crop)
    print(f"\n[5] FINAL      service result: '{text}'  min_conf={mn:.2f}  avg_conf={avg:.2f}")
    print(verdict(pr.valid_format(text), "text has a standard Indian plate shape",
                  "text does not have a standard plate shape -> gateway says UNREADABLE only if STRICT_FORMAT=true in .env"))
    print(verdict(mn >= 0.50, f"OCR min_conf {mn:.2f} >= CONF_MIN 0.50",
                  f"OCR min_conf {mn:.2f} < CONF_MIN 0.50 -> gateway says UNREADABLE "
                  f"(avg_conf is {avg:.2f}; the MIN is used, one bad char drags it down)"))

    if expect:
        e = pr.normalize(expect)
        if text == e:
            print(f"  [OK  ] matches expected plate {e}")
        else:
            diff = "".join(("^" if a != b else " ") for a, b in zip(text.ljust(len(e)), e.ljust(len(text))))
            print(f"  [FAIL] expected {e}\n         got      {text}\n                  {diff}")
            raw_hits = [r for r in reads if r[1] == e]
            if raw_hits:
                print(f"         but pass '{raw_hits[0][0]}' DID read it right -> voting/cleanup picked the wrong one")
            else:
                print("         no OCR pass read it correctly -> OCR/crop quality problem (not cleanup)")

    # ---------------- 6. REGISTRY (exact lookup only, same as the gateway)
    if registered and text:
        print("\n[6] REGISTRY   exact lookup of the OCR text")
        if text in {pr.normalize(r) for r in registered}:
            print(f"  [OK  ] '{text}' is registered in vehicles.csv")
        else:
            print(f"  [FAIL] '{text}' is NOT in vehicles.csv (gateway would answer DENIED_NOT_REGISTERED)")
    print(f"\n  files saved in {outdir}/  ({stem}_boxes.jpg, _crop.png, _tidy.png, per-pass images)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--weights", default=os.getenv("YOLO_WEIGHTS", "ai_service/models/best.pt"))
    ap.add_argument("--csv", default="vehicles.csv")
    ap.add_argument("--expect", help="true plate text, to see exactly which characters differ")
    ap.add_argument("--width", type=int, default=100, help="terminal preview width in characters")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--out", default="debug_out")
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    from ai_service import plate_reader as pr

    os.makedirs(args.out, exist_ok=True)
    det_min = float(os.getenv("DET_CONF_MIN", "0.25"))
    imgsz = int(os.getenv("DET_IMGSZ", "960"))
    print("Loading YOLO + EasyOCR ...")
    reader = pr.PlateReader(args.weights, det_min, args.gpu)
    registered = load_registered(args.csv)
    for p in args.images:
        debug_image(p, reader, pr, det_min, imgsz, args.expect, registered,
                    args.width, not args.no_preview, args.out)


if __name__ == "__main__":
    main()