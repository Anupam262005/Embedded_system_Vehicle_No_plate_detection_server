# """YOLO plate detection + EasyOCR text reading (Section 5.3, 10.3).

# If ai_service/models/best.pt is missing, the reader falls back to running
# EasyOCR on the whole image. That is only for quick testing with close-up
# plate photos; use the trained best.pt for the real demo.
# """
# import os
# import re
# import threading
# import time

# import cv2
# import numpy as np

# ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
# _STANDARD = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$")
# _BH = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

# # Crop quality gates (reject before OCR -> "unreadable" instead of bad text)
# MIN_CROP_W, MIN_CROP_H = 60, 15
# MIN_BRIGHTNESS = 15
# MIN_SHARPNESS = 10.0  # variance of Laplacian
# RETRY_BELOW_CONF = 0.60  # run the extra preprocessing pass below this


# def normalize(text: str) -> str:
#     return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


# def valid_format(plate: str) -> bool:
#     return bool(_STANDARD.match(plate) or _BH.match(plate))


# def strip_ind(plate: str) -> str:
#     """Remove HSRP 'IND' marking only if what remains is a valid plate."""
#     if valid_format(plate):
#         return plate
#     for cand in (plate[3:] if plate.startswith("IND") else None,
#                  plate[:-3] if plate.endswith("IND") else None,
#                  plate.replace("IND", "", 1)):
#         if cand and valid_format(cand):
#             return cand
#     return plate


# class PlateReader:
#     def __init__(self, weights: str, det_conf_min: float = 0.25, gpu: bool = False):
#         import easyocr

#         self.det_conf_min = det_conf_min
#         self.lock = threading.Lock()  # serialize inference (NFR-PERF-2)
#         self.model = None
#         if weights and os.path.isfile(weights):
#             from ultralytics import YOLO

#             self.model = YOLO(weights)
#             print(f"[ai] YOLO weights loaded: {weights}")
#         else:
#             print(f"[ai] WARNING: '{weights}' not found -> whole-image OCR fallback mode")
#         self.ocr = easyocr.Reader(["en"], gpu=gpu)

#     @property
#     def mode(self) -> str:
#         return "yolo+easyocr" if self.model else "ocr-only-fallback"

#     def warm_up(self):
#         blank = np.full((480, 640, 3), 255, dtype=np.uint8)
#         cv2.putText(blank, "UP70AB1234", (60, 260), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
#         self.read(blank)

#     # ---------- OCR helpers ----------
#     def _ocr_once(self, img):
#         segs = self.ocr.readtext(img, allowlist=ALNUM, detail=1, paragraph=False)
#         segs = [s for s in segs if normalize(s[1])]
#         if not segs:
#             return "", None, None
#         segs = [s for s in segs if normalize(s[1]) != "IND"] or segs
#         # Order segments: two-row plates -> top row first, then left to right
#         ys = [np.mean([p[1] for p in s[0]]) for s in segs]
#         hs = [max(p[1] for p in s[0]) - min(p[1] for p in s[0]) for s in segs]
#         row_gap = max(np.median(hs) * 0.6, 1)
#         top = min(ys)
#         rows = [0 if (y - top) < row_gap else 1 for y in ys]
#         order = sorted(range(len(segs)),
#                        key=lambda i: (rows[i], min(p[0] for p in segs[i][0])))
#         text = strip_ind(normalize("".join(segs[i][1] for i in order)))
#         confs = [float(segs[i][2]) for i in order]
#         return text, min(confs), sum(confs) / len(confs)

#     def _read_crop(self, crop):
#         gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
#         h, w = gray.shape
#         if w < MIN_CROP_W or h < MIN_CROP_H:
#             return "", 0.0, 0.0, "crop too small"
#         if gray.mean() < MIN_BRIGHTNESS:
#             return "", 0.0, 0.0, "crop too dark"
#         if cv2.Laplacian(gray, cv2.CV_64F).var() < MIN_SHARPNESS:
#             return "", 0.0, 0.0, "crop too blurry"

#         if w < 300:  # upscale small plates for OCR
#             scale = 300 / w
#             gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

#         best = self._ocr_once(gray)
#         # Conditional extra pass only when first pass is weak (10.3 item 3)
#         if best[1] is None or best[1] < RETRY_BELOW_CONF or not valid_format(best[0]):
#             clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
#             alt = self._ocr_once(clahe)
#             if alt[1] is not None and (
#                 best[1] is None
#                 or (valid_format(alt[0]), alt[1]) > (valid_format(best[0]), best[1])
#             ):
#                 best = alt
#         text, min_conf, avg_conf = best
#         return text, (min_conf or 0.0), (avg_conf or 0.0), None

#     # ---------- main entry ----------
#     def read(self, img) -> dict:
#         t0 = time.perf_counter()
#         with self.lock:
#             detections = []
#             if self.model is not None:
#                 res = self.model(img, conf=self.det_conf_min, verbose=False)[0]
#                 boxes = sorted(
#                     ((b.xyxy[0].tolist(), float(b.conf[0])) for b in res.boxes),
#                     key=lambda x: -x[1],
#                 )[:3]
#                 H, W = img.shape[:2]
#                 for (x1, y1, x2, y2), conf in boxes:
#                     px, py = int((x2 - x1) * 0.04), int((y2 - y1) * 0.08)
#                     x1, y1 = max(int(x1) - px, 0), max(int(y1) - py, 0)
#                     x2, y2 = min(int(x2) + px, W), min(int(y2) + py, H)
#                     text, mn, avg, reason = self._read_crop(img[y1:y2, x1:x2])
#                     detections.append({
#                         "bbox": [x1, y1, x2, y2], "det_conf": round(conf, 4),
#                         "text": text, "ocr_conf": round(mn, 4),
#                         "ocr_conf_avg": round(avg, 4),
#                         "valid_format": valid_format(text), "reject_reason": reason,
#                     })
#             else:
#                 text, mn, avg, reason = self._read_crop(img)
#                 if text:
#                     H, W = img.shape[:2]
#                     detections.append({
#                         "bbox": [0, 0, W, H], "det_conf": None, "text": text,
#                         "ocr_conf": round(mn, 4), "ocr_conf_avg": round(avg, 4),
#                         "valid_format": valid_format(text), "reject_reason": reason,
#                     })

#         if not detections:
#             return {
#                 "plate_found": False, "plate_text": "", "detection_confidence": None,
#                 "ocr_confidence": None, "ocr_confidence_avg": None,
#                 "valid_format": False, "detections": [], "mode": self.mode,
#                 "processing_ms": int((time.perf_counter() - t0) * 1000),
#             }
#         # Prefer a valid-format read, then the highest OCR confidence
#         best = max(detections, key=lambda d: (d["valid_format"], d["ocr_conf"]))
#         return {
#             "plate_found": True,
#             "plate_text": best["text"],
#             "detection_confidence": best["det_conf"],
#             "ocr_confidence": best["ocr_conf"],          # minimum segment confidence
#             "ocr_confidence_avg": best["ocr_conf_avg"],
#             "valid_format": best["valid_format"],
#             "detections": detections,
#             "mode": self.mode,
#             "processing_ms": int((time.perf_counter() - t0) * 1000),
#         }



























# """YOLO plate detection + EasyOCR text reading (Section 5.3, 10.3).

# If ai_service/models/best.pt is missing, the reader falls back to running
# EasyOCR on the whole image. That is only for quick testing with close-up
# plate photos; use the trained best.pt for the real demo.
# """
# import os
# import re
# import threading
# import time

# import cv2
# import numpy as np

# ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
# _STANDARD = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$")
# _BH = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

# # Crop quality gates (reject before OCR -> "unreadable" instead of bad text)
# MIN_CROP_W, MIN_CROP_H = 60, 15
# MIN_BRIGHTNESS = 15
# MIN_SHARPNESS = 10.0  # variance of Laplacian
# RETRY_BELOW_CONF = 0.60
# DET_IMGSZ = int(os.getenv("DET_IMGSZ", "960"))  # larger input helps far/small plates  # run the extra preprocessing pass below this


# def normalize(text: str) -> str:
#     return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


# def valid_format(plate: str) -> bool:
#     return bool(_STANDARD.match(plate) or _BH.match(plate))


# def strip_ind(plate: str) -> str:
#     """Remove HSRP 'IND' marking only if what remains is a valid plate."""
#     if valid_format(plate):
#         return plate
#     for cand in (plate[3:] if plate.startswith("IND") else None,
#                  plate[:-3] if plate.endswith("IND") else None,
#                  plate.replace("IND", "", 1)):
#         if cand and valid_format(cand):
#             return cand
#     return plate


# STATE_CODES = set("AN AP AR AS BR CH CG DD DL DN GA GJ HR HP JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TN TR TS UK UP UA WB".split())
# TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"}
# TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "7": "T", "4": "A"}


# def fix_by_position(p: str) -> str:
#     """Indian plates are AA 00 AA 0000: fix O/0, I/1, S/5, B/8... by position."""
#     if _BH.match(p) or not 8 <= len(p) <= 10:
#         return p
#     best, best_cost = p, 99.0
#     for d in (1, 2):  # 1- or 2-digit district code
#         series = len(p) - 4 - 2 - d
#         if not 0 <= series <= 3:
#             continue
#         kinds = "L" * 2 + "D" * d + "L" * series + "D" * 4
#         out, cost = [], 0.0
#         for ch, k in zip(p, kinds):
#             if k == "D" and not ch.isdigit():
#                 if ch in TO_DIGIT:
#                     out.append(TO_DIGIT[ch]); cost += 1
#                 else:
#                     out.append(ch); cost += 2
#             elif k == "L" and not ch.isalpha():
#                 if ch in TO_LETTER:
#                     out.append(TO_LETTER[ch]); cost += 1
#                 else:
#                     out.append(ch); cost += 2
#             else:
#                 out.append(ch)
#         if series == 3:
#             cost += 1.5  # 3-letter series is rare; prefer the 2-digit district reading
#         cand = "".join(out)
#         if valid_format(cand) and cost < best_cost:
#             best, best_cost = cand, cost
#     return best


# # Letters EasyOCR commonly mixes up inside the 2-letter state code
# STATE_CONFUSE = {"H": "MN", "M": "HN", "N": "MH", "U": "VO", "V": "U", "P": "RF", "R": "P",
#                  "D": "O", "O": "DQ", "C": "G", "G": "C", "K": "X", "J": "I", "I": "JL", "L": "I"}


# def fix_state(p: str) -> str:
#     """HH -> MH etc.: only change the state code if exactly one confusable swap makes it valid."""
#     if len(p) < 2 or p[:2] in STATE_CODES or _BH.match(p):
#         return p
#     fixes = set()
#     for i in (0, 1):
#         for alt in STATE_CONFUSE.get(p[i], ""):
#             s = p[:i] + alt + p[i + 1:2]
#             if s in STATE_CODES:
#                 fixes.add(s)
#     return fixes.pop() + p[2:] if len(fixes) == 1 else p


# def clean_plate(p: str) -> str:
#     """Trim junk characters at the edges (plate border / screws) and fix confusable characters."""
#     n, cands = len(p), []
#     for cut_l in range(3):
#         for cut_r in range(3):
#             w = p[cut_l:n - cut_r]
#             if not 8 <= len(w) <= 10:
#                 continue
#             f = fix_state(fix_by_position(w))
#             if valid_format(f):
#                 subs = sum(a != b for a, b in zip(w, f))
#                 cands.append((state_ok(f), -(cut_l + cut_r + 0.7 * subs), f))
#     return max(cands)[2] if cands else p


# def state_ok(plate: str) -> bool:
#     return plate[:2] in STATE_CODES or bool(_BH.match(plate))


# def plate_score(text: str):
#     return (valid_format(text), state_ok(text))


# class PlateReader:
#     def __init__(self, weights: str, det_conf_min: float = 0.25, gpu: bool = False):
#         import easyocr

#         self.det_conf_min = det_conf_min
#         self.lock = threading.Lock()  # serialize inference (NFR-PERF-2)
#         self.model = None
#         if weights and os.path.isfile(weights):
#             from ultralytics import YOLO

#             self.model = YOLO(weights)
#             print(f"[ai] YOLO weights loaded: {weights}")
#         else:
#             print(f"[ai] WARNING: '{weights}' not found -> whole-image OCR fallback mode")
#         self.ocr = easyocr.Reader(["en"], gpu=gpu)

#     @property
#     def mode(self) -> str:
#         return "yolo+easyocr" if self.model else "ocr-only-fallback"

#     def warm_up(self):
#         blank = np.full((480, 640, 3), 255, dtype=np.uint8)
#         cv2.putText(blank, "UP70AB1234", (60, 260), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
#         self.read(blank)

#     # ---------- OCR helpers ----------
#     def _ocr_once(self, img):
#         segs = self.ocr.readtext(img, allowlist=ALNUM, detail=1, paragraph=False)
#         segs = [s for s in segs if normalize(s[1])]
#         if not segs:
#             return "", None, None
#         segs = [s for s in segs if normalize(s[1]) != "IND"] or segs
#         # Order segments: two-row plates -> top row first, then left to right
#         ys = [np.mean([p[1] for p in s[0]]) for s in segs]
#         hs = [max(p[1] for p in s[0]) - min(p[1] for p in s[0]) for s in segs]
#         row_gap = max(np.median(hs) * 0.6, 1)
#         top = min(ys)
#         rows = [0 if (y - top) < row_gap else 1 for y in ys]
#         order = sorted(range(len(segs)),
#                        key=lambda i: (rows[i], min(p[0] for p in segs[i][0])))
#         text = clean_plate(strip_ind(normalize("".join(segs[i][1] for i in order))))
#         confs = [float(segs[i][2]) for i in order]
#         return text, min(confs), sum(confs) / len(confs)

#     @staticmethod
#     def _variants(gray):
#         """Preprocessing variants; the first is always tried, the rest only if it is weak."""
#         yield gray
#         yield cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
#         blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
#         yield cv2.addWeighted(gray, 1.8, blur, -0.8, 0)  # unsharp mask
#         yield cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

#     def _read_crop(self, crop):
#         gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
#         h, w = gray.shape
#         if w < MIN_CROP_W or h < MIN_CROP_H:
#             return "", 0.0, 0.0, "crop too small"
#         if gray.mean() < MIN_BRIGHTNESS:
#             return "", 0.0, 0.0, "crop too dark"
#         if cv2.Laplacian(gray, cv2.CV_64F).var() < MIN_SHARPNESS:
#             return "", 0.0, 0.0, "crop too blurry"

#         if w < 400:  # upscale small plates for OCR
#             gray = cv2.resize(gray, None, fx=400 / w, fy=400 / w, interpolation=cv2.INTER_CUBIC)

#         reads = []  # (text, min_conf, avg_conf)
#         for i, variant in enumerate(self._variants(gray)):
#             r = self._ocr_once(variant)
#             if r[1] is not None:
#                 reads.append(r)
#             # Stop early when the first pass is already a confident valid plate
#             if i == 0 and reads and valid_format(reads[0][0]) and state_ok(reads[0][0]) \
#                     and reads[0][1] >= RETRY_BELOW_CONF:
#                 break
#         if not reads:
#             return "", 0.0, 0.0, None

#         # Vote: group identical texts; prefer valid+known state, then most votes, then confidence
#         groups = {}
#         for t, mn, avg in reads:
#             groups.setdefault(t, []).append((mn, avg))
#         def rank(t):
#             g = groups[t]
#             return (*plate_score(t), len(g), sum(a for _, a in g) / len(g))
#         text = max(groups, key=rank)
#         g = groups[text]
#         return text, max(m for m, _ in g), sum(a for _, a in g) / len(g), None

#     # ---------- main entry ----------
#     def read(self, img) -> dict:
#         t0 = time.perf_counter()
#         with self.lock:
#             detections = []
#             if self.model is not None:
#                 res = self.model(img, conf=self.det_conf_min, imgsz=DET_IMGSZ, verbose=False)[0]
#                 boxes = sorted(
#                     ((b.xyxy[0].tolist(), float(b.conf[0])) for b in res.boxes),
#                     key=lambda x: -x[1],
#                 )[:3]
#                 H, W = img.shape[:2]
#                 for (x1, y1, x2, y2), conf in boxes:
#                     px, py = int((x2 - x1) * 0.08), int((y2 - y1) * 0.12)
#                     x1, y1 = max(int(x1) - px, 0), max(int(y1) - py, 0)
#                     x2, y2 = min(int(x2) + px, W), min(int(y2) + py, H)
#                     text, mn, avg, reason = self._read_crop(img[y1:y2, x1:x2])
#                     detections.append({
#                         "bbox": [x1, y1, x2, y2], "det_conf": round(conf, 4),
#                         "text": text, "ocr_conf": round(mn, 4),
#                         "ocr_conf_avg": round(avg, 4),
#                         "valid_format": valid_format(text), "reject_reason": reason,
#                     })
#             else:
#                 text, mn, avg, reason = self._read_crop(img)
#                 if text:
#                     H, W = img.shape[:2]
#                     detections.append({
#                         "bbox": [0, 0, W, H], "det_conf": None, "text": text,
#                         "ocr_conf": round(mn, 4), "ocr_conf_avg": round(avg, 4),
#                         "valid_format": valid_format(text), "reject_reason": reason,
#                     })

#         if not detections:
#             return {
#                 "plate_found": False, "plate_text": "", "detection_confidence": None,
#                 "ocr_confidence": None, "ocr_confidence_avg": None,
#                 "valid_format": False, "detections": [], "mode": self.mode,
#                 "processing_ms": int((time.perf_counter() - t0) * 1000),
#             }
#         # Prefer a valid-format read, then the highest OCR confidence
#         best = max(detections, key=lambda d: (d["valid_format"], d["ocr_conf"]))
#         return {
#             "plate_found": True,
#             "plate_text": best["text"],
#             "detection_confidence": best["det_conf"],
#             "ocr_confidence": best["ocr_conf"],          # minimum segment confidence
#             "ocr_confidence_avg": best["ocr_conf_avg"],
#             "valid_format": best["valid_format"],
#             "detections": detections,
#             "mode": self.mode,
#             "processing_ms": int((time.perf_counter() - t0) * 1000),
#         }


# """YOLO plate detection + EasyOCR text reading.

# This service does ONE job: find the number plate with YOLO, read the characters
# with EasyOCR and return EXACTLY what was read (upper-case letters and digits only).
# It never "corrects" the text: no position fixing, no state-code checks, no
# look-alike swapping (G->6, O->0 ...). Whatever the OCR sees is what is returned.

# If ai_service/models/best.pt is missing, the reader falls back to running
# EasyOCR on the whole image (only for quick tests with close-up plate photos).
# """
# import os
# import re
# import threading
# import time

# import cv2
# import numpy as np

# ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
# _STANDARD = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$")
# _BH = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

# # Crop quality gates (reject before OCR -> "unreadable" instead of bad text)
# MIN_CROP_W, MIN_CROP_H = 60, 15
# MIN_BRIGHTNESS = 15
# MIN_SHARPNESS = 10.0  # variance of Laplacian
# RETRY_BELOW_CONF = 0.60  # try the extra OCR passes only below this min-confidence
# OCR_RECOGNIZE = os.getenv("OCR_MODE", "recognize").lower() == "recognize"  # "readtext" = old behaviour
# VERBOSE = os.getenv("AI_VERBOSE", "").lower() in ("1", "true", "yes")
# DEBUG_DIR = os.getenv("DEBUG_CROPS_DIR", "")
# DET_IMGSZ = int(os.getenv("DET_IMGSZ", "960"))  # larger input helps far/small plates


# def normalize(text: str) -> str:
#     """Upper-case and keep only A-Z / 0-9. This is the ONLY change made to the OCR text."""
#     return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


# def valid_format(plate: str) -> bool:
#     """Information only (reported in the JSON); it never changes or rejects the text here."""
#     return bool(_STANDARD.match(plate) or _BH.match(plate))


# def strip_ind(plate: str) -> str:
#     """Remove HSRP badge noise (IND, YND, ID) and border artifacts if what remains is a valid plate."""
#     if valid_format(plate):
#         return plate
#     candidates = []
#     # Strip trailing border artifacts (1 to 2 chars)
#     for i in range(1, min(3, len(plate))):
#         if valid_format(plate[:-i]):
#             candidates.append(plate[:-i])
#     # Strip leading badge (IND, YND, ID, 1ND, etc.) (1 to 4 chars)
#     for i in range(1, min(5, len(plate))):
#         if valid_format(plate[i:]):
#             candidates.append(plate[i:])
#     # Strip both
#     for left in range(1, 4):
#         for right in range(1, 3):
#             cand = plate[left:-right]
#             if valid_format(cand):
#                 candidates.append(cand)
#     if candidates:
#         # Prefer longest valid plate string (e.g. 10-character standard Indian plate)
#         candidates.sort(key=lambda c: len(c), reverse=True)
#         return candidates[0]
#     return plate


# class PlateReader:
#     def __init__(self, weights: str, det_conf_min: float = 0.25, gpu: bool = False):
#         try:
#             import torch
#             torch.set_num_threads(1)
#             torch.set_grad_enabled(False)
#         except Exception:
#             pass
#         cv2.setNumThreads(0)
#         import easyocr

#         self.det_conf_min = det_conf_min
#         self.lock = threading.Lock()  # serialize inference (NFR-PERF-2)
#         self.model = None
#         if weights and os.path.isfile(weights):
#             from ultralytics import YOLO

#             self.model = YOLO(weights)
#             print(f"[ai] YOLO weights loaded: {weights}")
#         else:
#             print(f"[ai] WARNING: '{weights}' not found -> whole-image OCR fallback mode")
#         self.ocr = easyocr.Reader(["en"], gpu=gpu)

#     @property
#     def mode(self) -> str:
#         return "yolo+easyocr" if self.model else "ocr-only-fallback"

#     def warm_up(self):
#         try:
#             import gc
#             blank = np.full((480, 640, 3), 255, dtype=np.uint8)
#             cv2.putText(blank, "UP70AB1234", (60, 260), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
#             self.read(blank)
#             gc.collect()
#         except Exception as exc:
#             print(f"[ai] warm_up skipped: {exc}")

#     # ---------- OCR helpers ----------
#     def _ocr_once(self, img):
#         segs = self.ocr.readtext(img, allowlist=ALNUM, detail=1, paragraph=False)
#         segs = [s for s in segs if normalize(s[1])]
#         if not segs:
#             return "", None, None
#         segs = [s for s in segs if normalize(s[1]) != "IND"] or segs  # drop the stand-alone HSRP 'IND' mark
#         # Order segments: two-row plates -> top row first, then left to right
#         ys = [np.mean([p[1] for p in s[0]]) for s in segs]
#         hs = [max(p[1] for p in s[0]) - min(p[1] for p in s[0]) for s in segs]
#         row_gap = max(np.median(hs) * 0.6, 1)
#         top = min(ys)
#         rows = [0 if (y - top) < row_gap else 1 for y in ys]
#         order = sorted(range(len(segs)),
#                        key=lambda i: (rows[i], min(p[0] for p in segs[i][0])))
#         text = normalize("".join(segs[i][1] for i in order))   # exactly what OCR read
#         confs = [float(segs[i][2]) for i in order]
#         if VERBOSE:
#             print(f"[ai] readtext segments={[(s[1], round(float(s[2]), 3)) for s in segs]} text={text}")
#         return text, min(confs), sum(confs) / len(confs)

#     @staticmethod
#     def _variants(gray):
#         """Preprocessing variants; the first is always tried, the rest only if it is weak."""
#         yield gray
#         yield cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
#         blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
#         yield cv2.addWeighted(gray, 1.8, blur, -0.8, 0)  # unsharp mask
#         yield cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

#     def _recognize_line(self, gray):
#         """Read an already-cropped plate directly (no CRAFT text search). Two-row plates are split in half."""
#         try:
#             h, w = gray.shape
#             rows = [gray] if w / h > 2.6 else [gray[: h // 2], gray[h // 2:]]
#             texts, confs = [], []
#             for r in rows:
#                 rh, rw = r.shape
#                 res = self.ocr.recognize(r, horizontal_list=[[0, rw, 0, rh]], free_list=[],
#                                          allowlist=ALNUM, detail=1)
#                 if not res:
#                     return None
#                 texts.append(res[0][1]); confs.append(float(res[0][2]))
#             text = normalize("".join(texts))                    # exactly what OCR read
#             if VERBOSE:
#                 print(f"[ai] recognize text={text} confs={[round(c, 3) for c in confs]}")
#             return text, min(confs), sum(confs) / len(confs)
#         except Exception as e:  # never let the new path break the service
#             if VERBOSE:
#                 print(f"[ai] recognize failed, falling back to readtext: {e}")
#             return None

#     def _read_crop(self, crop):
#         gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
#         h, w = gray.shape
#         if w < MIN_CROP_W or h < MIN_CROP_H:
#             return "", 0.0, 0.0, "crop too small"
#         if gray.mean() < MIN_BRIGHTNESS:
#             return "", 0.0, 0.0, "crop too dark"
#         if cv2.Laplacian(gray, cv2.CV_64F).var() < MIN_SHARPNESS:
#             return "", 0.0, 0.0, "crop too blurry"

#         tidy, ok, _ =  tidy_plate_crop(crop)  # drop IND strip, border, bumper
#         # tidy, ok, _ = None, False, [] 
#         if ok:
#             gray = tidy
#             h, w = gray.shape
#         if VERBOSE:
#             print(f"[ai] crop {crop.shape[1]}x{crop.shape[0]} tidy_applied={ok} -> {w}x{h}")
#         if DEBUG_DIR:
#             os.makedirs(DEBUG_DIR, exist_ok=True)
#             stamp = int(time.time() * 1000)
#             cv2.imwrite(f"{DEBUG_DIR}/{stamp}_crop.png", crop)
#             cv2.imwrite(f"{DEBUG_DIR}/{stamp}_tidy.png", gray)

#         if w < 400:  # upscale small plates for OCR
#             gray = cv2.resize(gray, None, fx=400 / w, fy=400 / w, interpolation=cv2.INTER_CUBIC)

#         reads = []  # (text, min_conf, avg_conf)
#         if OCR_RECOGNIZE:
#             for cand in (gray, cv2.GaussianBlur(gray, (5, 5), 0)):   # 2nd pass smooths hatch texture
#                 r = self._recognize_line(cand)
#                 if r:
#                     reads.append(r)
#                     if r[0] and r[1] >= RETRY_BELOW_CONF:
#                         return r[0], r[1], r[2], None                 # confident: skip slow fallback
#         for i, variant in enumerate(self._variants(gray)):
#             r = self._ocr_once(variant)
#             if r[1] is not None:
#                 reads.append(r)
#             if i == 0 and reads and reads[0][0] and reads[0][1] >= RETRY_BELOW_CONF:
#                 break
#         reads = [r for r in reads if r[0]]
#         if not reads:
#             return "", 0.0, 0.0, None

#         # Vote between passes: the text most passes agree on wins; ties -> higher confidence.
#         # No format / state-code preference: the text is never judged, only counted.
#         groups = {}
#         for t, mn, avg in reads:
#             groups.setdefault(t, []).append((mn, avg))
#         def rank(t):
#             g = groups[t]
#             return (len(g), sum(a for _, a in g) / len(g))
#         text = max(groups, key=rank)
#         g = groups[text]
#         return text, max(m for m, _ in g), sum(a for _, a in g) / len(g), None

#     # ---------- main entry ----------
#     def read(self, img) -> dict:
#         t0 = time.perf_counter()
#         img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE) 
#         with self.lock:
#             detections = []
#             if self.model is not None:
#                 res = self.model(img, conf=self.det_conf_min, imgsz=DET_IMGSZ, verbose=False)[0]
#                 boxes = sorted(
#                     ((b.xyxy[0].tolist(), float(b.conf[0])) for b in res.boxes),
#                     key=lambda x: -x[1],
#                 )[:3]
#                 H, W = img.shape[:2]
#                 for (x1, y1, x2, y2), conf in boxes:
#                     px, py = 0, int((y2 - y1) * 0.04)
#                     x1, y1 = max(int(x1) - px, 0), max(int(y1) - py, 0)
#                     x2, y2 = min(int(x2) + px, W), min(int(y2) + py, H)
#                     text, mn, avg, reason = self._read_crop(img[y1:y2, x1:x2])
#                     detections.append({
#                         "bbox": [x1, y1, x2, y2], "det_conf": round(conf, 4),
#                         "text": text, "ocr_conf": round(mn, 4),
#                         "ocr_conf_avg": round(avg, 4),
#                         "valid_format": valid_format(text), "reject_reason": reason,
#                     })
#                 # Fallback: if YOLO found no plate, test if the image itself is already a cropped plate photo
#                 if not detections or not any(d.get("text") for d in detections):
#                     text, mn, avg, reason = self._read_crop(img)
#                     if text:
#                         detections.append({
#                             "bbox": [0, 0, W, H], "det_conf": 1.0, "text": text,
#                             "ocr_conf": round(mn, 4), "ocr_conf_avg": round(avg, 4),
#                             "valid_format": valid_format(text), "reject_reason": reason,
#                         })
#             else:
#                 text, mn, avg, reason = self._read_crop(img)
#                 if text:
#                     H, W = img.shape[:2]
#                     detections.append({
#                         "bbox": [0, 0, W, H], "det_conf": None, "text": text,
#                         "ocr_conf": round(mn, 4), "ocr_conf_avg": round(avg, 4),
#                         "valid_format": valid_format(text), "reject_reason": reason,
#                     })

#         if not detections:
#             return {
#                 "plate_found": False, "plate_text": "", "detection_confidence": None,
#                 "ocr_confidence": None, "ocr_confidence_avg": None,
#                 "valid_format": False, "detections": [], "mode": self.mode,
#                 "processing_ms": int((time.perf_counter() - t0) * 1000),
#             }
#         # Pick the detection with the most confident read (text itself is never judged)
#         best = max(detections, key=lambda d: (bool(d["text"]), d["ocr_conf"], d["det_conf"] or 0))
#         return {
#             "plate_found": True,
#             "plate_text": best["text"],
#             "detection_confidence": best["det_conf"],
#             "ocr_confidence": best["ocr_conf"],          # minimum segment confidence
#             "ocr_confidence_avg": best["ocr_conf_avg"],
#             "valid_format": best["valid_format"],
#             "detections": detections,
#             "mode": self.mode,
#             "processing_ms": int((time.perf_counter() - t0) * 1000),
#         }

"""YOLO plate detection + EasyOCR text reading.

This service does ONE job: find the number plate with YOLO, read the characters
with EasyOCR and return EXACTLY what was read (upper-case letters and digits only).
Look-alike characters (O/0, I/1, S/5 ...) are fixed by position ONLY when the
result becomes a valid Indian plate format. Tilted photos are auto-rotated.

If ai_service/models/best.pt is missing, the reader falls back to running
EasyOCR on the whole image (only for quick tests with close-up plate photos).
"""
import os
import re
import threading
import time

import cv2
import numpy as np

ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_STANDARD = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$")
_BH = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")

# Crop quality gates (reject before OCR -> "unreadable" instead of bad text)
MIN_CROP_W, MIN_CROP_H = 60, 15
MIN_BRIGHTNESS = 15
MIN_SHARPNESS = 10.0  # variance of Laplacian
RETRY_BELOW_CONF = 0.60  # try the extra OCR passes only below this min-confidence
OCR_RECOGNIZE = os.getenv("OCR_MODE", "recognize").lower() == "recognize"  # "readtext" = old behaviour
VERBOSE = os.getenv("AI_VERBOSE", "").lower() in ("1", "true", "yes")
DEBUG_DIR = os.getenv("DEBUG_CROPS_DIR", "")
DET_IMGSZ = int(os.getenv("DET_IMGSZ", "640"))
# Whole-image OCR when YOLO finds nothing: very slow on CPU and rarely right -> off by default
WHOLE_IMAGE_FALLBACK = os.getenv("WHOLE_IMAGE_FALLBACK", "false").lower() in ("1", "true", "yes")
MAX_BOXES = int(os.getenv("MAX_BOXES", "2"))
PAD_X, PAD_Y = 0.10, 0.10  # extra margin so the first/last character is never cut off  # larger input helps far/small plates
# Rotate input before detection: 0 (default), 90, 180 or 270 (clockwise). Use only if the camera is mounted sideways.
ROTATE_DEG = int(os.getenv("ROTATE_DEG", "90"))  # ESP32 images arrive sideways -> turn 90 clockwise
# AUTO_ROTATE=true: if no good plate is found, also try the image turned 90 and 270 degrees
AUTO_ROTATE = os.getenv("AUTO_ROTATE", "false").lower() in ("1", "true", "yes")
_ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


# ---- Position-based fix for look-alike characters (O/0, I/1, S/5, B/8 ...) ----
STATE_CODES = set("AN AP AR AS BR CH CG DD DL DN GA GJ HR HP JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TN TR TS UK UP UA WB".split())
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "7": "T", "4": "A"}


def fix_by_position(p: str) -> str:
    """Indian plates are AA 00 AA 0000: fix O/0, I/1, S/5, B/8... by position."""
    if _BH.match(p) or not 8 <= len(p) <= 10:
        return p
    best, best_cost = p, 99.0
    for d in (1, 2):  # 1- or 2-digit district code
        series = len(p) - 4 - 2 - d
        if not 0 <= series <= 3:
            continue
        kinds = "L" * 2 + "D" * d + "L" * series + "D" * 4
        out, cost = [], 0.0
        for ch, k in zip(p, kinds):
            if k == "D" and not ch.isdigit():
                if ch in TO_DIGIT:
                    out.append(TO_DIGIT[ch]); cost += 1
                else:
                    out.append(ch); cost += 2
            elif k == "L" and not ch.isalpha():
                if ch in TO_LETTER:
                    out.append(TO_LETTER[ch]); cost += 1
                else:
                    out.append(ch); cost += 2
            else:
                out.append(ch)
        if series == 3:
            cost += 1.5  # 3-letter series is rare; prefer the 2-digit district reading
        cand = "".join(out)
        if valid_format(cand) and cost < best_cost:
            best, best_cost = cand, cost
    return best


# Letters EasyOCR commonly mixes up inside the 2-letter state code
STATE_CONFUSE = {"H": "MN", "M": "HN", "N": "MH", "U": "VO", "V": "U", "P": "RF", "R": "P",
                 "D": "O", "O": "DQ", "C": "G", "G": "C", "K": "X", "J": "I", "I": "JL", "L": "I"}


def fix_state(p: str) -> str:
    """HH -> MH etc.: only change the state code if exactly one confusable swap makes it valid."""
    if len(p) < 2 or p[:2] in STATE_CODES or _BH.match(p):
        return p
    fixes = set()
    for i in (0, 1):
        for alt in STATE_CONFUSE.get(p[i], ""):
            s = p[:i] + alt + p[i + 1:2]
            if s in STATE_CODES:
                fixes.add(s)
    return fixes.pop() + p[2:] if len(fixes) == 1 else p



def fix_plate(p: str) -> str:
    """Fix look-alike characters by position and drop junk from the plate border / IND badge,
    ONLY when the result is a valid Indian plate. Fewest changes wins; otherwise text is unchanged.
    e.g. KAO1MN9787 -> KA01MN9787, IMH12XY9876 -> MH12XY9876, RJI4CVO002 -> RJ14CV0002"""
    n, cands = len(p), []
    for cut_l in range(3):
        for cut_r in range(3):
            w = p[cut_l:n - cut_r]
            if not 8 <= len(w) <= 10:
                continue
            f = fix_state(fix_by_position(w))
            if valid_format(f):
                subs = sum(x != y for x, y in zip(w, f))
                ok_state = f[:2] in STATE_CODES or bool(_BH.match(f))
                cands.append((ok_state, -(cut_l + cut_r + 0.7 * subs), f))
    return max(cands)[2] if cands else p


def tidy_plate_crop(crop):
    """Optional clean-up step. Returns (gray, applied, char_boxes).
    Currently a safe no-op so the raw crop is used; kept so debug_plate.py still works."""
    return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), False, []


def normalize(text: str) -> str:
    """Upper-case and keep only A-Z / 0-9. This is the ONLY change made to the OCR text."""
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper())


def valid_format(plate: str) -> bool:
    """Information only (reported in the JSON); it never changes or rejects the text here."""
    return bool(_STANDARD.match(plate) or _BH.match(plate))


def strip_ind(plate: str) -> str:
    """Remove HSRP badge noise (IND, YND, ID) and border artifacts if what remains is a valid plate."""
    if valid_format(plate):
        return plate
    candidates = []
    # Strip trailing border artifacts (1 to 2 chars)
    for i in range(1, min(3, len(plate))):
        if valid_format(plate[:-i]):
            candidates.append(plate[:-i])
    # Strip leading badge (IND, YND, ID, 1ND, etc.) (1 to 4 chars)
    for i in range(1, min(5, len(plate))):
        if valid_format(plate[i:]):
            candidates.append(plate[i:])
    # Strip both
    for left in range(1, 4):
        for right in range(1, 3):
            cand = plate[left:-right]
            if valid_format(cand):
                candidates.append(cand)
    if candidates:
        # Prefer longest valid plate string (e.g. 10-character standard Indian plate)
        candidates.sort(key=lambda c: len(c), reverse=True)
        return candidates[0]
    return plate


class PlateReader:
    def __init__(self, weights: str, det_conf_min: float = 0.25, gpu: bool = False):
        try:
            import torch
            torch.set_num_threads(1)
            torch.set_grad_enabled(False)
        except Exception:
            pass
        cv2.setNumThreads(0)
        import easyocr

        self.det_conf_min = det_conf_min
        self.lock = threading.Lock()  # serialize inference (NFR-PERF-2)
        self.model = None
        if weights and os.path.isfile(weights):
            from ultralytics import YOLO

            self.model = YOLO(weights)
            print(f"[ai] YOLO weights loaded: {weights}")
        else:
            print(f"[ai] WARNING: '{weights}' not found -> whole-image OCR fallback mode")
        self.ocr = easyocr.Reader(["en"], gpu=gpu)

    @property
    def mode(self) -> str:
        return "yolo+easyocr" if self.model else "ocr-only-fallback"

    def warm_up(self):
        try:
            import gc
            blank = np.full((480, 640, 3), 255, dtype=np.uint8)
            cv2.putText(blank, "UP70AB1234", (60, 260), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
            self.read(blank)
            gc.collect()
        except Exception as exc:
            print(f"[ai] warm_up skipped: {exc}")

    # ---------- OCR helpers ----------
    def _ocr_once(self, img):
        segs = self.ocr.readtext(img, allowlist=ALNUM, detail=1, paragraph=False)
        segs = [s for s in segs if normalize(s[1])]
        if not segs:
            return "", None, None
        segs = [s for s in segs if normalize(s[1]) != "IND"] or segs  # drop the stand-alone HSRP 'IND' mark
        # Order segments: two-row plates -> top row first, then left to right
        ys = [np.mean([p[1] for p in s[0]]) for s in segs]
        hs = [max(p[1] for p in s[0]) - min(p[1] for p in s[0]) for s in segs]
        row_gap = max(np.median(hs) * 0.6, 1)
        top = min(ys)
        rows = [0 if (y - top) < row_gap else 1 for y in ys]
        order = sorted(range(len(segs)),
                       key=lambda i: (rows[i], min(p[0] for p in segs[i][0])))
        text = normalize("".join(segs[i][1] for i in order))   # exactly what OCR read
        confs = [float(segs[i][2]) for i in order]
        if VERBOSE:
            print(f"[ai] readtext segments={[(s[1], round(float(s[2]), 3)) for s in segs]} text={text}")
        return text, min(confs), sum(confs) / len(confs)

    @staticmethod
    def _variants(gray):
        """Preprocessing variants; the first is always tried, the rest only if it is weak."""
        yield gray
        yield cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
        yield cv2.addWeighted(gray, 1.8, blur, -0.8, 0)  # unsharp mask
        yield cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    def _recognize_line(self, gray):
        """Read an already-cropped plate directly (no CRAFT text search). Two-row plates are split in half."""
        try:
            h, w = gray.shape
            rows = [gray] if w / h > 2.6 else [gray[: h // 2], gray[h // 2:]]
            texts, confs = [], []
            for r in rows:
                rh, rw = r.shape
                res = self.ocr.recognize(r, horizontal_list=[[0, rw, 0, rh]], free_list=[],
                                         allowlist=ALNUM, detail=1)
                if not res:
                    return None
                texts.append(res[0][1]); confs.append(float(res[0][2]))
            text = normalize("".join(texts))                    # exactly what OCR read
            if VERBOSE:
                print(f"[ai] recognize text={text} confs={[round(c, 3) for c in confs]}")
            return text, min(confs), sum(confs) / len(confs)
        except Exception as e:  # never let the new path break the service
            if VERBOSE:
                print(f"[ai] recognize failed, falling back to readtext: {e}")
            return None

    def _read_crop(self, crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if w < MIN_CROP_W or h < MIN_CROP_H:
            return "", 0.0, 0.0, "crop too small"
        if gray.mean() < MIN_BRIGHTNESS:
            return "", 0.0, 0.0, "crop too dark"
        if cv2.Laplacian(gray, cv2.CV_64F).var() < MIN_SHARPNESS:
            return "", 0.0, 0.0, "crop too blurry"

        tidy, ok, _ = tidy_plate_crop(crop)
        if ok:
            gray = tidy
            h, w = gray.shape
        if VERBOSE:
            print(f"[ai] crop {crop.shape[1]}x{crop.shape[0]} tidy_applied={ok} -> {w}x{h}")
        if DEBUG_DIR:
            os.makedirs(DEBUG_DIR, exist_ok=True)
            stamp = int(time.time() * 1000)
            cv2.imwrite(f"{DEBUG_DIR}/{stamp}_crop.png", crop)
            cv2.imwrite(f"{DEBUG_DIR}/{stamp}_tidy.png", gray)

        if w < 400:  # upscale small plates for OCR
            gray = cv2.resize(gray, None, fx=400 / w, fy=400 / w, interpolation=cv2.INTER_CUBIC)

        reads = []  # (text, min_conf, avg_conf)
        if OCR_RECOGNIZE:
            for cand in (gray, cv2.GaussianBlur(gray, (5, 5), 0)):   # 2nd pass smooths hatch texture
                r = self._recognize_line(cand)
                if r:
                    reads.append(r)
                    if r[0] and r[1] >= RETRY_BELOW_CONF and valid_format(fix_plate(r[0])):
                        return fix_plate(r[0]), r[1], r[2], None                 # confident: skip slow fallback
        for i, variant in enumerate(self._variants(gray)):
            r = self._ocr_once(variant)
            if r[1] is not None:
                reads.append(r)
            if r[0] and r[1] is not None and r[1] >= RETRY_BELOW_CONF and valid_format(fix_plate(r[0])):
                break  # good enough, skip the remaining (slow) passes
        reads = [r for r in reads if r[0]]
        if not reads:
            return "", 0.0, 0.0, None

        # Vote between passes after the position fix (so KAO1.. and KA01.. count as the same read)
        reads = [(fix_plate(t), mn, avg) for t, mn, avg in reads]
        groups = {}
        for t, mn, avg in reads:
            groups.setdefault(t, []).append((mn, avg))
        def rank(t):
            g = groups[t]
            return (len(g), sum(a for _, a in g) / len(g))
        text = max(groups, key=rank)
        g = groups[text]
        fixed = fix_plate(text)
        if VERBOSE and fixed != text:
            print(f"[ai] position fix {text} -> {fixed}")
        return fixed, max(m for m, _ in g), sum(a for _, a in g) / len(g), None

    # ---------- main entry ----------
    def read(self, img) -> dict:
        """Try the image as-is (or ROTATE_DEG), then other rotations if nothing valid was read."""
        t0 = time.perf_counter()
        if ROTATE_DEG in _ROT:
            img = cv2.rotate(img, _ROT[ROTATE_DEG])
        tries = [None] + ([cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE] if AUTO_ROTATE else [])
        best = None
        for rot in tries:
            r = self._read_once(img if rot is None else cv2.rotate(img, rot))
            r["rotation_tried"] = {None: 0, cv2.ROTATE_90_CLOCKWISE: 90, cv2.ROTATE_90_COUNTERCLOCKWISE: 270}[rot]
            if VERBOSE:
                print(f"[ai] rotation {r['rotation_tried']}: text={r['plate_text']} valid={r['valid_format']} conf={r['ocr_confidence']}")
            key = (r["valid_format"], r["detection_confidence"] is not None and r["detection_confidence"] < 1.0, r["ocr_confidence"] or 0)
            if best is None or key > best[0]:
                best = (key, r)
            if r["valid_format"] and r["ocr_confidence"] and r["ocr_confidence"] >= RETRY_BELOW_CONF:
                break  # good read, stop trying other rotations
        out = best[1]
        out["processing_ms"] = int((time.perf_counter() - t0) * 1000)
        return out

    def _read_once(self, img) -> dict:
        t0 = time.perf_counter()
        with self.lock:
            detections = []
            if self.model is not None:
                res = self.model(img, conf=self.det_conf_min, imgsz=DET_IMGSZ, verbose=False)[0]
                if VERBOSE:
                    print(f"[ai] YOLO {img.shape[1]}x{img.shape[0]}: {len(res.boxes)} box(es) "
                          f"in {int((time.perf_counter()-t0)*1000)} ms")
                boxes = sorted(
                    ((b.xyxy[0].tolist(), float(b.conf[0])) for b in res.boxes),
                    key=lambda x: -x[1],
                )[:MAX_BOXES]
                H, W = img.shape[:2]
                for (x1, y1, x2, y2), conf in boxes:
                    px, py = int((x2 - x1) * PAD_X), int((y2 - y1) * PAD_Y)
                    x1, y1 = max(int(x1) - px, 0), max(int(y1) - py, 0)
                    x2, y2 = min(int(x2) + px, W), min(int(y2) + py, H)
                    text, mn, avg, reason = self._read_crop(img[y1:y2, x1:x2])
                    detections.append({
                        "bbox": [x1, y1, x2, y2], "det_conf": round(conf, 4),
                        "text": text, "ocr_conf": round(mn, 4),
                        "ocr_conf_avg": round(avg, 4),
                        "valid_format": valid_format(text), "reject_reason": reason,
                    })
                    if VERBOSE:
                        print(f"[ai] box det_conf={conf:.2f} {x2-x1}x{y2-y1}px -> '{text}' "
                              f"valid={valid_format(text)} ({int((time.perf_counter()-t0)*1000)} ms so far)")
                    if valid_format(text) and mn >= RETRY_BELOW_CONF:
                        break  # first box already gave a good plate
                # Fallback: if YOLO found no plate, test if the image itself is already a cropped plate photo
                if WHOLE_IMAGE_FALLBACK and (not detections or not any(d.get("text") for d in detections)):
                    text, mn, avg, reason = self._read_crop(img)
                    if text:
                        detections.append({
                            "bbox": [0, 0, W, H], "det_conf": 1.0, "text": text,
                            "ocr_conf": round(mn, 4), "ocr_conf_avg": round(avg, 4),
                            "valid_format": valid_format(text), "reject_reason": reason,
                        })
            else:
                text, mn, avg, reason = self._read_crop(img)
                if text:
                    H, W = img.shape[:2]
                    detections.append({
                        "bbox": [0, 0, W, H], "det_conf": None, "text": text,
                        "ocr_conf": round(mn, 4), "ocr_conf_avg": round(avg, 4),
                        "valid_format": valid_format(text), "reject_reason": reason,
                    })

        if not detections:
            return {
                "plate_found": False, "plate_text": "", "detection_confidence": None,
                "ocr_confidence": None, "ocr_confidence_avg": None,
                "valid_format": False, "detections": [], "mode": self.mode,
                "processing_ms": int((time.perf_counter() - t0) * 1000),
            }
        # Pick the detection with the most confident read (text itself is never judged)
        best = max(detections, key=lambda d: (bool(d["text"]), d["ocr_conf"], d["det_conf"] or 0))
        return {
            "plate_found": True,
            "plate_text": best["text"],
            "detection_confidence": best["det_conf"],
            "ocr_confidence": best["ocr_conf"],          # minimum segment confidence
            "ocr_confidence_avg": best["ocr_conf_avg"],
            "valid_format": best["valid_format"],
            "detections": detections,
            "mode": self.mode,
            "processing_ms": int((time.perf_counter() - t0) * 1000),
        }