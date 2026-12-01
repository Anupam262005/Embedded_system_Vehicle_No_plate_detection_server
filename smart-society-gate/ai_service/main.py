

"""AI service: POST /v1/read-plate/raw (private, port 8001).

Run:  uvicorn ai_service.main:app --host 127.0.0.1 --port 8001

Debug options in .env:
  SHOW_INPUT=true          -> draw every received image in the terminal
  SAVE_INPUT_DIR=incoming  -> save every received image to this folder (empty = off)
"""
import hmac
import os
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("AI_API_KEY", "")
WEIGHTS = os.getenv("YOLO_WEIGHTS", "ai_service/models/best.pt")
if not os.path.isabs(WEIGHTS):
    WEIGHTS = str(ROOT / WEIGHTS)
DET_CONF_MIN = float(os.getenv("DET_CONF_MIN", "0.25"))
USE_GPU = os.getenv("USE_GPU", "false").lower() in ("1", "true", "yes")
MAX_BYTES = 5_000_000

SHOW_INPUT = os.getenv("SHOW_INPUT", "true").lower() in ("1", "true", "yes")
SAVE_INPUT_DIR = os.getenv("SAVE_INPUT_DIR", "incoming")
PREVIEW_WIDTH = int(os.getenv("PREVIEW_WIDTH", "80"))  # characters

reader = None


def show_in_terminal(img, width=80, title=""):
    """Draw an image in the terminal with coloured half-blocks (Windows Terminal / VS Code)."""
    try:
        cols = shutil.get_terminal_size((100, 30)).columns
        width = max(10, min(width, cols - 2))
        h, w = img.shape[:2]
        new_h = max(int(h * width / w) // 2 * 2, 2)
        small = cv2.resize(img, (width, new_h), interpolation=cv2.INTER_AREA)
        lines = [f"--- {title} ({w}x{h}) ---"] if title else []
        for y in range(0, new_h, 2):
            row = []
            for x in range(width):
                b1, g1, r1 = small[y, x]
                b2, g2, r2 = small[y + 1, x]
                row.append(f"\x1b[38;2;{r1};{g1};{b1}m\x1b[48;2;{r2};{g2};{b2}m▀")
            lines.append("".join(row) + "\x1b[0m")
        print("\n".join(lines), flush=True)
    except Exception as exc:  # never break a scan because of the preview
        print(f"[ai] preview failed: {exc}")


@asynccontextmanager
async def lifespan(_app):
    global reader
    from ai_service.plate_reader import PlateReader

    os.system("")  # turns on colour codes in the Windows console
    reader = PlateReader(WEIGHTS, DET_CONF_MIN, USE_GPU)
    print("[ai] warming up model ...")
    reader.warm_up()  # FR-AI-5
    print(f"[ai] ready (mode: {reader.mode})")
    yield


app = FastAPI(title="Smart Society Gate - AI service", version="2.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok" if reader else "loading", "mode": reader.mode if reader else None}


@app.post("/v1/read-plate/raw")
async def read_plate_raw(request: Request, x_api_key: str = Header(default="")):
    if not API_KEY or not hmac.compare_digest(x_api_key, API_KEY):  # FR-AI-3
        raise HTTPException(401, "invalid API key")
    if reader is None:
        raise HTTPException(503, "model not loaded")
    body = await request.body()
    if not body or len(body) > MAX_BYTES:
        raise HTTPException(400, "empty or too large image")
    img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "image could not be decoded")

    # ---- debug: show / save exactly what the hardware sent ----
    stamp = time.strftime("%Y%m%d_%H%M%S")
    print(f"\n[ai] image received {stamp}: {img.shape[1]}x{img.shape[0]} px, {len(body):,} bytes")
    if SAVE_INPUT_DIR:
        folder = ROOT / SAVE_INPUT_DIR
        folder.mkdir(exist_ok=True)
        path = folder / f"{stamp}_{int(time.time() * 1000) % 1000:03d}.jpg"
        with open(path, "wb") as f:
            f.write(body)  # original bytes, untouched
        print(f"[ai] saved to {path}")
    if SHOW_INPUT:
        show_in_terminal(img, PREVIEW_WIDTH, "image from hardware")

    result = await run_in_threadpool(reader.read, img)
    print(f"[ai] result: plate='{result.get('plate_text')}' valid={result.get('valid_format')} "
          f"ocr_conf={result.get('ocr_confidence')} time={result.get('processing_ms')} ms")
    return result
