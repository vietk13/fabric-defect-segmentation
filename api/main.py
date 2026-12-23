"""FastAPI phục vụ model ONNX.  uvicorn api.main:app --port 8000"""
import base64
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import DATA, SPLIT_FILE  # noqa: E402
from src.preprocess import group, postprocess, prepare  # noqa: E402

MODEL = os.getenv("MODEL", "int8")          # int8 | fp32
MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 4096 * 1024
META = json.loads((ROOT / "models" / "meta.json").read_text())
SESSION = ort.InferenceSession(str(ROOT / "models" / f"fabric_unet_{MODEL}.onnx"),
                               providers=["CPUExecutionProvider"])
app = FastAPI(title="Fabric Defect Segmentation", version="1.0")


def four_point(length_mm):
    """Hệ 4 điểm của ngành may: <=3 in:1, <=6 in:2, <=9 in:3, dài hơn:4."""
    inch = length_mm / 25.4
    return 1 if inch <= 3 else 2 if inch <= 6 else 3 if inch <= 9 else 4


def png64(img):
    return base64.b64encode(cv2.imencode(".png", img)[1]).decode()


def analyse(img, thr, min_area, mm_per_px):
    t0 = time.perf_counter()
    x = prepare(img, META["residual"])
    t1 = time.perf_counter()
    logit = SESSION.run(None, {"input": x})[0][0, 0, :img.shape[0], :img.shape[1]]
    t2 = time.perf_counter()
    prob = (255 / (1 + np.exp(-np.clip(logit, -30, 30)))).round().astype(np.uint8)
    mask = postprocess(prob, thr, min_area)
    n, lab = group(mask)
    defects = []
    for k in range(1, n):
        ys, xs = np.where((lab == k) & (mask > 0))
        w, h = int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
        mm = float(np.hypot(w, h) * mm_per_px)
        defects.append(dict(x=int(xs.min()), y=int(ys.min()), w=w, h=h, area_px=len(xs),
                            confidence=round(float(prob[ys, xs].mean()) / 255, 3),
                            length_mm=round(mm, 1), points=four_point(mm)))
    defects.sort(key=lambda d: -d["area_px"])
    overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    edge = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0
    overlay[edge] = (0.35 * overlay[edge] + 0.65 * np.array([40, 40, 235])).astype(np.uint8)
    return dict(
        verdict="LỖI" if defects else "ĐẠT", n_defects=len(defects),
        total_points=sum(d["points"] for d in defects), defects=defects,
        width=img.shape[1], height=img.shape[0], threshold=thr, model=MODEL,
        timing_ms=dict(preprocess=round((t1 - t0) * 1000, 1), inference=round((t2 - t1) * 1000, 1),
                       postprocess=round((time.perf_counter() - t2) * 1000, 1)),
        overlay_png=png64(overlay), mask_png=png64(mask * 255))


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL, "threshold": META["threshold"], "min_area": META["min_area"]}


@app.post("/predict")
def predict(file: UploadFile = File(...), threshold: float | None = Query(None, gt=0, lt=1),
            mm_per_px: float = Query(0.2, gt=0, le=10)):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File lớn hơn 20 MB")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE) if raw else None
    if img is None:
        raise HTTPException(400, "Không đọc được ảnh")
    if img.size > MAX_PIXELS or min(img.shape) < 64:
        raise HTTPException(422, "Ảnh cần mỗi cạnh từ 64 px và tổng không quá 4096x1024 px")
    return analyse(img, threshold or META["threshold"], META["min_area"], mm_per_px)


def sample_index():
    """Ảnh mẫu lấy từ tập TEST nếu đã tải dữ liệu."""
    if not SPLIT_FILE.exists() or not DATA.exists():
        return {}
    import csv
    with open(SPLIT_FILE, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    picks, seen = {}, {}
    for r in rows:
        if seen.get(r["code"], 0) < 2:
            seen[r["code"]] = seen.get(r["code"], 0) + 1
            picks[r["id"]] = r
    return picks


@app.get("/samples")
def samples():
    return [{"id": k, "code": r["code"]} for k, r in sample_index().items()]


@app.get("/samples/{sid}")
def sample(sid: str):
    r = sample_index().get(sid)
    if r is None:
        raise HTTPException(404, "Không có ảnh mẫu này")
    return FileResponse(DATA / r["path"])


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "web" / "index.html")
