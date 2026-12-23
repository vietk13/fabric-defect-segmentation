"""So PyTorch / ONNX FP32 / ONNX INT8: tốc độ, kích thước và độ chính xác trên TEST.

python scripts/benchmark.py runs/improved_s42
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT  # noqa: E402
from src.data import load_split  # noqa: E402
from src.metrics import summarize  # noqa: E402
from src.model import load_checkpoint  # noqa: E402
from src.preprocess import prepare  # noqa: E402

THREADS = 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--repeat", type=int, default=20)
    args = ap.parse_args()
    torch.set_num_threads(THREADS)
    model, ck = load_checkpoint(args.run / "best.pt")
    meta = json.loads((ROOT / "models" / "meta.json").read_text())
    items = load_split("test")

    def torch_fn(x):
        with torch.inference_mode():
            return model(torch.from_numpy(x)).numpy()

    def onnx_fn(path):
        o = ort.SessionOptions()
        o.intra_op_num_threads = THREADS
        s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        return lambda x: s.run(None, {"input": x})[0]

    m = ROOT / "models"
    backends = {
        "PyTorch FP32": (torch_fn, args.run / "best.pt"),
        "ONNX FP32": (onnx_fn(m / "fabric_unet_fp32.onnx"), m / "fabric_unet_fp32.onnx"),
        "ONNX INT8": (onnx_fn(m / "fabric_unet_int8.onnx"), m / "fabric_unet_int8.onnx"),
    }
    t0 = time.perf_counter()
    xs = [prepare(it["image"], ck["residual"]) for it in items]
    pre_ms = (time.perf_counter() - t0) / len(items) * 1000
    out = {"cpu_threads": THREADS, "cpu_count": os.cpu_count(), "input": "256x4096",
           "preprocess_ms": pre_ms, "backends": {}}
    for name, (fn, path) in backends.items():
        for _ in range(3):
            fn(xs[0])
        ts = []
        for i in range(args.repeat):
            t = time.perf_counter()
            fn(xs[i % len(xs)])
            ts.append((time.perf_counter() - t) * 1000)
        probs = []
        for x, it in zip(xs, items):
            h, w = it["image"].shape
            p = 1 / (1 + np.exp(-fn(x)[0, 0, :h, :w].astype(np.float64)))
            probs.append((p * 255).round().astype(np.uint8))
        s, _ = summarize(probs, items, meta["threshold"], meta["min_area"])
        out["backends"][name] = dict(p50_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)),
                                     strips_per_s=1000 / float(np.median(ts)),
                                     size_mb=path.stat().st_size / 1e6, test=s)
        r = out["backends"][name]
        print(f"{name:13s} p50={r['p50_ms']:.0f}ms p95={r['p95_ms']:.0f}ms {r['size_mb']:.1f}MB "
              f"dice={s['dice_macro']:.3f} recall={s['defect_recall']:.3f} fa={s['false_per_image']:.2f}")
    print(f"tiền xử lý {pre_ms:.0f} ms/dải")
    (ROOT / "docs" / "benchmark.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
