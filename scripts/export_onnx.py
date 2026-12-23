"""Export PyTorch -> ONNX FP32, kiểm tra khớp số học, rồi lượng tử hoá INT8 tĩnh.

python scripts/export_onnx.py runs/improved_s42
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quant_pre_process, quantize_static)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT  # noqa: E402
from src.data import load_split  # noqa: E402
from src.model import load_checkpoint  # noqa: E402
from src.preprocess import prepare  # noqa: E402

OUT = ROOT / "models"


class Reader(CalibrationDataReader):
    """Hiệu chuẩn INT8 bằng ảnh TRAIN, không đụng tới val/test."""

    def __init__(self, items, residual):
        crops = []
        for it in items:
            x = prepare(it["image"], residual)
            xs = np.where(it["mask"].any(0))[0]
            c = int(np.clip((np.median(xs) if len(xs) else 2048) - 256, 0, x.shape[-1] - 512))
            crops.append({"input": x[..., c:c + 512]})
        self.it = iter(crops)

    def get_next(self):
        return next(self.it, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    run = ap.parse_args().run
    model, ck = load_checkpoint(run / "best.pt")
    residual = ck["residual"]
    OUT.mkdir(exist_ok=True)
    fp32, int8 = OUT / "fabric_unet_fp32.onnx", OUT / "fabric_unet_int8.onnx"

    dummy = torch.randn(1, ck["in_chans"], 256, 512)
    dims = {0: "batch", 2: "height", 3: "width"}
    torch.onnx.export(model, dummy, str(fp32), input_names=["input"], output_names=["logit"],
                      dynamic_axes={"input": dims, "logit": dims}, opset_version=17, dynamo=False)

    # So khớp trên ảnh TEST thật, cả dải 256x4096 (kích thước khác lúc export)
    sess = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    diffs, flips, total = [], 0, 0
    for it in load_split("test")[:10]:
        x = prepare(it["image"], residual)
        with torch.inference_mode():
            a = model(torch.from_numpy(x)).numpy()
        b = sess.run(None, {"input": x})[0]
        diffs.append(np.abs(a - b).max())
        flips += int(((a > 0) != (b > 0)).sum())
        total += a.size
    parity = dict(images=len(diffs), max_abs_logit_diff=float(max(diffs)),
                  pixels_changed=flips, pixels_total=total)
    assert parity["max_abs_logit_diff"] < 1e-2, parity

    pre = OUT / "_pre.onnx"
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    train = load_split("train")
    calib = [it for it in train if it["mask"].any()][::2] + [it for it in train if not it["mask"].any()][::5]
    quantize_static(str(pre), str(int8), Reader(calib, residual), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    pre.unlink()

    res = json.loads((run / "results.json").read_text())
    meta = dict(run=run.name, residual=residual, threshold=res["threshold"],
                min_area=res["min_area"], parity=parity, calibration_images=len(calib))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
