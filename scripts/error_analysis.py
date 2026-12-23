"""Nhìn vào lỗi thật: hình từng ca + Grad-CAM, thống kê theo loại lỗi và kích thước.

python scripts/error_analysis.py runs/baseline_s42 --split val
Phân tích trên VAL để tìm hướng cải tiến; TEST chỉ dùng để báo cáo kết quả cuối.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DEFECT_NAMES, ROOT  # noqa: E402
from src.data import load_split  # noqa: E402
from src.infer import predict_items  # noqa: E402
from src.metrics import summarize  # noqa: E402
from src.model import load_checkpoint  # noqa: E402
from src.preprocess import postprocess, prepare, texture_residual  # noqa: E402


def grad_cam(model, x, region):
    """Grad-CAM cho segmentation: mục tiêu là tổng logit trong vùng quan tâm."""
    keep = {}
    layer = model.up2
    h1 = layer.register_forward_hook(lambda m, i, o: (keep.update(a=o), o.retain_grad())[0])
    logit = model(x)
    h1.remove()
    model.zero_grad()
    logit[0, 0][region].sum().backward()
    a, g = keep["a"][0].detach(), keep["a"].grad[0]
    cam = torch.relu((g.mean((1, 2), keepdim=True) * a).sum(0)).numpy()
    cam = cv2.resize(cam, (x.shape[-1], x.shape[-2]))
    return cam / (cam.max() + 1e-9)


def pick_cases(rows):
    """Mỗi kiểu sai lấy các ca nặng nhất."""
    d = [r for r in rows if r["gt_area"] > 0]
    miss = sorted([r for r in d if r["n_hit"] == 0], key=lambda r: -r["gt_area"])[:3]
    over = sorted([r for r in d if r["n_hit"] and r["pred_area"] > 2 * r["gt_area"]],
                  key=lambda r: -r["pred_area"] / r["gt_area"])[:2]
    false = sorted([r for r in rows if r["gt_area"] == 0 and r["n_false"]],
                   key=lambda r: -r["pred_area"])[:2]
    return [("Bỏ sót", r) for r in miss] + [("Tô quá tay", r) for r in over] + \
           [("Báo nhầm", r) for r in false]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--split", default="val")
    args = ap.parse_args()
    model, ck = load_checkpoint(args.run / "best.pt")
    res = json.loads((args.run / "results.json").read_text())
    items = load_split(args.split)
    probs = predict_items(model, items, ck["residual"])
    _, rows = summarize(probs, items, res["threshold"], res["min_area"])
    for r, it, p in zip(rows, items, probs):
        r["_item"], r["_prob"] = it, p

    cases = pick_cases(rows)
    if cases:
        fig, ax = plt.subplots(len(cases), 5, figsize=(13, 2.75 * len(cases)), squeeze=False)
        for i, (kind, r) in enumerate(cases):
            it, prob = r["_item"], r["_prob"]
            pred = postprocess(prob, res["threshold"], res["min_area"])
            target = it["mask"] if it["mask"].any() else pred
            c = int(np.clip(np.median(np.where(target)[1]) - 128, 0, it["image"].shape[1] - 256))
            x0 = (max(c - 128, 0) // 32) * 32
            x = torch.from_numpy(prepare(it["image"], ck["residual"])[..., x0:x0 + 512])
            region = torch.zeros(x.shape[-2:], dtype=torch.bool)
            t = target[:, x0:x0 + 512]
            region[:t.shape[0], :t.shape[1]] = torch.from_numpy(t > 0)
            cam = grad_cam(model, x, region)[:, c - x0:c - x0 + 256]
            s = slice(c, c + 256)
            view = [(it["image"][:, s], "gray"), (texture_residual(it["image"])[:, s], "gray"),
                    (it["mask"][:, s], "gray"), (prob[:, s], "magma")]
            for j, (v, cm) in enumerate(view):
                kw = dict(vmin=0, vmax=255) if j == 3 else {}
                ax[i][j].imshow(v, cmap=cm, **kw)
            ax[i][4].imshow(it["image"][:, s], cmap="gray")
            ax[i][4].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            name = "vải sạch" if it["code"] == "000" else DEFECT_NAMES[it["code"]]
            ax[i][0].set_ylabel(f"{kind}\n{r['id']}\n{name}", fontsize=9)
            for a in ax[i]:
                a.set_xticks([])
                a.set_yticks([])
        for a, t in zip(ax[0], ["Ảnh gốc", "Kênh khử hoạ tiết", "Mask thật", "Xác suất dự đoán", "Grad-CAM (tầng up2)"]):
            a.set_title(t, fontsize=10)
        fig.tight_layout()
        fig.savefig(ROOT / "docs" / "figures" / f"errors_{args.run.name}_{args.split}.png", dpi=110)

    print(f"{args.run.name} {args.split}  thr={res['threshold']} min_area={res['min_area']}")
    dfc = [r for r in rows if r["gt_area"] > 0]
    for title, key in (("Theo loại lỗi", lambda r: r["code"]),
                       ("Theo diện tích lỗi", lambda r: "a) < 50 px" if r["gt_area"] < 50 else
                        "b) 50-1000 px" if r["gt_area"] < 1000 else "c) >= 1000 px")):
        print(title)
        for k in sorted({key(r) for r in dfc}):
            g = [r for r in dfc if key(r) == k]
            ratio = np.median([r["pred_area"] / r["gt_area"] for r in g])
            print(f"  {DEFECT_NAMES.get(k, k):32s} ảnh={len(g):2d} dice={np.mean([r['dice'] for r in g]):.3f} "
                  f"bắt được={sum(r['n_hit'] for r in g)}/{sum(r['n_defect'] for r in g)} "
                  f"diện tích dự đoán/thật (trung vị)={ratio:.2f}")
    fa = {}
    for r in rows:
        fa[r["fabric"]] = fa.get(r["fabric"], 0) + r["n_false"]
    print("Báo nhầm theo loại vải:", dict(sorted(fa.items())))


if __name__ == "__main__":
    main()
