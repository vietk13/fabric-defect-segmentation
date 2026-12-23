"""Đánh giá một run: chọn ngưỡng trên VAL rồi áp nguyên lên TEST.

python scripts/evaluate.py runs/baseline_s42
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_split  # noqa: E402
from src.infer import predict_items  # noqa: E402
from src.metrics import summarize  # noqa: E402
from src.model import load_checkpoint  # noqa: E402

THRS = (.1, .2, .3, .4, .5, .6, .7, .8, .9)
AREAS = (0, 4, 8, 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    run = ap.parse_args().run
    model, ck = load_checkpoint(run / "best.pt")
    items = {s: load_split(s) for s in ("val", "test")}
    probs = {s: predict_items(model, items[s], ck["residual"]) for s in items}
    np.savez_compressed(run / "probs.npz", **{f"{s}/{it['id']}/{it['fabric']}/{k}": p
                        for s in items for k, (it, p) in enumerate(zip(items[s], probs[s]))})

    # Chọn (ngưỡng, diện tích tối thiểu) theo Dice macro trên VAL; hoà thì lấy ít báo nhầm hơn
    grid = []
    for t in THRS:
        for a in AREAS:
            m, _ = summarize(probs["val"], items["val"], t, a)
            grid.append((round(m["dice_macro"], 4), -m["false_per_image"], t, a, m))
    _, _, thr, area, val_m = max(grid, key=lambda g: g[:2])
    test_m, rows = summarize(probs["test"], items["test"], thr, area)
    res = dict(run=run.name, best_epoch=ck["epoch"], threshold=thr, min_area=area,
               val=val_m, test=test_m)
    (run / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    with open(run / "test_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(run.name, "epoch", ck["epoch"], "thr", thr, "min_area", area)
    for s, m in (("val", val_m), ("test", test_m)):
        print(" ", s, " ".join(f"{k}={v:.3f}" for k, v in m.items() if isinstance(v, float)))


if __name__ == "__main__":
    main()
