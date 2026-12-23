"""Hình cho báo cáo: khảo sát dữ liệu, đường cong huấn luyện, bảng so sánh thí nghiệm."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DEFECT_NAMES, ROOT  # noqa: E402
from src.data import load_split  # noqa: E402
from src.preprocess import texture_residual  # noqa: E402

FIG = ROOT / "docs" / "figures"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
C = ["#0b6b63", "#c4622d", "#4a5fa5", "#8a8f94", "#a8325e", "#b08a1e"]


def data_overview(items):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    codes = sorted(DEFECT_NAMES)
    left = np.zeros(len(codes))
    for s, c in zip(("train", "val", "test"), C):
        n = Counter(it["code"] for it in items[s])
        v = np.array([n[k] for k in codes])
        ax[0].barh([DEFECT_NAMES[k] for k in codes], v, left=left, color=c, label=s)
        left += v
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Số ảnh")
    ax[0].set_title("Lệch lớn giữa các loại lỗi")
    ax[0].legend(frameon=False)
    area = [it["mask"].sum() for s in items for it in items[s] if it["mask"].any()]
    ax[1].hist(area, bins=np.logspace(0.8, 5.5, 24), color=C[0])
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Diện tích lỗi trong ảnh (pixel, thang log)")
    ax[1].set_ylabel("Số ảnh")
    ax[1].set_title("Diện tích lỗi trải từ vài pixel tới hàng trăm nghìn")
    fig.tight_layout()
    fig.savefig(FIG / "data_overview.png", dpi=130)
    allit = [it for s in items for it in items[s]]
    px = sum(it["mask"].sum() for it in allit) / sum(it["mask"].size for it in allit)
    print(f"tỉ lệ pixel lỗi {px:.4%}; diện tích trung vị {np.median(area):.0f} px; "
          f"ảnh lỗi < 50 px: {sum(a < 50 for a in area)}/{len(area)}")


def residual_demo(items):
    """Chỉ dùng ảnh train/val để minh hoạ."""
    pool = {it["id"]: it for s in ("train", "val") for it in items[s] if it["mask"].any()}
    pick = [next(k for k in sorted(pool) if pool[k]["code"] == c) for c in ("002", "010", "016", "019", "023", "030")]
    fig, ax = plt.subplots(3, len(pick), figsize=(13, 6.8))
    for j, k in enumerate(pick):
        it = pool[k]
        c = int(np.clip(np.median(np.where(it["mask"])[1]) - 128, 0, it["image"].shape[1] - 256))
        for i, v in enumerate((it["image"], texture_residual(it["image"]), cv2.dilate(it["mask"], np.ones((3, 3), np.uint8)))):
            ax[i][j].imshow(v[:, c:c + 256], cmap="gray")
            ax[i][j].set_xticks([])
            ax[i][j].set_yticks([])
        ax[0][j].set_title(DEFECT_NAMES[it["code"]], fontsize=9)
    for i, t in enumerate(("Ảnh gốc", "Kênh khử hoạ tiết", "Mask thật")):
        ax[i][0].set_ylabel(t)
    fig.tight_layout()
    fig.savefig(FIG / "residual_demo.png", dpi=120)


def curves(runs):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for r, c in zip(runs, C):
        rows = list(csv.DictReader(open(r / "log.csv")))
        ep = [int(q["epoch"]) for q in rows]
        ax[0].plot(ep, [float(q["train_bce"]) for q in rows], color=c, label=r.name)
        ax[1].plot(ep, [float(q["val_dice"]) for q in rows], color=c, label=r.name)
    ax[0].set_yscale("log")
    ax[0].set_title("BCE trên crop train")
    ax[1].set_title("Dice val (trung bình ngưỡng 0,3/0,5/0,7)")
    for a in ax:
        a.set_xlabel("Epoch")
        a.set_xticks(range(1, 16, 2))
    ax[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=130)


def table(runs):
    keys = ["dice_macro", "iou_macro", "defect_recall", "false_per_image", "clean_flagged", "image_f1"]
    lines = ["| Run | Ngưỡng | min px | " + " | ".join(f"val {k}" for k in keys[:4]) + " | " +
             " | ".join(f"test {k}" for k in keys) + " |", "|" + "---|" * (3 + 4 + len(keys))]
    for r in runs:
        d = json.loads((r / "results.json").read_text())
        lines.append(f"| {r.name} | {d['threshold']} | {d['min_area']} | " +
                     " | ".join(f"{d['val'][k]:.3f}" for k in keys[:4]) + " | " +
                     " | ".join(f"{d['test'][k]:.3f}" for k in keys) + " |")
    (ROOT / "docs" / "results_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    data = {s: load_split(s) for s in ("train", "val", "test")}
    data_overview(data)
    residual_demo(data)
    done = sorted(p.parent for p in (ROOT / "runs").glob("*/results.json"))
    curves([r for r in done if r.name.endswith("_s42")])
    table(done)
