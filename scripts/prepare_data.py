"""Tải AITEX (bản mirror trên GitHub), kiểm tra dữ liệu và chia train/val/test theo ẢNH.

python scripts/prepare_data.py            # tải nếu chưa có, rồi chia
"""
import csv
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA, SPLIT_FILE  # noqa: E402
from src.data import index_masks, read_gray, read_mask  # noqa: E402

MIRROR = "https://github.com/jraad/fabric_defect_detection"
SEED = 42


def download():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none",
                        "--sparse", MIRROR, tmp], check=True)
        folders = [f"data/aitex/{d}" for d in ("Defect_images", "Mask_images", "NODefect_images")]
        subprocess.run(["git", "-C", tmp, "sparse-checkout", "set", *folders], check=True)
        DATA.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(Path(tmp) / "data" / "aitex", DATA)


def split_group(rows, rng):
    """60/20/20. Nhóm chỉ có 1-2 ảnh đưa hết vào train (không đủ để đo)."""
    rng.shuffle(rows)
    n = len(rows)
    if n < 3:
        k_test = k_val = 0
    else:
        k_test = k_val = max(1, round(0.2 * n))
    for i, r in enumerate(rows):
        r["split"] = "test" if i < k_test else "val" if i < k_test + k_val else "train"


def main():
    if not (DATA / "Defect_images").exists():
        download()
    masks, rows, dropped = index_masks(), [], []
    for p in sorted((DATA / "Defect_images").glob("*.png")):
        _, code, fabric = p.stem.split("_")
        if p.stem not in masks:
            dropped.append((p.stem, "không có mask"))
        elif not read_mask(masks[p.stem], read_gray(p).shape).any():
            dropped.append((p.stem, "mask rỗng"))
        else:
            rows.append(dict(id=p.stem, code=code, fabric=fabric,
                             path=p.relative_to(DATA).as_posix()))
    for p in sorted((DATA / "NODefect_images").glob("*/*.png")):
        rows.append(dict(id=p.stem, code="000", fabric=p.stem.split("_")[-1],
                         path=p.relative_to(DATA).as_posix()))
    groups = defaultdict(list)
    for r in rows:
        groups[r["code"] if r["code"] != "000" else "clean" + r["fabric"]].append(r)
    rng = random.Random(SEED)
    for key in sorted(groups):
        split_group(groups[key], rng)
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    with open(SPLIT_FILE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["id", "code", "fabric", "path", "split"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["code"], r["path"])))
    print("Loại:", dropped)
    print(Counter((r["split"], "sạch" if r["code"] == "000" else "lỗi") for r in rows))


if __name__ == "__main__":
    main()
