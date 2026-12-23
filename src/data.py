"""Đọc AITEX, crop, augmentation và lấy mẫu."""
import csv
from collections import defaultdict

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import DATA, SPLIT_FILE, TILE
from .preprocess import texture_residual


def index_masks():
    """Một ảnh có thể có nhiều file mask (0044, 0097) nên gom theo tiền tố."""
    masks = defaultdict(list)
    for p in sorted((DATA / "Mask_images").glob("*.png")):
        masks["_".join(p.stem.split("_")[:3])].append(p)
    return masks


def read_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def read_mask(paths, shape):
    mask = np.zeros(shape, np.uint8)
    for p in paths:
        mask |= (read_gray(p) > 127).astype(np.uint8)
    return mask


def load_split(split):
    """Trả về list dict: id, code, fabric, image (uint8), mask (0/1)."""
    masks = index_masks()
    items = []
    with open(SPLIT_FILE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] != split:
                continue
            img = read_gray(DATA / row["path"])
            paths = masks[row["id"]] if row["code"] != "000" else []
            items.append({**row, "image": img, "mask": read_mask(paths, img.shape)})
    return items


class CropDataset(Dataset):
    """Mỗi mẫu là một crop 256x256, sinh tất định từ (seed, epoch, index)."""

    def __init__(self, items, length, seed, p_defect=0.5, residual=False,
                 paste_prob=0.0, small_power=0.0, augment=True):
        self.items, self.length, self.seed = items, length, seed
        self.p_defect, self.paste_prob, self.augment = p_defect, paste_prob, augment
        self.epoch = 0
        self.defect = [i for i, it in enumerate(items) if it["mask"].any()]
        self.res = [texture_residual(it["image"]) for it in items] if residual else None
        # danh sách vùng lỗi: (ảnh, x, y, w, h, diện tích)
        self.blobs = []
        for i in self.defect:
            m = cv2.dilate(items[i]["mask"], np.ones((9, 9), np.uint8))
            n, _, st, _ = cv2.connectedComponentsWithStats(m)
            self.blobs += [(i, *map(int, st[k])) for k in range(1, n)]
        area = np.array([b[5] for b in self.blobs], float)
        per_img = np.bincount([b[0] for b in self.blobs], minlength=len(items))
        w = np.array([1.0 / per_img[b[0]] for b in self.blobs]) * area ** (-small_power)
        self.blob_p = w / w.sum()
        self.small = [k for k, b in enumerate(self.blobs) if max(b[3], b[4]) <= 48]

    def __len__(self):
        return self.length

    def _paste(self, img, mask, rng):
        """Copy-paste vùng lỗi nhỏ sang chỗ khác (cộng phần lệch so với nền cục bộ)."""
        for _ in range(rng.integers(1, 4)):
            i, x, y, w, h, _ = self.blobs[rng.choice(self.small)]
            src = self.items[i]
            x0, y0 = max(x - 4, 0), max(y - 4, 0)
            patch = src["image"][y0:y + h + 4, x0:x + w + 4].astype(np.float32)
            pm = src["mask"][y0:y + h + 4, x0:x + w + 4]
            if rng.random() < 0.5:
                patch, pm = patch[:, ::-1], pm[:, ::-1]
            if rng.random() < 0.5:
                patch, pm = patch[::-1], pm[::-1]
            ph, pw = pm.shape
            ty, tx = rng.integers(0, TILE - ph + 1), rng.integers(0, TILE - pw + 1)
            if mask[ty:ty + ph, tx:tx + pw].any() or img[ty:ty + ph, tx:tx + pw].mean() < 40:
                continue
            a = cv2.GaussianBlur(cv2.dilate(pm.astype(np.float32), np.ones((3, 3))), (0, 0), 1.0)
            bg = np.median(patch[pm == 0]) if (pm == 0).any() else patch.mean()
            dst = img[ty:ty + ph, tx:tx + pw].astype(np.float32)
            gain = rng.uniform(0.7, 1.2)
            dst = dst * (1 - a) + (np.median(dst) + gain * (patch - bg)) * a
            img[ty:ty + ph, tx:tx + pw] = np.clip(dst, 0, 255).astype(np.uint8)
            mask[ty:ty + ph, tx:tx + pw] |= pm
        return img, mask

    def __getitem__(self, idx):
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        if rng.random() < self.p_defect:
            i, x, _, w, _, _ = self.blobs[rng.choice(len(self.blobs), p=self.blob_p)]
            cx = x + rng.integers(0, w) - TILE // 2 + rng.integers(-96, 97)
        else:
            i = int(rng.integers(len(self.items)))
            cx = int(rng.integers(0, self.items[i]["image"].shape[1]))
        it = self.items[i]
        x0 = int(np.clip(cx, 0, it["image"].shape[1] - TILE))
        img = it["image"][:, x0:x0 + TILE].copy()
        mask = it["mask"][:, x0:x0 + TILE].copy()
        full = it["image"]
        if self.paste_prob and rng.random() < self.paste_prob:
            img, mask = self._paste(img, mask, rng)
        x = (img.astype(np.float32) - full.mean()) / (full.std() + 1e-6)
        chans = [x]
        if self.res is not None:
            chans.append(self.res[i][:, x0:x0 + TILE])
        x = np.stack(chans)
        if self.augment:
            if rng.random() < 0.5:
                x, mask = x[:, :, ::-1], mask[:, ::-1]
            if rng.random() < 0.5:
                x, mask = x[:, ::-1], mask[::-1]
            x = x.copy()
            x[0] = x[0] * rng.uniform(0.8, 1.2) + rng.uniform(-0.2, 0.2)
            x[0] += rng.normal(0, rng.uniform(0, 0.1), x[0].shape).astype(np.float32)
        x = np.clip(x, -5, 5).astype(np.float32)
        return torch.from_numpy(x.copy()), torch.from_numpy(mask.copy()).float()[None]
