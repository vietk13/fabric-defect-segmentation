import numpy as np

from src.metrics import defect_hits, dice_iou
from src.preprocess import postprocess, prepare, texture_residual


def test_dice_iou():
    a = np.zeros((8, 8), np.uint8)
    b = a.copy()
    a[:4] = 1
    b[2:6] = 1
    d, j = dice_iou(a, b)
    assert abs(d - 0.5) < 1e-9 and abs(j - 1 / 3) < 1e-9


def test_defect_hits_counts_miss_and_false_alarm():
    gt = np.zeros((256, 512), np.uint8)
    pred = gt.copy()
    gt[20:24, 20:24] = 1
    gt[200:204, 400:404] = 1
    pred[21:25, 21:25] = 1
    pred[100:104, 250:254] = 1
    assert defect_hits(pred, gt) == (2, 1, 1)


def test_postprocess_removes_small_blob():
    p = np.zeros((64, 64), np.uint8)
    p[2:4, 2:4] = 255
    p[30:40, 30:40] = 255
    assert postprocess(p, 0.5, 8).sum() == 100


def test_residual_suppresses_periodic_texture():
    yy, xx = np.mgrid[:256, :1024]
    img = 128 + 50 * np.sin(2 * np.pi * xx / 8) * np.sin(2 * np.pi * yy / 8)
    img[100:106, 500:506] -= 40
    r = np.abs(texture_residual(np.clip(img, 0, 255).astype(np.uint8)))
    assert r[98:108, 498:508].max() > 4 * np.percentile(r, 95)


def test_prepare_pads_to_multiple_of_32():
    x = prepare(np.random.default_rng(0).integers(0, 255, (256, 3796), dtype=np.uint8), True)
    assert x.shape == (1, 2, 256, 3808) and x.dtype == np.float32
