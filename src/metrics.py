"""Metric phân vùng (Dice/IoU) và metric nghiệp vụ (bắt được lỗi, báo nhầm)."""
import numpy as np

from .preprocess import group, postprocess


def dice_iou(pred, gt):
    inter = int((pred & gt).sum())
    s = int(pred.sum()) + int(gt.sum())
    if s == 0:
        return 1.0, 1.0
    return 2 * inter / s, inter / (s - inter)


def defect_hits(pred, gt):
    """(số lỗi thật, số lỗi bắt được, số cụm báo nhầm)."""
    n, lab = group(gt)
    hit = sum(bool(pred[lab == k].any()) for k in range(1, n))
    np_, plab = group(pred)
    near = lab > 0
    fa = sum(not near[(plab == k) & (pred > 0)].any() for k in range(1, np_))
    return n - 1, hit, fa


def summarize(probs, items, thr, min_area=0):
    rows = []
    for prob, it in zip(probs, items):
        pred = postprocess(prob, thr, min_area)
        d, j = dice_iou(pred, it["mask"])
        n, h, fa = defect_hits(pred, it["mask"])
        rows.append(dict(id=it["id"], code=it["code"], fabric=it["fabric"],
                         gt_area=int(it["mask"].sum()), pred_area=int(pred.sum()),
                         inter=int((pred & it["mask"]).sum()), dice=d, iou=j,
                         n_defect=n, n_hit=h, n_false=fa))
    dfc = [r for r in rows if r["gt_area"] > 0]
    cln = [r for r in rows if r["gt_area"] == 0]
    tp = sum(r["pred_area"] > 0 for r in dfc)
    fp = sum(r["pred_area"] > 0 for r in cln)
    inter = sum(r["inter"] for r in dfc)
    total = sum(r["pred_area"] + r["gt_area"] for r in rows)
    out = dict(
        dice_macro=float(np.mean([r["dice"] for r in dfc])),
        iou_macro=float(np.mean([r["iou"] for r in dfc])),
        dice_pooled=2 * inter / max(total, 1),
        iou_pooled=inter / max(total - inter, 1),
        defect_recall=sum(r["n_hit"] for r in dfc) / sum(r["n_defect"] for r in dfc),
        false_per_image=sum(r["n_false"] for r in rows) / len(rows),
        image_recall=tp / len(dfc), clean_flagged=fp / max(len(cln), 1),
        image_f1=2 * tp / max(2 * tp + fp + len(dfc) - tp, 1),
        n_defect_images=len(dfc), n_clean_images=len(cln))
    return out, rows
