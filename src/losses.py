import torch
import torch.nn.functional as F


def bce(logit, y):
    return F.binary_cross_entropy_with_logits(logit, y)


def soft_dice(logit, y, eps=1.0):
    """Dice gộp cả batch: crop sạch không làm mẫu số bằng 0."""
    p = torch.sigmoid(logit)
    return 1 - (2 * (p * y).sum() + eps) / (p.sum() + y.sum() + eps)


def bce_dice(logit, y):
    return bce(logit, y) + soft_dice(logit, y)


def bce_dice_per_crop(logit, y, eps=10.0):
    """Dice tính riêng từng crop có lỗi: lỗi 10 px nặng ngang lỗi 10.000 px."""
    p = torch.sigmoid(logit).flatten(1)
    t = y.flatten(1)
    has = t.sum(1) > 0
    loss = bce(logit, y)
    if has.any():
        p, t = p[has], t[has]
        loss = loss + (1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)).mean()
    return loss


LOSSES = {"bce": bce, "bce_dice": bce_dice, "bce_dice_per_crop": bce_dice_per_crop}
