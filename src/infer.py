"""Suy luận trên cả dải vải. Mạng tích chập hoàn toàn nên không cần cắt ô rồi ghép."""
import numpy as np
import torch
import torch.nn.functional as F

from .preprocess import prepare


@torch.inference_mode()
def predict_items(model, items, residual, device="cpu", with_bce=False):
    model.eval()
    probs, losses = [], []
    for it in items:
        h, w = it["image"].shape
        x = torch.from_numpy(prepare(it["image"], residual)).to(device)
        logit = model(x)[0, 0, :h, :w].float().cpu()
        probs.append((torch.sigmoid(logit).numpy() * 255).round().astype(np.uint8))
        if with_bce:
            y = torch.from_numpy(it["mask"]).float()
            losses.append(F.binary_cross_entropy_with_logits(logit, y).item())
    return (probs, float(np.mean(losses))) if with_bce else probs
