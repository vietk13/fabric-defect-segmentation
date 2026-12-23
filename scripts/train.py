"""Huấn luyện một cấu hình.  python scripts/train.py configs/baseline.json --seed 42"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT  # noqa: E402
from src.data import CropDataset, load_split  # noqa: E402
from src.infer import predict_items  # noqa: E402
from src.losses import LOSSES, bce  # noqa: E402
from src.metrics import summarize  # noqa: E402
from src.model import FabricUNet  # noqa: E402

DEFAULT = dict(pretrained=True, loss="bce_dice", residual=False, p_defect=0.5,
               paste_prob=0.0, small_power=0.0, epochs=15, crops_per_epoch=320,
               batch_size=8, lr=1e-3, weight_decay=1e-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    args = ap.parse_args()
    cfg = {**DEFAULT, **json.loads(Path(args.config).read_text())}
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.threads:
        torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "runs" / f"{Path(args.config).stem}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "seed": args.seed}, indent=2))

    ds = CropDataset(load_split("train"), cfg["crops_per_epoch"], args.seed,
                     cfg["p_defect"], cfg["residual"], cfg["paste_prob"], cfg["small_power"])
    val = [it for it in load_split("val") if it["mask"].any()]
    loader = DataLoader(ds, cfg["batch_size"], shuffle=False)
    in_chans = 2 if cfg["residual"] else 1
    model = FabricUNet(in_chans, cfg["pretrained"]).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = cfg["epochs"] * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps, pct_start=0.2)
    loss_fn = LOSSES[cfg["loss"]]

    best = -1.0
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "train_bce", "val_bce", "val_dice", "lr", "seconds"])
        for ep in range(1, cfg["epochs"] + 1):
            t0, ds.epoch, tot, tot_b = time.time(), ep, 0.0, 0.0
            model.train()
            for x, y in loader:
                x, y = x.to(device, memory_format=torch.channels_last), y.to(device)
                logit = model(x)
                loss = loss_fn(logit, y)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item()
                tot_b += bce(logit.detach(), y).item()
            probs, vb = predict_items(model, val, cfg["residual"], device, with_bce=True)
            # trung bình 3 ngưỡng để việc chọn checkpoint không phụ thuộc một ngưỡng
            dice = float(np.mean([summarize(probs, val, t)[0]["dice_macro"] for t in (.3, .5, .7)]))
            row = [ep, tot / len(loader), tot_b / len(loader), vb, dice,
                   sched.get_last_lr()[0], time.time() - t0]
            log.writerow([ep] + [f"{v:.6g}" for v in row[1:]])
            f.flush()
            print(out.name, " ".join(f"{v:.4g}" for v in row), flush=True)
            if dice > best:
                best = dice
                torch.save(dict(model=model.state_dict(), in_chans=in_chans, epoch=ep,
                                val_dice=dice, residual=cfg["residual"]), out / "best.pt")


if __name__ == "__main__":
    main()
