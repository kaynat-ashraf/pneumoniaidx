"""Train DenseNet121 for Pneumonia (FYP-1, proposal Objective 1).

    python -m pneumoniadx.training.train_vision --epochs 12 --batch-size 32

Stage 1 trains only the new head (backbone frozen), stage 2 fine-tunes everything.
Model selection uses validation AUC; the decision threshold is chosen on the
validation set (Youden's J); the test set is evaluated ONCE at the end.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pneumoniadx.common import config as C
from pneumoniadx.data.dataset import ChestXrayDataset, load_split
from pneumoniadx.evaluation.metrics import (compute_metrics, plot_confusion, plot_roc,
                                            youden_threshold)
from pneumoniadx.models.densenet import PneumoniaDenseNet, save_vision_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for b in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(b["image"].to(device, non_blocking=True))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(b["label"].numpy())
    return np.concatenate(labels), np.concatenate(probs)


def make_optimizer(model, lr, wd):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--warmup-epochs", type=int, default=2, help="head-only epochs")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-full", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=0, help="subsample train rows (quick runs)")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (tests only)")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", default=str(C.VISION_CKPT))
    a = ap.parse_args()

    set_seed(a.seed)
    C.ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tr_df, va_df, te_df = (load_split(s) for s in ("train", "val", "test"))
    if a.max_train:
        tr_df = tr_df.sample(min(a.max_train, len(tr_df)), random_state=a.seed)
    mk = lambda df, train: DataLoader(ChestXrayDataset(df, train=train), batch_size=a.batch_size,
                                      shuffle=train, num_workers=a.workers,
                                      pin_memory=device.type == "cuda", drop_last=train)
    tr_dl, va_dl, te_dl = mk(tr_df, True), mk(va_df, False), mk(te_df, False)

    n_pos = int(tr_df["label"].sum()); n_neg = len(tr_df) - n_pos
    pos_weight = torch.tensor([min(n_neg / max(n_pos, 1), 20.0)], device=device)
    print(f"train={len(tr_df)} pos={n_pos} pos_weight={pos_weight.item():.2f}")
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = PneumoniaDenseNet(pretrained=not a.no_pretrained).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    model.set_backbone_trainable(False)
    opt = make_optimizer(model, a.lr_head, a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.warmup_epochs, 1))

    best_auc, best_ep, history = -1.0, -1, []
    for ep in range(a.epochs):
        if ep == a.warmup_epochs:       # stage 2: unfreeze whole network
            model.set_backbone_trainable(True)
            opt = make_optimizer(model, a.lr_full, a.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs - ep)
        model.train()
        t0, run = time.time(), 0.0
        for i, b in enumerate(tr_dl):
            x, y = b["image"].to(device, non_blocking=True), b["label"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = crit(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            run += loss.item()
            if i % 100 == 0:
                print(f"  ep{ep} it{i}/{len(tr_dl)} loss={loss.item():.4f}", flush=True)
        sched.step()
        yv, pv = predict(model, va_dl, device)
        m = compute_metrics(yv, pv, 0.5)
        history.append({"epoch": ep, "train_loss": run / max(len(tr_dl), 1),
                        "val_auc": m["auc_roc"], "sec": time.time() - t0})
        print(f"epoch {ep}: loss={history[-1]['train_loss']:.4f} val_auc={m['auc_roc']:.4f} "
              f"({history[-1]['sec']:.0f}s)")
        if m["auc_roc"] > best_auc:
            best_auc, best_ep = m["auc_roc"], ep
            thr = youden_threshold(yv, pv)
            save_vision_checkpoint(model, a.out, {
                "threshold": thr, "val_auc": best_auc, "epoch": ep, "seed": a.seed,
                "arch": "densenet121", "img_size": C.IMG_SIZE})
        elif ep - best_ep >= a.patience:
            print("early stopping"); break

    # ---- final, one-time evaluation on the held-out test set -----------------
    ckpt = torch.load(a.out, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    thr = ckpt["meta"]["threshold"]
    yt, pt = predict(model, te_dl, device)
    m = compute_metrics(yt, pt, thr)
    m["val_auc_best"] = best_auc
    print(json.dumps(m, indent=2))
    out = C.OUTPUT_DIR
    (out / "vision_test_metrics.json").write_text(json.dumps(m, indent=2))
    (out / "vision_history.json").write_text(json.dumps(history, indent=2))
    plot_roc(yt, pt, out / "vision_roc_test.png")
    plot_confusion(m, out / "vision_confusion_test.png")
    np.save(out / "vision_test_probs.npy", np.stack([yt, pt]))
    print(f"checkpoint: {a.out}")


if __name__ == "__main__":
    main()
