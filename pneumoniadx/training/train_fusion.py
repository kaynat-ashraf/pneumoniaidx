"""Train the multimodal fusion head (FYP-2, proposal Objectives 3).

Both encoders are FROZEN: the fine-tuned DenseNet121 (stage-1 checkpoint) gives 49
image tokens, the LoRA-adapted Llama-3 gives text token states; only the fusion
module + classifier learn. Run once per mode for the ablation study:

    python -m pneumoniadx.training.train_fusion --mode image_only
    python -m pneumoniadx.training.train_fusion --mode concat
    python -m pneumoniadx.training.train_fusion --mode cross_attention
    python -m pneumoniadx.evaluation.ablation

Text = synthetic symptom notes (see data/symptoms.py for the limitation).
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pneumoniadx.common import config as C
from pneumoniadx.data.dataset import ChestXrayDataset, load_split
from pneumoniadx.evaluation.metrics import (bootstrap_auc_ci, compute_metrics, plot_confusion,
                                            plot_roc, youden_threshold)
from pneumoniadx.models.densenet import load_vision_checkpoint
from pneumoniadx.models.fusion import MODES, CrossAttentionFusion
from pneumoniadx.models.llm import ClinicalTextEncoder, load_llm


class TextCache:
    """Frozen text encoder + cache: the synthetic notes repeat, so each unique
    string is encoded once (fp16 on CPU)."""

    def __init__(self, encoder: ClinicalTextEncoder):
        self.enc, self.store = encoder, {}

    def batch(self, texts, device):
        todo = [t for t in dict.fromkeys(texts) if t not in self.store]
        if todo:
            h, m = self.enc.encode(todo)
            for t, hh, mm in zip(todo, h, m):
                n = int(mm.sum())
                self.store[t] = hh[:n].half().cpu()
        items = [self.store[t] for t in texts]
        T, H = max(x.size(0) for x in items), items[0].size(1)
        hid = torch.zeros(len(items), T, H)
        mask = torch.zeros(len(items), T, dtype=torch.long)
        for i, x in enumerate(items):
            hid[i, :x.size(0)] = x.float(); mask[i, :x.size(0)] = 1
        return hid.to(device), mask.to(device)


@torch.no_grad()
def run_eval(vision, fusion, cache, loader, device, mode):
    fusion.eval(); ys, ps = [], []
    for b in loader:
        img = vision.tokens(b["image"].to(device))
        txt, mask = (cache.batch(b["text"], device) if mode != "image_only" else (None, None))
        ps.append(torch.sigmoid(fusion(img, txt, mask).float()).cpu().numpy())
        ys.append(b["label"].numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, default="cross_attention")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--vision-ckpt", default=str(C.VISION_CKPT))
    ap.add_argument("--adapter", default=str(C.LLM_ADAPTER_DIR))
    ap.add_argument("--base", default=C.LLM_BASE_MODEL)
    ap.add_argument("--text-source", choices=["auto", "real", "synthetic"], default="auto",
                    help="real = clinical history from the CheXpert Plus report; "
                         "synthetic = generated symptom notes")
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    C.ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vision, _ = load_vision_checkpoint(a.vision_ckpt, device)
    for p in vision.parameters():
        p.requires_grad = False
    cache, txt_dim = None, 2048
    if a.mode != "image_only":
        llm, tok = load_llm(a.base, adapter=a.adapter, four_bit="auto")
        enc = ClinicalTextEncoder(llm, tok)
        cache, txt_dim = TextCache(enc), enc.hidden_size

    tr_df, va_df, te_df = (load_split(s) for s in ("train", "val", "test"))
    if a.max_train:
        tr_df = tr_df.sample(min(a.max_train, len(tr_df)), random_state=a.seed)
    mk = lambda df, train: DataLoader(ChestXrayDataset(df, train=train, with_text=True, text_source=a.text_source),
                                      batch_size=a.batch_size, shuffle=train,
                                      num_workers=a.workers, drop_last=train)
    tr_dl, va_dl, te_dl = mk(tr_df, True), mk(va_df, False), mk(te_df, False)

    fusion = CrossAttentionFusion(a.mode, txt_dim=txt_dim).to(device)
    n_pos = int(tr_df["label"].sum()); n_neg = len(tr_df) - n_pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(n_neg / max(n_pos, 1), 20.0)], device=device))
    opt = torch.optim.AdamW(fusion.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    out_ckpt = C.FUSION_CKPT if a.mode == "cross_attention" else C.CHECKPOINT_DIR / f"fusion_{a.mode}.pt"
    best, best_ep, hist = -1.0, -1, []
    for ep in range(a.epochs):
        fusion.train(); run = 0.0
        for i, b in enumerate(tr_dl):
            with torch.no_grad():
                img = vision.tokens(b["image"].to(device))
                txt, mask = (cache.batch(b["text"], device) if a.mode != "image_only" else (None, None))
            loss = crit(fusion(img, txt, mask), b["label"].to(device))
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(fusion.parameters(), 1.0); opt.step()
            run += loss.item()
            if i % 100 == 0:
                print(f"  ep{ep} it{i}/{len(tr_dl)} loss={loss.item():.4f}", flush=True)
        sched.step()
        yv, pv = run_eval(vision, fusion, cache, va_dl, device, a.mode)
        auc = compute_metrics(yv, pv)["auc_roc"]
        hist.append({"epoch": ep, "train_loss": run / max(len(tr_dl), 1), "val_auc": auc})
        print(f"epoch {ep}: loss={hist[-1]['train_loss']:.4f} val_auc={auc:.4f}")
        if auc > best:
            best, best_ep = auc, ep
            torch.save({"state_dict": fusion.state_dict(),
                        "meta": {"mode": a.mode, "txt_dim": txt_dim, "threshold": youden_threshold(yv, pv),
                                 "val_auc": auc, "llm_base": a.base}}, out_ckpt)
        elif ep - best_ep >= a.patience:
            print("early stopping"); break

    ck = torch.load(out_ckpt, map_location=device)
    fusion.load_state_dict(ck["state_dict"])
    yt, pt = run_eval(vision, fusion, cache, te_dl, device, a.mode)
    m = compute_metrics(yt, pt, ck["meta"]["threshold"])
    m["auc_ci95"] = bootstrap_auc_ci(yt, pt)
    m["mode"] = a.mode
    print(json.dumps(m, indent=2))
    (C.OUTPUT_DIR / f"fusion_{a.mode}_test_metrics.json").write_text(json.dumps(m, indent=2))
    (C.OUTPUT_DIR / f"fusion_{a.mode}_history.json").write_text(json.dumps(hist, indent=2))
    plot_roc(yt, pt, C.OUTPUT_DIR / f"fusion_{a.mode}_roc.png", f"ROC - {a.mode}")
    plot_confusion(m, C.OUTPUT_DIR / f"fusion_{a.mode}_confusion.png", a.mode)


if __name__ == "__main__":
    main()
