"""Evaluate a trained vision checkpoint and benchmark Grad-CAM speed.

    python -m pneumoniadx.training.evaluate_vision --split test --cam-samples 20

Writes metrics (+95% bootstrap AUC CI), ROC, confusion matrix, Grad-CAM overlays and
a Grad-CAM timing summary (mean / p95 seconds vs. the < 2 s target) to outputs/.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from pneumoniadx.common import config as C
from pneumoniadx.data.dataset import ChestXrayDataset, load_split
from pneumoniadx.data.preprocess import enhance, load_gray
from pneumoniadx.evaluation.metrics import (bootstrap_auc_ci, compute_metrics,
                                            plot_confusion, plot_roc)
from pneumoniadx.models.densenet import load_vision_checkpoint
from pneumoniadx.training.train_vision import predict
from pneumoniadx.xai.gradcam import compute_gradcam, describe_region, overlay_heatmap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(C.VISION_CKPT))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--cam-samples", type=int, default=20)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_vision_checkpoint(a.ckpt, device)
    thr = meta.get("threshold", C.DEFAULT_THRESHOLD)
    df = load_split(a.split)
    dl = DataLoader(ChestXrayDataset(df), batch_size=a.batch_size, num_workers=2)
    y, p = predict(model, dl, device)
    m = compute_metrics(y, p, thr)
    m["auc_ci95"] = bootstrap_auc_ci(y, p)
    print(json.dumps(m, indent=2))
    C.ensure_dirs()
    (C.OUTPUT_DIR / f"vision_{a.split}_metrics.json").write_text(json.dumps(m, indent=2))
    plot_roc(y, p, C.OUTPUT_DIR / f"vision_roc_{a.split}.png")
    plot_confusion(m, C.OUTPUT_DIR / f"vision_confusion_{a.split}.png")

    # ---- Grad-CAM samples + timing ------------------------------------------
    pos = df[df["label"] == 1].head(a.cam_samples // 2)
    neg = df[df["label"] == 0].head(a.cam_samples - len(pos))
    ds = ChestXrayDataset(pd.concat([pos, neg]))
    out_dir = C.OUTPUT_DIR / "gradcam_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    times = []
    for i in range(len(ds)):
        item = ds[i]
        cam, prob, sec = compute_gradcam(model, item["image"][None].to(device))
        times.append(sec)
        gray = enhance(load_gray(ds.root / item["path"]))
        ov = overlay_heatmap(gray, cam)
        reg = describe_region(cam)["text"].replace(" ", "_")
        cv2.imwrite(str(out_dir / f"{i:02d}_y{int(item['label'])}_p{prob:.2f}_{reg}.png"),
                    cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
    t = np.array(times[1:] or times)   # skip the first (warm-up) call
    summary = {"device": str(device), "mean_s": float(t.mean()),
               "p95_s": float(np.percentile(t, 95)), "target_s": 2.0,
               "meets_target": bool(np.percentile(t, 95) < 2.0)}
    (C.OUTPUT_DIR / "gradcam_timing.json").write_text(json.dumps(summary, indent=2))
    print("Grad-CAM timing:", summary)


if __name__ == "__main__":
    main()
