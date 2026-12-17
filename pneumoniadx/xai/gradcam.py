"""Grad-CAM for the DenseNet121 Pneumonia head (own implementation, no extra
dependency). Target: < 2 s per heatmap (proposal Objective 2).

Overlay/region helpers live in ``overlay.py`` (torch-free) and are re-exported here.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from pneumoniadx.xai.overlay import describe_region, overlay_heatmap  # noqa: F401  (re-export)


def compute_gradcam(model, x: torch.Tensor):
    """Grad-CAM for a single image tensor ``x`` of shape (1,3,H,W).

    Returns (cam, prob, seconds): cam is float32 HxW in [0,1], prob the Pneumonia
    probability from the same forward pass.
    """
    t0 = time.perf_counter()
    model.eval()
    with torch.enable_grad():
        fmap = model.forward_features(x)
        fmap.retain_grad()
        logit = model.head(fmap)[:, 0]
        model.zero_grad(set_to_none=True)
        logit.sum().backward()
    weights = fmap.grad.mean(dim=(2, 3), keepdim=True)          # (1,C,1,1)
    cam = F.relu((weights * fmap).sum(dim=1, keepdim=True))      # (1,1,h,w)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam[0, 0].detach().cpu().numpy()
    cam = cam - cam.min()
    cam = cam / cam.max() if cam.max() > 0 else cam
    prob = float(torch.sigmoid(logit.detach())[0])
    return cam.astype(np.float32), prob, time.perf_counter() - t0
