"""Torch-free heatmap helpers (overlay + coarse anatomical description).

Left/right convention: in a standard PA/AP chest X-ray the patient's RIGHT side
is on the LEFT of the image, which is what ``describe_region`` uses.
"""
from __future__ import annotations

import cv2
import numpy as np


def overlay_heatmap(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a JET heatmap over a uint8 grayscale image. Returns RGB uint8."""
    cam_u8 = np.uint8(255 * np.clip(cam, 0, 1))
    heat = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)          # BGR
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if base.shape[:2] != heat.shape[:2]:
        heat = cv2.resize(heat, (base.shape[1], base.shape[0]))
    return np.clip((1 - alpha) * base + alpha * heat, 0, 255).astype(np.uint8)


def describe_region(cam: np.ndarray, top_fraction: float = 0.15) -> dict:
    """Coarse anatomical description of where the CAM is strongest.

    Uses the centroid of the top ``top_fraction`` of activations. This is a
    heuristic summary for the report/verification step - NOT a segmentation.
    Returns {"side": right|left|bilateral|central|unspecified, "zone": upper|mid|lower, "text": str}.
    """
    h, w = cam.shape
    # top fraction of activations, but never below half of the peak (sparse maps)
    thr = max(float(np.quantile(cam, 1 - top_fraction)), 0.5 * float(cam.max()))
    ys, xs = np.nonzero(cam >= thr)
    if len(xs) == 0 or cam.max() <= 0:
        return {"side": "unspecified", "zone": "unspecified", "text": "not localised"}
    cx, cy = xs.mean() / w, ys.mean() / h
    spread = xs.std() / w
    if spread > 0.22:
        side = "bilateral"
    elif abs(cx - 0.5) < 0.08:
        side = "central"
    else:
        side = "right" if cx < 0.5 else "left"   # image-left == patient's right
    zone = "upper" if cy < 0.38 else ("mid" if cy < 0.62 else "lower")
    text = f"{side} {zone} zone" if side in ("right", "left") else f"{side} {zone} zones"
    return {"side": side, "zone": zone, "text": text}
