"""Image preprocessing (proposal Section 3): DICOM/JPEG conversion, CLAHE,
Gaussian denoising, resizing, intensity normalisation and augmentation.

Everything here is NumPy/OpenCV only (no torch) so it can run anywhere.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Union

import cv2
import numpy as np

from pneumoniadx.common.config import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE

Source = Union[str, Path, bytes]


def _is_dicom(data: bytes, name: str = "") -> bool:
    return name.lower().endswith((".dcm", ".dicom")) or data[128:132] == b"DICM"


def _read_dicom(data: bytes) -> np.ndarray:
    import pydicom
    from pydicom.pixels import apply_voi_lut  # pydicom >= 3
    ds = pydicom.dcmread(io.BytesIO(data))
    arr = ds.pixel_array.astype(np.float32)
    try:
        arr = apply_voi_lut(arr, ds).astype(np.float32)
    except Exception:
        pass
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr  # invert so that air is dark
    arr -= arr.min()
    if arr.max() > 0:
        arr = arr / arr.max() * 255.0
    return arr.astype(np.uint8)


def load_gray(source: Source) -> np.ndarray:
    """Load PNG / JPEG / DICOM (path or raw bytes) as a uint8 grayscale array."""
    if isinstance(source, (str, Path)):
        name = str(source)
        data = Path(source).read_bytes()
    else:
        name, data = "", bytes(source)
    if _is_dicom(data, name):
        try:
            return _read_dicom(data)
        except ImportError:
            from pydicom import dcmread  # pydicom < 3 fallback
            ds = dcmread(io.BytesIO(data))
            arr = ds.pixel_array.astype(np.float32)
            arr = (arr - arr.min()) / max(arr.max() - arr.min(), 1e-6) * 255.0
            return arr.astype(np.uint8)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not decode image: not a valid PNG/JPEG/DICOM file.")
    return img


def enhance(gray: np.ndarray, size: int = IMG_SIZE, clahe: bool = True,
            denoise: bool = True) -> np.ndarray:
    """CLAHE contrast enhancement + Gaussian denoise + resize (uint8 -> uint8)."""
    img = gray
    if denoise:
        img = cv2.GaussianBlur(img, (3, 3), 0.8)
    if clahe:
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def to_model_array(gray: np.ndarray) -> np.ndarray:
    """uint8 HxW -> float32 3xHxW normalised with ImageNet statistics."""
    x = gray.astype(np.float32) / 255.0
    x = np.stack([x, x, x], axis=0)
    mean = np.array(IMAGENET_MEAN, np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, np.float32)[:, None, None]
    return (x - mean) / std


def augment(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light augmentation: small rotation/scale/shift + brightness/contrast.

    No horizontal flip: it would swap the heart side and the left/right wording
    used by the report generator.
    """
    h, w = gray.shape
    angle = rng.uniform(-10, 10)
    scale = rng.uniform(0.92, 1.08)
    tx, ty = rng.uniform(-0.05, 0.05, 2) * (w, h)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    m[:, 2] += (tx, ty)
    out = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    alpha = rng.uniform(0.85, 1.15)   # contrast
    beta = rng.uniform(-15, 15)       # brightness
    return np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def preprocess(source: Source, train: bool = False,
               rng: np.random.Generator | None = None):
    """Full pipeline. Returns (model_array 3xHxW float32, enhanced uint8 HxW)."""
    gray = enhance(load_gray(source))
    if train:
        gray = augment(gray, rng or np.random.default_rng())
    return to_model_array(gray), gray
