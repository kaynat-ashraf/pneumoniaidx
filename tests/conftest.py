import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_xray(seed: int = 0, size: int = 320) -> np.ndarray:
    """Synthetic chest-like image (two bright lung ellipses) for tests."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size), 40, np.uint8)
    cv2.ellipse(img, (size // 3, size // 2), (size // 7, size // 3), 0, 0, 360, 150, -1)
    cv2.ellipse(img, (2 * size // 3, size // 2), (size // 7, size // 3), 0, 0, 360, 150, -1)
    img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    return img


@pytest.fixture
def png_bytes():
    ok, buf = cv2.imencode(".png", make_xray())
    return buf.tobytes()


@pytest.fixture
def jpg_bytes():
    ok, buf = cv2.imencode(".jpg", make_xray(1))
    return buf.tobytes()
