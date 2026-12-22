"""Fixtures partagées pour la suite de tests BrainTumor Lab 3D."""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def make_synthetic_mri_bytes(size: int = 224, fmt: str = "PNG") -> bytes:
    """Construit une coupe IRM synthétique reproductible en mémoire."""
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2.0, size / 2.0
    ell = ((xx - cx) / (size * 0.34)) ** 2 + ((yy - cy) / (size * 0.40)) ** 2
    img = np.zeros((size, size), dtype=np.float32)
    mask = ell <= 1.0
    img[mask] = 80.0 + 30.0 * np.cos(ell[mask] * math.pi * 0.5)
    lesion = ((xx - size * 0.35) / (size * 0.08)) ** 2 + ((yy - size * 0.35) / (size * 0.08)) ** 2 <= 1.0
    img[lesion] = 220.0
    rgb = np.stack([img, img, img], axis=-1).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def synthetic_mri_png() -> bytes:
    return make_synthetic_mri_bytes(224, "PNG")
