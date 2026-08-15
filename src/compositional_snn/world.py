"""Pixel-rendered compositional world. No factor identity is exposed to the SNN."""
from __future__ import annotations

import numpy as np

COLORS = np.array([[1.0, .08, .05], [.05, .75, .15], [.05, .20, 1.0], [.95, .75, .04]])


def shape_mask(shape: int, size: int = 16) -> np.ndarray:
    y, x = np.mgrid[:size, :size];
    u = (x - (size - 1) / 2) / (size / 2);
    v = (y - (size - 1) / 2) / (size / 2)
    if shape == 0:
        m = (np.maximum(abs(u), abs(v)) < .56)  # square
    elif shape == 1:
        m = (u * u + v * v < .39)  # circle
    elif shape == 2:
        m = (v < .60) & (v > -0.60) & (abs(u) < (.62 - v) / 1.8)  # triangle
    elif shape == 3:
        m = (abs(u - v) < .20) | (abs(u + v) < .20)  # cross
    else:
        raise ValueError(shape)
    return m.astype(float)


def render(color: int, shape: int, size: int = 16) -> np.ndarray:
    """Return a deterministic RGB image; factors arise through pixel statistics."""
    mask = shape_mask(shape, size)[..., None]
    return .015 + mask * COLORS[color]


def rates(color: int, shape: int, rng: np.random.Generator, peak_hz: float, background_hz: float) -> np.ndarray:
    img = render(color, shape)
    # Trial-local photoreceptor noise; factor labels never enter the encoding.
    noisy = np.clip(img + rng.normal(0, .025, img.shape), 0, 1)
    return (background_hz + peak_hz * noisy).reshape(-1)


def all_conditions(): return [(c, s) for c in range(4) for s in range(4)]
