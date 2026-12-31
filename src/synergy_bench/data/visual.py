"""Simple-versus-fine visual conditions for H3 (``vl_color`` and ``vl_orientation``).

Both conditions reuse the Scenario C latents, captions, targets, splits and oracle of
``vl_matched``. Every image is a coloured grating with two binary attributes, the colour
(red/green) and the tilt (left/right of vertical). The attribute named by the condition
shows ``1[obs_img > 0]``; the other one shows ``1[nuisance > 0]``. The two conditions
therefore have the same image distribution and differ only in which attribute matters.
"""
from __future__ import annotations

import numpy as np

from .render import _grid
from .seeds import make_rng

VISUAL_VARIANTS = ("vl_color", "vl_orientation")
VISUAL_RENDER_VERSION = "visual_v1"
COLORS = np.array([[1.0, 0.25, 0.25], [0.25, 1.0, 0.25]])  # bit 0: red, bit 1: green
# bit 0: -1 degree from vertical, bit 1: +1 degree. Chosen on train/validation images only:
# a linear CLIP probe is already near ceiling at 2 degrees and above.
TILT_DEGREES = 1.0
CYCLES = 4
PIXEL_NOISE = 0.1


def render_visual(
    variant: str, obs_img: float, nuisance: float, size: int, data_seed: int, index: int,
    tilt_degrees: float = TILT_DEGREES,
) -> np.ndarray:
    """uint8 RGB image (size, size, 3) of one sample."""
    signal, other = int(obs_img > 0), int(nuisance > 0)
    color, tilt = (signal, other) if variant == "vl_color" else (other, signal)
    rng = make_rng(data_seed, "image_render", index)
    phase = rng.uniform(0, 2 * np.pi)
    theta = np.deg2rad(tilt_degrees if tilt else -tilt_degrees)
    X, Y = _grid(size)
    wave = np.cos(np.pi * CYCLES * (X * np.cos(theta) + Y * np.sin(theta)) + phase)
    luminance = 0.5 + 0.3 * wave + PIXEL_NOISE * rng.normal(size=(size, size))
    return np.rint(255 * np.clip(luminance[..., None] * COLORS[color], 0, 1)).astype(np.uint8)
