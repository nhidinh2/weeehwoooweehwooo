"""LEGO color palette and nearest-color matching."""
from __future__ import annotations
import numpy as np

# (LDraw color code, name, RGB) for a reduced palette of common LEGO colors.
LEGO_PALETTE: list[tuple[int, str, tuple[int, int, int]]] = [
    (15, "White", (242, 243, 242)),
    (71, "Light Bluish Gray", (160, 165, 169)),
    (72, "Dark Bluish Gray", (99, 95, 97)),
    (0, "Black", (27, 42, 52)),
    (4, "Red", (196, 40, 28)),
    (70, "Reddish Brown", (105, 64, 39)),
    (25, "Orange", (218, 133, 64)),
    (14, "Yellow", (245, 205, 47)),
    (2, "Green", (75, 151, 74)),
    (10, "Bright Green", (75, 200, 100)),
    (1, "Blue", (13, 105, 171)),
    (9, "Light Blue", (180, 210, 227)),
    (22, "Purple", (129, 0, 123)),
    (5, "Pink", (223, 102, 149)),
    (19, "Tan", (215, 197, 153)),
]

_PALETTE_RGB = np.array([c[2] for c in LEGO_PALETTE], dtype=np.float32)


def nearest_color_index(rgb: np.ndarray) -> np.ndarray:
    """For an (N,3) array of RGB values, return (N,) indices into LEGO_PALETTE."""
    rgb = rgb.astype(np.float32)
    # squared distance, (N, P)
    dists = ((rgb[:, None, :] - _PALETTE_RGB[None, :, :]) ** 2).sum(axis=2)
    return dists.argmin(axis=1)


def palette_rgb(idx: int) -> tuple[int, int, int]:
    return LEGO_PALETTE[idx][2]


def palette_ldraw_code(idx: int) -> int:
    return LEGO_PALETTE[idx][0]


def palette_name(idx: int) -> str:
    return LEGO_PALETTE[idx][1]
