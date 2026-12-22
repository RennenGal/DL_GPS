"""Image-quality measures used to screen the raw photos."""
from __future__ import annotations

import numpy as np
from PIL import Image

ANALYSIS_LONG_SIDE = 1024  # score every photo at the same scale so scores compare

# Calibrated by eye on our own photos (see README, "Quality check").
DETAIL_RATIO_MIN = 0.45     # below this, fine detail is missing everywhere -> blurry
DIRECTION_BALANCE_MIN = 0.70  # below this, detail is missing in one direction -> motion blur


def to_gray(image: Image.Image, long_side: int = ANALYSIS_LONG_SIDE) -> np.ndarray:
    """Greyscale float array, resized so the long side is `long_side` pixels."""
    gray = image.convert("L")
    scale = long_side / max(gray.size)
    if scale != 1.0:
        size = (max(1, round(gray.width * scale)), max(1, round(gray.height * scale)))
        gray = gray.resize(size, Image.BILINEAR)
    return np.asarray(gray, dtype=np.float64)


def laplacian(gray: np.ndarray) -> np.ndarray:
    """4-neighbour Laplacian (valid region only)."""
    return (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1])


def sharpness(gray: np.ndarray, grid: int = 4, percentile: float = 90.0) -> dict:
    """Variance of the Laplacian, for the whole image and its sharpest tiles.

    Kept for reference only: it mixes blur with content (a plain wall scores
    low even when perfectly sharp), so it is not used to reject photos.
    """
    lap = laplacian(gray)
    h, w = lap.shape
    tiles = [lap[i * h // grid:(i + 1) * h // grid, j * w // grid:(j + 1) * w // grid].var()
             for i in range(grid) for j in range(grid)]
    return {
        "sharpness": float(np.percentile(tiles, percentile)),
        "sharpness_global": float(lap.var()),
    }


def blur_metrics(gray: np.ndarray, grid: int = 4, min_tile_energy: float = 20.0) -> dict:
    """Content-independent blur measures.

    For each tile we compare edge energy at full resolution with edge energy
    after 2x downsampling, separately for horizontal and vertical edges. In a
    sharp photo the fine scale keeps a good share of the coarse-scale energy,
    whatever the scene. Blur removes fine detail first, so the ratio drops:

    detail_ratio       fine/coarse ratio in the weaker direction (median over
                       tiles). Low = blur of any kind.
    direction_balance  weaker/stronger direction ratio. Low = detail lost in
                       one direction only, which is camera shake / motion blur.
    blur_score         min(detail_ratio / DETAIL_RATIO_MIN,
                           direction_balance / DIRECTION_BALANCE_MIN).
                       Below 1.0 the photo counts as blurry.

    Flat tiles (sky, plain walls) carry no edges, so they are skipped.
    """
    h2, w2 = (gray.shape[0] // 2) * 2, (gray.shape[1] // 2) * 2
    g = gray[:h2, :w2]
    coarse = (g[0::2, 0::2] + g[1::2, 0::2] + g[0::2, 1::2] + g[1::2, 1::2]) / 4.0

    def edge_energy(a):
        return (np.diff(a, axis=1) ** 2).mean(), (np.diff(a, axis=0) ** 2).mean()

    weak, strong = [], []
    H, W = g.shape
    for i in range(grid):
        for j in range(grid):
            fine_t = g[i * H // grid:(i + 1) * H // grid, j * W // grid:(j + 1) * W // grid]
            coarse_t = coarse[i * H // grid // 2:(i + 1) * H // grid // 2,
                              j * W // grid // 2:(j + 1) * W // grid // 2]
            fx, fy = edge_energy(fine_t)
            cx, cy = edge_energy(coarse_t)
            if cx + cy < min_tile_energy:
                continue
            rx, ry = fx / max(cx, 1e-9), fy / max(cy, 1e-9)
            weak.append(min(rx, ry))
            strong.append(max(rx, ry))

    if not weak:  # nothing but flat tiles: can't judge blur
        return {"detail_ratio": float("nan"), "direction_balance": float("nan"),
                "blur_score": float("nan"), "textured_tiles": 0}

    detail = float(np.median(weak))
    balance = float(detail / max(np.median(strong), 1e-9))
    return {
        "detail_ratio": detail,
        "direction_balance": balance,
        "blur_score": min(detail / DETAIL_RATIO_MIN, balance / DIRECTION_BALANCE_MIN),
        "textured_tiles": len(weak),
    }


def brightness(gray: np.ndarray) -> float:
    """Mean grey level in [0, 255]; low values suggest a night photo."""
    return float(gray.mean())
