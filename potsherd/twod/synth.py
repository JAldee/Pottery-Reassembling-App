"""Make a synthetic painted pot and break it into scattered fragments.

This gives us test data with a known right answer, so we can measure
how well the reassembly works before trying real photos.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from ..core import invert


def make_pot(rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Draw a decorated vase (front view). Returns an RGBA uint8 image.

    ``scale`` makes the picture bigger (1.0 is 520 x 640 pixels).
    """
    H, W = int(round(640 * scale)), int(round(520 * scale))
    y0, y1 = 40 * scale, H - 40 * scale
    cx = W / 2
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    t = (ys - y0) / (y1 - y0)

    # Profile: radius of the pot at each height (rim, neck, belly, foot).
    j = rng.uniform(-1, 1, 4)
    r = scale * (95 + 8 * j[0]
                 + (115 + 10 * j[1]) * np.exp(-((t - (0.60 + 0.04 * j[2])) / 0.26) ** 2)
                 - 38 * np.exp(-((t - 0.16) / 0.08) ** 2)
                 + 18 * np.exp(-(t / 0.035) ** 2))
    dx = xs - cx
    inside = (t >= 0) & (t <= 1) & (np.abs(dx) <= r)

    # Angle around the pot, so patterns wrap like they would on a real vessel.
    u = np.arcsin(np.clip(dx / np.maximum(r, 1), -1, 1))
    shade = 0.55 + 0.45 * np.sqrt(np.clip(1 - (dx / np.maximum(r, 1)) ** 2, 0, 1))

    base = np.array([196, 104, 62], float) + rng.uniform(-12, 12, 3)
    dark = np.array([45, 28, 22], float)
    cream = np.array([232, 212, 172], float)
    img = np.ones((H, W, 3)) * base

    def band(a, b):
        return (t >= a) & (t < b)

    img[band(0.00, 0.04)] = dark
    img[band(0.24, 0.27)] = dark
    img[band(0.33, 0.47)] = cream
    # Zig-zag line inside the cream band.
    period = 0.33
    phase = (u / period) % 1.0
    zig = 0.35 + 0.10 * np.abs(phase - 0.5) * 2
    img[band(0.33, 0.47) & (np.abs(t - zig) < 0.012)] = dark
    img[band(0.47, 0.49)] = dark
    # Dots band.
    dot_u = ((u / 0.22) % 1.0) - 0.5
    dot_t = (t - 0.62) / 0.03
    img[(dot_u ** 2 * 18 + dot_t ** 2) < 1] = cream
    img[band(0.70, 0.72)] = dark
    # Wavy line band near the foot.
    wave = 0.80 + 0.025 * np.sin(u * 9)
    img[np.abs(t - wave) < 0.010] = dark
    img[band(0.90, 0.92)] = dark

    # Low-frequency mottling plus fine grain, like fired clay.
    mott = gaussian_filter(rng.normal(size=(H, W)), 18 * scale)
    mott = mott / (mott.std() + 1e-9) * 7
    img = img * shade[..., None] + mott[..., None] + rng.normal(0, 4, (H, W, 3))
    img = np.clip(img, 0, 255)

    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., :3] = img.astype(np.uint8)
    rgba[..., 3] = np.where(inside, 255, 0).astype(np.uint8)
    return rgba


def _pick_seeds(mask: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    pool = np.stack([xs, ys], 1).astype(float)
    pool = pool[rng.choice(len(pool), size=min(4000, len(pool)), replace=False)]
    seeds = [pool[rng.integers(len(pool))]]
    for _ in range(n - 1):
        d = np.min(np.linalg.norm(pool[:, None] - np.array(seeds)[None], axis=2), axis=1)
        d = d * rng.uniform(0.75, 1.0, len(d))  # some randomness in sizes
        seeds.append(pool[np.argmax(d)])
    return np.array(seeds)


def break_image(rgba: np.ndarray, n_pieces: int, rng: np.random.Generator,
                jaggedness: float = 14.0, min_area: int = 1500) -> list[np.ndarray]:
    """Split an RGBA image into irregular pieces. Returns one boolean mask per piece."""
    mask = rgba[..., 3] > 0
    H, W = mask.shape
    seeds = _pick_seeds(mask, n_pieces, rng)

    # Bend the straight Voronoi borders with smooth noise so cracks look natural.
    def noise(sigma, amp):
        f = gaussian_filter(rng.normal(size=(H, W)), sigma)
        return f / (f.std() + 1e-9) * amp

    nx = noise(22 * jaggedness / 14.0, jaggedness) + noise(4, jaggedness * 0.25)
    ny = noise(22 * jaggedness / 14.0, jaggedness) + noise(4, jaggedness * 0.25)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    X, Y = xs + nx, ys + ny
    d = np.stack([(X - sx) ** 2 + (Y - sy) ** 2 for sx, sy in seeds])
    labels = np.argmin(d, axis=0)
    labels[~mask] = -1

    pieces = []
    for k in range(len(seeds)):
        m = (labels == k).astype(np.uint8)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        if n <= 1:
            continue
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[best, cv2.CC_STAT_AREA] >= min_area:
            pieces.append(cc == best)
    return pieces


def scatter_piece(rgba: np.ndarray, piece: np.ndarray, rng: np.random.Generator):
    """Cut one piece out, rotate it randomly. Returns (image, truth transform).

    The truth transform maps the fragment image's pixel coordinates back to
    where they were in the original picture.
    """
    ys, xs = np.nonzero(piece)
    pad = 4
    x0, y0 = xs.min() - pad, ys.min() - pad
    x1, y1 = xs.max() + pad + 1, ys.max() + pad + 1
    H, W = piece.shape
    crop = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, W), min(y1, H)
    sub = rgba[sy0:sy1, sx0:sx1].copy()
    sub[..., 3] = np.where(piece[sy0:sy1, sx0:sx1], 255, 0)
    crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = sub

    angle = float(rng.uniform(0, 360))
    h, w = crop.shape[:2]
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(np.ceil(h * s + w * c)) + 2, int(np.ceil(h * c + w * s)) + 2
    M[0, 2] += (nw - 1) / 2 - (w - 1) / 2
    M[1, 2] += (nh - 1) / 2 - (h - 1) / 2
    out = cv2.warpAffine(crop, M, (nw, nh), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    # Outside pixels are transparent black, so the blended colour at the edge
    # is darkened in proportion to alpha. Undo that to avoid dark fringes.
    a = out[..., 3:4].astype(np.float32)
    rgb = out[..., :3].astype(np.float32) * 255.0 / np.maximum(a, 1.0)
    out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    M3 = np.vstack([M, [0, 0, 1]])
    crop_to_orig = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], float)
    truth = crop_to_orig @ invert(M3)
    return out, truth


def make_broken_pot(out_dir: str | Path, n_pieces: int = 8, seed: int = 0,
                    scale: float = 1.0) -> Path:
    """Create ``original.png``, ``fragments/*.png`` and ``ground_truth.json``."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    frag_dir = out_dir / "fragments"
    frag_dir.mkdir(parents=True, exist_ok=True)
    for old in frag_dir.glob("*.png"):
        old.unlink()

    pot = make_pot(rng, scale)
    cv2.imwrite(str(out_dir / "original.png"), cv2.cvtColor(pot, cv2.COLOR_RGBA2BGRA))
    pieces = break_image(pot, n_pieces, rng, jaggedness=14.0 * scale,
                         min_area=int(1500 * scale ** 2))
    order = rng.permutation(len(pieces))  # shuffle so order gives no hints
    truth = {}
    for idx, k in enumerate(order):
        img, T = scatter_piece(pot, pieces[k], rng)
        name = f"fragment_{idx + 1:02d}.png"
        cv2.imwrite(str(frag_dir / name), cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA))
        truth[name] = np.round(T, 6).tolist()
    (out_dir / "ground_truth.json").write_text(json.dumps(truth, indent=1))
    return frag_dir
