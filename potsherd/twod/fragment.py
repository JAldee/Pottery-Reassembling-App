"""Load fragment images and describe their outlines.

For each fragment we keep:

* its picture and a mask of which pixels belong to it;
* its outline, sampled every few pixels, always going the same way round;
* how sharply the outline bends at each sample (its *curvature*);
* the colour just inside the edge at each sample.

Two pieces that fitted together share a stretch of outline: one bends left
exactly where the other bends right, and the colours on both sides agree.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class Fragment2D:
    id: int
    name: str
    rgba: np.ndarray            # H x W x 4, uint8
    mask: np.ndarray            # H x W, bool
    points: np.ndarray          # N x 2 outline samples (x, y), counter-clockwise on screen
    curvature: np.ndarray       # N, signed turning angle at each sample (radians)
    colors: np.ndarray          # N x 3, colour just inside the edge (CIE Lab)
    spacing: float
    core_mask: np.ndarray = field(repr=False, default=None)  # mask shrunk a little, for overlap tests

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    @property
    def corners(self) -> np.ndarray:
        h, w = self.mask.shape
        return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)


def _resample_closed(pts: np.ndarray, spacing: float) -> np.ndarray:
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(round(s[-1] / spacing)), 8)
    targets = np.linspace(0, s[-1], n, endpoint=False)
    x = np.interp(targets, s, closed[:, 0])
    y = np.interp(targets, s, closed[:, 1])
    return np.stack([x, y], 1)


def _turning_angles(pts: np.ndarray, step: int = 2) -> np.ndarray:
    v1 = pts - np.roll(pts, step, axis=0)
    v2 = np.roll(pts, -step, axis=0) - pts
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    dot = (v1 * v2).sum(1)
    return np.arctan2(cross, dot)


def fragment_from_rgba(fid: int, name: str, rgba: np.ndarray, spacing: float = 3.0,
                       erode_core: int = 3) -> Fragment2D:
    mask = rgba[..., 3] >= 128
    m8 = mask.astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n <= 1:
        raise ValueError(f"{name}: no fragment found in image")
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = cc == best
    m8 = mask.astype(np.uint8)

    contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
    c[:, 0] = gaussian_filter1d(c[:, 0], 1.0, mode="wrap")
    c[:, 1] = gaussian_filter1d(c[:, 1], 1.0, mode="wrap")
    pts = _resample_closed(c, spacing)
    # Shoelace area; make every outline run the same way round.
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area < 0:
        pts = pts[::-1].copy()
    curv = gaussian_filter1d(_turning_angles(pts), 1.0, mode="wrap")

    # Average colour of fragment pixels near each outline point.
    rgb = rgba[..., :3].astype(np.float32)
    mf = mask.astype(np.float32)
    k = (9, 9)
    num = cv2.blur(rgb * mf[..., None], k)
    den = cv2.blur(mf, k)[..., None] + 1e-6
    inner = np.clip(num / den, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(inner, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    h, w = mask.shape
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    colors = lab[yi, xi]

    core = cv2.erode(m8, np.ones((2 * erode_core + 1,) * 2, np.uint8)) > 0
    return Fragment2D(fid, name, rgba, mask, pts, curv, colors, spacing, core)


def _read_rgba(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"could not read image {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        img[..., 3] = _background_mask(img[..., :3])
    return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)


def _background_mask(bgr: np.ndarray, tol: float | None = None) -> np.ndarray:
    """For photos without transparency: treat the plain background as empty.

    The background colour, and how much it naturally varies, are guessed
    from the image border. Holes inside a sherd are filled in.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.median(border, axis=0)
    if tol is None:
        spread = np.linalg.norm(border - bg, axis=1)
        tol = max(10.0, float(np.percentile(spread, 99)) * 1.5)
    fg = (np.linalg.norm(lab - bg, axis=2) > tol).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(fg)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return (filled * 255).astype(np.uint8)


def _split_components(rgba: np.ndarray, min_area: int) -> list[np.ndarray]:
    """A single photo may show several sherds; cut each one out."""
    m8 = (rgba[..., 3] >= 128).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    out = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, w, h = stats[k, :4]
        pad = 4
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, rgba.shape[1]), min(y + h + pad, rgba.shape[0])
        piece = rgba[y0:y1, x0:x1].copy()
        piece[..., 3] = np.where(cc[y0:y1, x0:x1] == k, piece[..., 3], 0)
        out.append(piece)
    return out


def load_fragments(path: str | Path, spacing: float = 3.0, min_area: int = 800) -> list[Fragment2D]:
    """Load fragments from a folder of images, or from one image.

    Images with transparency are used as-is. Ordinary photos should show
    the sherds on a plain, evenly coloured background; each separate blob
    becomes one fragment.
    """
    path = Path(path)
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS) if path.is_dir() else [path]
    frags: list[Fragment2D] = []
    for f in files:
        rgba = _read_rgba(f)
        parts = _split_components(rgba, min_area)
        if len(parts) == 1:
            parts = [rgba]  # keep the file's own coordinates
        for i, part in enumerate(parts):
            name = f.name if len(parts) == 1 else f"{f.stem}#{i + 1}{f.suffix}"
            frags.append(fragment_from_rgba(len(frags), name, part, spacing))
    if not frags:
        raise ValueError(f"no fragments found in {path}")
    return frags
