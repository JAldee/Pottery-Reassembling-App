"""Simple pictures of point clouds (no 3D package needed).

Points are projected straight onto the picture (orthographic view), and
nearer points are drawn over farther ones, with a little shading so the
shape reads.
"""
from __future__ import annotations

import cv2
import numpy as np

BG = (246, 244, 240)


def view_matrix(azimuth_deg: float, elevation_deg: float = 15.0) -> np.ndarray:
    """Rotation taking pot coordinates (axis = z, up) to camera coordinates
    (x right, y down, z away from the viewer)."""
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    # Look along the direction from the camera towards the axis.
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    to_cam = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float)  # x->depth, y->right, z->up
    Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    return Rx @ to_cam @ Rz.T


def render_points(points: np.ndarray, colors: np.ndarray, R: np.ndarray, size: int = 420,
                  extent: float | None = None, center: np.ndarray | None = None,
                  normals: np.ndarray | None = None) -> np.ndarray:
    """Draw points seen through rotation ``R``. Returns an RGB uint8 image."""
    img = np.empty((size, size, 3), np.uint8)
    img[:] = BG
    if len(points) == 0:
        return img
    P = points @ R.T
    c = (P.min(0) + P.max(0)) / 2 if center is None else center @ R.T
    ext = extent or float((P.max(0) - P.min(0))[:2].max()) * 1.08 + 1e-6
    scale = size / ext
    x = ((P[:, 0] - c[0]) * scale + size / 2).astype(np.int64)
    y = ((P[:, 1] - c[1]) * scale + size / 2).astype(np.int64)
    z = P[:, 2]
    col = colors.astype(np.float32)
    if normals is not None:  # light from the viewer, slightly above
        n = normals @ R.T
        light = np.array([0.2, -0.4, -0.9])
        light /= np.linalg.norm(light)
        col = col * (0.55 + 0.45 * np.abs(n @ light))[:, None]
    order = np.argsort(-z)  # far first, near last (near ends up on top)
    rad = max(1, int(round(scale * 0.6)))
    zbuf = np.full((size, size), np.inf)
    for dx in range(-rad + 1, rad):
        for dy in range(-rad + 1, rad):
            xx, yy = x[order] + dx, y[order] + dy
            ok = (xx >= 0) & (xx < size) & (yy >= 0) & (yy < size)
            xx, yy, zz, cc = xx[ok], yy[ok], z[order][ok], col[order][ok]
            # Keep, for every pixel, the nearest point that lands on it.
            flat = yy * size + xx
            first = np.unique(flat[::-1], return_index=True)[1]
            idx = len(flat) - 1 - first
            sel = zz[idx] < zbuf.ravel()[flat[idx]]
            fi = flat[idx][sel]
            zbuf.ravel()[fi] = zz[idx][sel]
            img.reshape(-1, 3)[fi] = np.clip(cc[idx][sel], 0, 255).astype(np.uint8)
    return img


def label(img: np.ndarray, text: str) -> np.ndarray:
    bar = np.empty((34, img.shape[1], 3), np.uint8)
    bar[:] = 255
    cv2.putText(bar, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def hstack(images: list[np.ndarray], gap: int = 8) -> np.ndarray:
    h = max(i.shape[0] for i in images)
    out = []
    for k, im in enumerate(images):
        pad = np.full((h, im.shape[1], 3), 255, np.uint8)
        pad[:im.shape[0]] = im
        out.append(pad)
        if k < len(images) - 1:
            out.append(np.full((h, gap, 3), 255, np.uint8))
    return np.hstack(out)


def vstack(images: list[np.ndarray], gap: int = 8) -> np.ndarray:
    w = max(i.shape[1] for i in images)
    out = []
    for k, im in enumerate(images):
        pad = np.full((im.shape[0], w, 3), 255, np.uint8)
        pad[:, :im.shape[1]] = im
        out.append(pad)
        if k < len(images) - 1:
            out.append(np.full((gap, w, 3), 255, np.uint8))
    return np.vstack(out)


def save_rgb(path, img: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
