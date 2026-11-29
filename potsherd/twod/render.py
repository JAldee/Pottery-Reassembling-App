"""Draw fragments and reassembly results as pictures."""
from __future__ import annotations

import cv2
import numpy as np

from ..core import Assembly, apply
from .fragment import Fragment2D

BG = (246, 243, 236)


def render_group(frags: list[Fragment2D], poses: dict[int, np.ndarray], margin: int = 20,
                 bg=BG, outline: bool = False) -> np.ndarray:
    corners = np.vstack([apply(T, frags[k].corners) for k, T in poses.items()])
    lo = np.floor(corners.min(0)) - margin
    hi = np.ceil(corners.max(0)) + margin
    W, H = int(hi[0] - lo[0]), int(hi[1] - lo[1])
    off = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]])
    canvas = np.ones((H, W, 3), np.float32) * np.array(bg, np.float32)
    for k, T in poses.items():
        f = frags[k]
        w = cv2.warpAffine(f.rgba, (off @ T)[:2], (W, H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = w[..., 3:4].astype(np.float32) / 255.0
        canvas = canvas * (1 - a) + w[..., :3].astype(np.float32) * a
    img = np.clip(canvas, 0, 255).astype(np.uint8)
    if outline:
        for k, T in poses.items():
            pts = apply(off @ T, frags[k].points).astype(np.int32)
            cv2.polylines(img, [pts], True, (90, 90, 90), 1, cv2.LINE_AA)
    return img


def render_assembly(frags: list[Fragment2D], asm: Assembly, gap: int = 30) -> np.ndarray:
    """Biggest group first, then any leftover groups to its right."""
    imgs = [render_group(frags, g) for g in asm.groups]
    return hstack(imgs, gap)


def hstack(imgs: list[np.ndarray], gap: int = 30, bg=BG) -> np.ndarray:
    H = max(i.shape[0] for i in imgs)
    W = sum(i.shape[1] for i in imgs) + gap * (len(imgs) - 1)
    out = np.ones((H, W, 3), np.uint8) * np.array(bg, np.uint8)
    x = 0
    for i in imgs:
        y = (H - i.shape[0]) // 2
        out[y:y + i.shape[0], x:x + i.shape[1]] = i
        x += i.shape[1] + gap
    return out


def render_scattered(frags: list[Fragment2D], cols: int | None = None, cell_pad: int = 16,
                     labels: bool = True) -> np.ndarray:
    """All fragments laid out in a grid, labelled with their file names."""
    n = len(frags)
    cols = cols or int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    cw = max(f.rgba.shape[1] for f in frags) + cell_pad
    ch = max(f.rgba.shape[0] for f in frags) + cell_pad + 22
    out = np.ones((rows * ch, cols * cw, 3), np.float32) * np.array(BG, np.float32)
    for i, f in enumerate(frags):
        r, c = divmod(i, cols)
        h, w = f.rgba.shape[:2]
        y, x = r * ch + 22, c * cw + (cw - w) // 2
        a = f.rgba[..., 3:4].astype(np.float32) / 255.0
        out[y:y + h, x:x + w] = out[y:y + h, x:x + w] * (1 - a) + f.rgba[..., :3] * a
    img = np.clip(out, 0, 255).astype(np.uint8)
    for i, f in enumerate(frags if labels else []):
        r, c = divmod(i, cols)
        cv2.putText(img, f.name.rsplit(".", 1)[0], (c * cw + 6, r * ch + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    return img


def titled(img: np.ndarray, title: str, height: int | None = None) -> np.ndarray:
    if height and img.shape[0] != height:
        s = height / img.shape[0]
        img = cv2.resize(img, (max(1, int(img.shape[1] * s)), height), interpolation=cv2.INTER_AREA)
    bar = np.ones((36, img.shape[1], 3), np.uint8) * np.array(BG, np.uint8)
    cv2.putText(bar, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def comparison(panels: list[tuple[str, np.ndarray]], height: int = 520) -> np.ndarray:
    return hstack([titled(img, t, height) for t, img in panels], gap=24)


def save_rgb(path, img: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def flatten_rgba(rgba: np.ndarray, bg=BG) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    out = np.array(bg, np.float32) * (1 - a) + rgba[..., :3].astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)
