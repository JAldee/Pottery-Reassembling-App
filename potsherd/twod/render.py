"""Draw fragments and reassembly results as pictures."""
from __future__ import annotations

import cv2
import numpy as np

from ..core import Assembly, apply
from .fragment import Fragment2D

BG = (246, 243, 236)


def _corners(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)


def render_layers(layers: list[tuple[np.ndarray, np.ndarray]], margin: int = 20, bg=BG,
                  outlines: list[tuple[np.ndarray, np.ndarray]] | None = None) -> np.ndarray:
    """Paint RGBA pictures at the given poses on one canvas."""
    corners = np.vstack([apply(T, _corners(img)) for img, T in layers])
    lo = np.floor(corners.min(0)) - margin
    hi = np.ceil(corners.max(0)) + margin
    W, H = int(hi[0] - lo[0]), int(hi[1] - lo[1])
    off = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]])
    canvas = np.ones((H, W, 3), np.float32) * np.array(bg, np.float32)
    for img, T in layers:
        w = cv2.warpAffine(img, (off @ T)[:2], (W, H), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = w[..., 3:4].astype(np.float32) / 255.0
        canvas = canvas * (1 - a) + w[..., :3].astype(np.float32) * a
    out = np.clip(canvas, 0, 255).astype(np.uint8)
    for pts, T in outlines or []:
        cv2.polylines(out, [apply(off @ T, pts).astype(np.int32)], True, (90, 90, 90), 1, cv2.LINE_AA)
    return out


def render_group(frags: list[Fragment2D], poses: dict[int, np.ndarray], margin: int = 20,
                 bg=BG, outline: bool = False, side: str = "outside") -> np.ndarray:
    """Draw one group of joined pieces.

    ``side="inside"`` draws the inside photos instead, flipped so the result
    looks the way the inside of the pot does when you look into it.
    """
    # Broken edges first, then every face on top, so a strip of broken clay
    # never hides the neighbouring piece's face.
    if side == "inside":
        pieces = [(frags[k].inside_rgba, frags[k].inside_face, T @ frags[k].inside_to_outside)
                  for k, T in poses.items() if frags[k].has_inside]
        if not pieces:
            return np.ones((40, 40, 3), np.uint8) * np.array(bg, np.uint8)
        layers = [(img, T) for img, _, T in pieces] + [(_only(img, m), T) for img, m, T in pieces]
        return render_layers(layers, margin, bg)[:, ::-1].copy()
    lines = [(frags[k].points, T) for k, T in poses.items()] if outline else None
    layers = ([(frags[k].rgba, T) for k, T in poses.items()]
              + [(_only(frags[k].rgba, frags[k].mask), T) for k, T in poses.items()])
    return render_layers(layers, margin, bg, lines)


def _only(rgba: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return rgba
    out = rgba.copy()
    out[..., 3] = np.where(mask, out[..., 3], 0)
    return out


def render_assembly(frags: list[Fragment2D], asm: Assembly, gap: int = 30,
                    side: str = "outside") -> np.ndarray:
    """Biggest group first, then any leftover groups to its right."""
    imgs = [render_group(frags, g, side=side) for g in asm.groups]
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
                     labels: bool = True, side: str = "outside") -> np.ndarray:
    """All fragments laid out in a grid, labelled with their file names."""
    if side == "inside":
        frags = [_inside_view(f) for f in frags if f.has_inside]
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


class _inside_view:
    """Stand-in that shows a fragment's inside photo (for ``render_scattered``)."""

    def __init__(self, f: Fragment2D):
        self.rgba, self.name = f.inside_rgba, f.name


def vstack(imgs: list[np.ndarray], gap: int = 20, bg=BG) -> np.ndarray:
    W = max(i.shape[1] for i in imgs)
    H = sum(i.shape[0] for i in imgs) + gap * (len(imgs) - 1)
    out = np.ones((H, W, 3), np.uint8) * np.array(bg, np.uint8)
    y = 0
    for i in imgs:
        out[y:y + i.shape[0], :i.shape[1]] = i
        y += i.shape[0] + gap
    return out
