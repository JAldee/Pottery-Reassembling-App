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
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ..core import apply, invert, kabsch, rigid_2d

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
    roughness: np.ndarray | None = None          # N, how jagged the edge is at each sample
    # Optional second photo: the same piece turned over (its inside face).
    inside_rgba: np.ndarray | None = field(repr=False, default=None)
    inside_face: np.ndarray | None = field(repr=False, default=None)  # inside surface pixels of that photo
    inside_to_outside: np.ndarray | None = None  # inside-photo pixels -> this piece's outside frame
    inner_points: np.ndarray | None = None       # M x 2 inside-face outline, in the outside frame
    offsets: np.ndarray | None = None            # N, how far the inside edge sticks out past each outline point
    inner_colors: np.ndarray | None = None       # N x 3, inside-face colour next to each outline point (Lab)

    @property
    def has_inside(self) -> bool:
        return self.inner_points is not None

    @property
    def edge_points(self) -> np.ndarray:
        """Outline points of both faces (just the outside one if there is no inside photo)."""
        return self.points if self.inner_points is None else np.vstack([self.points, self.inner_points])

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


def _largest_mask(rgba: np.ndarray, name: str) -> np.ndarray:
    m8 = (rgba[..., 3] >= 128).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n <= 1:
        raise ValueError(f"{name}: no fragment found in image")
    return cc == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _outline(mask: np.ndarray, spacing: float) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
    c[:, 0] = gaussian_filter1d(c[:, 0], 1.0, mode="wrap")
    c[:, 1] = gaussian_filter1d(c[:, 1], 1.0, mode="wrap")
    return _counter_clockwise(_resample_closed(c, spacing))


def _counter_clockwise(pts: np.ndarray) -> np.ndarray:
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    return pts[::-1].copy() if area < 0 else pts


def _edge_lab(rgba: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Lab colour image where each pixel is the average of nearby fragment pixels."""
    rgb = rgba[..., :3].astype(np.float32)
    mf = mask.astype(np.float32)
    k = (9, 9)
    num = cv2.blur(rgb * mf[..., None], k)
    den = cv2.blur(mf, k)[..., None] + 1e-6
    inner = np.clip(num / den, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(inner, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def _sample(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return img[yi, xi]


def fragment_from_rgba(fid: int, name: str, rgba: np.ndarray, spacing: float = 3.0,
                       erode_core: int = 3, face: np.ndarray | None = None) -> Fragment2D:
    """Describe one piece. ``face`` limits it to the painted face (without the broken edge)."""
    mask = _largest_mask(rgba, name) if face is None else face
    pts = _outline(mask, spacing)
    curv = gaussian_filter1d(_turning_angles(pts), 1.0, mode="wrap")
    colors = _sample(_edge_lab(rgba, mask), pts)  # colour just inside the edge
    core = cv2.erode(mask.astype(np.uint8), np.ones((2 * erode_core + 1,) * 2, np.uint8)) > 0
    # Fresh breaks are jagged; the pot's own edges (rim, base, outline) are smooth.
    rough = np.abs(curv - gaussian_filter1d(curv, 5.0, mode="wrap"))
    return Fragment2D(fid, name, rgba, mask, pts, curv, colors, spacing, core, roughness=rough)


def register_inside(outer: np.ndarray, inner: np.ndarray, outer_mask: np.ndarray,
                    inner_mask: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    """Find how the inside photo lies on top of the outside photo.

    Turning a sherd over mirrors it, so the inside outline is flipped
    left-right first, then turned and shifted until it best follows the
    outside outline. With a slanted break the two outlines are not identical
    (that difference is exactly what we want to measure), so the fit only
    needs to be right on average. Returns (inside -> outside transform,
    average distance between the two outlines in pixels).
    """
    F = np.array([[-1.0, 0, width - 1], [0, 1, 0], [0, 0, 1]])
    ys, xs = np.nonzero(inner_mask)
    c_in = apply(F, np.array([[xs.mean(), ys.mean()]]))[0]
    ys, xs = np.nonzero(outer_mask)
    c_out = np.array([xs.mean(), ys.mean()])
    src = apply(F, inner)
    tree = cKDTree(outer)

    def cost(T):
        d, _ = tree.query(apply(T, src))
        return float(np.mean(np.minimum(d, 15.0)))

    def agree(T):
        """Share of the inside outline lying right on the outside outline."""
        d, _ = tree.query(apply(T, src))
        return float(np.mean(d < 2.5))

    def shifted(theta):
        R = rigid_2d(theta, 0, 0)
        R[:2, 2] = c_out - R[:2, :2] @ c_in
        return R

    # Where a break runs straight through the wall, the two outlines coincide;
    # where it is slanted they differ. So pick the placement where the
    # largest share of the outline coincides, and ignore the rest.
    coarse = sorted(((cost(shifted(th)), th) for th in np.radians(np.arange(0, 360, 2))))[:8]
    best, best_agree = None, -1.0
    for _, th in coarse:
        T = shifted(th)
        for thr in (12.0, 8.0, 5.0, 3.5, 2.5, 2.5, 2.0, 2.0, 2.0):
            d, idx = tree.query(apply(T, src))
            sel = d < thr
            if sel.sum() < 10:
                break
            T = kabsch(src[sel], outer[idx[sel]])
        a = agree(T)
        if a > best_agree:
            best, best_agree = T, a
    return best @ F, cost(best)


def attach_inside(frag: Fragment2D, inside_rgba: np.ndarray,
                  inside_face: np.ndarray | None = None) -> Fragment2D:
    """Add the photo of the piece's inside face to a fragment (in place).

    Seen from straight above, a sherd's outline is the same whichever way
    up it lies (only mirrored), so the two photos are lined up using those
    outlines. ``inside_face`` is the part of the inside photo that is the
    inside surface (without any broken edge showing along the border).
    """
    sil_in = _largest_mask(inside_rgba, frag.name + " (inside)")
    sil_out = _largest_mask(frag.rgba, frag.name)
    T, _ = register_inside(_outline(sil_out, frag.spacing), _outline(sil_in, frag.spacing),
                           sil_out, sil_in, inside_rgba.shape[1])
    mask = sil_in if inside_face is None else inside_face
    inner_out = _counter_clockwise(apply(T, _outline(mask, frag.spacing)))
    # For every outside outline point: how far the inside edge sticks out
    # past it (positive) or stays back from it (negative). Where the break
    # is square to the surface this is about 0.
    poly = inner_out.astype(np.float32).reshape(-1, 1, 2)
    off = np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in frag.points])
    off = gaussian_filter1d(off, 1.5, mode="wrap")
    # Inside colour next to each outline point (looked up in the inside photo).
    _, idx = cKDTree(inner_out).query(frag.points)
    lab = _edge_lab(inside_rgba, mask)
    inner_colors = _sample(lab, apply(invert(T), inner_out[idx]))
    frag.inside_rgba = inside_rgba
    frag.inside_face = mask
    frag.inside_to_outside = T
    frag.inner_points = inner_out
    frag.offsets = off
    frag.inner_colors = inner_colors
    return frag


def _lab(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    return lab


def find_break_colour(images: list[np.ndarray], bin_size: float = 6.0) -> np.ndarray | None:
    """Colour of the broken clay that shows along slanted edges, if any.

    That colour is common right at the border of the pieces and rare in
    their middles. Returns a Lab colour, or None if no such colour stands out.
    """
    ring, middle = [], []
    for rgba in images:
        sil = (rgba[..., 3] >= 128).astype(np.uint8)
        dist = cv2.distanceTransform(sil, cv2.DIST_L2, 3)
        lab = _lab(rgba[..., :3])
        ring.append(lab[(dist > 1) & (dist <= 3)])
        middle.append(lab[dist > 25])
    ring, middle = np.vstack(ring), np.vstack(middle)
    if len(ring) < 200 or len(middle) < 200:
        return None
    key = lambda c: tuple(np.floor(c / bin_size).astype(int).T)
    r_bins, r_counts = np.unique(np.stack(key(ring), 1), axis=0, return_counts=True)
    m_bins, m_counts = np.unique(np.stack(key(middle), 1), axis=0, return_counts=True)
    m_lookup = {tuple(b): c for b, c in zip(m_bins, m_counts)}
    scale = len(middle) / len(ring)
    best, best_count = None, 0
    for b, c in zip(r_bins, r_counts):
        if c > best_count and c > 5 * (m_lookup.get(tuple(b), 0) / scale + 1):
            best, best_count = b, c
    if best is None:
        return None
    centre = (best + 0.5) * bin_size
    near = ring[np.linalg.norm(ring - centre, axis=1) < 2 * bin_size]
    if len(near) < 0.08 * len(ring):  # too rare to be the broken edge
        return None
    return near.mean(0)


def face_mask(rgba: np.ndarray, break_colour: np.ndarray | None, tol: float = 14.0,
              max_width: float = 40.0) -> np.ndarray:
    """The piece without the strip of broken clay along its border."""
    sil = _largest_mask(rgba, "piece")
    if break_colour is None:
        return sil
    dist = cv2.distanceTransform(sil.astype(np.uint8), cv2.DIST_L2, 3)
    close = np.linalg.norm(_lab(rgba[..., :3]) - break_colour, axis=2) < tol
    band = (close & sil & (dist <= max_width)).astype(np.uint8)
    band = cv2.morphologyEx(band, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # Keep only strips that start at the border.
    n, cc = cv2.connectedComponents(band, connectivity=8)
    edge_ids = np.unique(cc[(band > 0) & (dist <= 2.5)])
    band = np.isin(cc, edge_ids[edge_ids > 0])
    face = (sil & ~band).astype(np.uint8)
    face = cv2.morphologyEx(face, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(face, connectivity=4)
    if n <= 1:
        return sil
    return cc == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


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


def _split_components(rgba: np.ndarray, min_area: int, centres: list | None = None) -> list[np.ndarray]:
    """A single photo may show several sherds; cut each one out.

    If ``centres`` is a list, the centre of each sherd in the photo is added to it.
    """
    m8 = (rgba[..., 3] >= 128).astype(np.uint8)
    n, cc, stats, cents = cv2.connectedComponentsWithStats(m8, connectivity=8)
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
        if centres is not None:
            centres.append(cents[k])
    return out


def _image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def _pieces_in(files: list[Path], min_area: int) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """(photo name, piece name, image, centre in the photo) for every piece in the photos."""
    out = []
    for f in files:
        rgba = _read_rgba(f)
        centres: list = []
        parts = _split_components(rgba, min_area, centres)
        if len(parts) == 1:
            parts = [rgba]  # keep the file's own coordinates
        for i, part in enumerate(parts):
            name = f.name if len(parts) == 1 else f"{f.stem}#{i + 1}{f.suffix}"
            out.append((f.stem, name, part, np.asarray(centres[i]) if centres else np.zeros(2)))
    return out


def is_two_sided(path: str | Path) -> bool:
    path = Path(path)
    return path.is_dir() and (path / "outside").is_dir() and (path / "inside").is_dir()


def load_fragments(path: str | Path, spacing: float = 3.0, min_area: int = 800,
                   one_side: bool = False) -> list[Fragment2D]:
    """Load fragments from a folder of images, or from one image.

    Images with transparency are used as-is. Ordinary photos should show
    the sherds on a plain, evenly coloured background; each separate blob
    becomes one fragment.

    If the folder has ``outside`` and ``inside`` sub-folders, each piece is
    photographed on both faces (see :func:`load_two_sided`), unless
    ``one_side`` is set, in which case only ``outside`` is used.
    """
    path = Path(path)
    if is_two_sided(path):
        return load_two_sided(path, spacing, min_area, one_side=one_side)
    files = _image_files(path) if path.is_dir() else [path]
    frags = [fragment_from_rgba(i, name, img, spacing)
             for i, (_, name, img, _) in enumerate(_pieces_in(files, min_area))]
    if not frags:
        raise ValueError(f"no fragments found in {path}")
    return frags


def load_two_sided(path: str | Path, spacing: float = 3.0, min_area: int = 800,
                   log=None, one_side: bool = False) -> list[Fragment2D]:
    """Load pieces photographed on both faces.

    ``path/outside`` and ``path/inside`` hold the photos. Two ways work:

    * one picture per piece, with the **same file name** in both folders;
    * photos of several sherds lying apart: photograph them, turn each one
      over **where it lies**, and photograph again with the camera in the
      same place. Use the same file name for the two photos. Pieces are
      paired up by where they lie in the picture.

    A piece without an inside picture is still used, with its outside only.
    With ``one_side`` the inside pictures are not used at all.
    """
    path = Path(path)
    log = log or (lambda *a: None)
    outs = _pieces_in(_image_files(path / "outside"), min_area)
    ins = [] if one_side else _pieces_in(_image_files(path / "inside"), min_area)
    pairs: dict[int, int] = {}
    by_name = {name: j for j, (_, name, _, _) in enumerate(ins)}
    for i, (_, name, _, _) in enumerate(outs):
        if name in by_name and "#" not in name:
            pairs[i] = by_name[name]
    # Photos with several sherds each: pair pieces by where they lie.
    for photo in sorted({p for p, n, _, _ in outs if "#" in n}):
        oi = [i for i, (p, _, _, _) in enumerate(outs) if p == photo]
        ii = [j for j, (p, _, _, _) in enumerate(ins) if p == photo]
        if not ii:
            continue
        cost = np.array([[np.linalg.norm(outs[i][3] - ins[j][3]) for j in ii] for i in oi])
        for r, c in zip(*linear_sum_assignment(cost)):
            scale = np.sqrt((outs[oi[r]][2][..., 3] >= 128).sum())
            if cost[r, c] < 0.6 * scale:  # close enough to be the same sherd
                pairs[oi[r]] = ii[c]
    # Where a break is slanted, the broken clay shows as a strip along the
    # border. Leave it out, so the outline is the edge of the face itself.
    colour = find_break_colour([x[2] for x in outs + ins])
    if colour is not None:
        log(f"  broken edges show as colour Lab {np.round(colour, 1).tolist()}; leaving them out")
    frags = []
    for i, (_, name, img, _) in enumerate(outs):
        f = fragment_from_rgba(len(frags), name, img, spacing, face=face_mask(img, colour))
        if i in pairs:
            img_in = ins[pairs[i]][2]
            attach_inside(f, img_in, face_mask(img_in, colour))
        elif not one_side:
            log(f"  no inside picture found for {name}; using its outside only")
        frags.append(f)
    if not frags:
        raise ValueError(f"no fragments found in {path / 'outside'}")
    return frags
