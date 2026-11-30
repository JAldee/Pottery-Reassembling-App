"""Turn one scanned sherd (a point cloud) into what the matcher needs.

The steps (the math is in the project's write-up, section 8):

1. **Normals.** For every point, fit a plane to its nearest neighbours
   (principal component analysis); the plane's normal is the normal.

2. **Symmetry axis.** A pot is a surface of revolution, so every normal
   line of its surface meets the axis. With the axis written as a line
   with unit direction ``a`` through a point ``c``, the normal ``n`` at
   ``p`` lies in the plane spanned by ``a`` and ``p - c``. So

       e(p, n) = n . (a x (p - c)) / |a x (p - c)|  =  0,

   the part of the normal that points around the pot. First a linear
   estimate (Pottmann & Randrup's line-geometry method: the Pluecker
   coordinates of the axis lie in the null space of a 6-column matrix),
   then a robust least-squares fit of ``e``. Points on the breaks do not
   obey ``e = 0``; the robust loss ignores them.

3. **Pot frame.** Put the axis on the z-axis. Each point gets cylindrical
   coordinates: height ``h``, radius ``r`` and angle ``alpha``.

4. **Faces.** In the (h, r) plane the outside and inside of the wall are
   two curves, ``r_out(h)`` and ``r_in(h)``; they are fitted as
   polynomials. A point is on the outside face if it is close to the
   first, on the inside face if close to the second, otherwise it is on a
   break (or on the rim).

5. **Edge.** The outside face, unrolled to the plane (u, h) with
   u = R alpha, is a flat region. Its boundary, traced and resampled every
   millimetre, is the *edge curve*. Each edge point carries
   (alpha, h, r, t) and the colour of the paint next to it; parts of the
   edge on a smooth rim or base are marked *natural* and not matched.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .pcd import read_pcd


def estimate_normals(P: np.ndarray, k: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals (smallest principal direction of the k nearest points) and
    *surface variation* (smallest eigenvalue / sum; 0 on a flat patch)."""
    _, idx = cKDTree(P).query(P, k=k)
    Q = P[idx] - P[idx].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", Q, Q) / k
    w, V = np.linalg.eigh(C)
    return V[:, :, 0], w[:, 0] / np.maximum(w.sum(1), 1e-12)


def _perp_basis(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e1 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


def axis_linear(P: np.ndarray, N: np.ndarray, w: np.ndarray | None = None):
    """Line-geometry estimate of the axis: direction ``a`` and point ``c``.

    The normal line through p has Pluecker coordinates (n, p x n). The axis
    (a, m) with m = c x a meets it iff  a.(p x n) + n.m = 0. For fixed
    unit ``a`` the best ``m`` is a linear least-squares solution; what is
    left is a 3x3 symmetric eigenproblem for ``a``.
    """
    w = np.ones(len(P)) if w is None else w
    sw = np.sqrt(w)[:, None]
    Q = np.cross(P, N) * sw
    Nw = N * sw
    G = Nw.T @ Nw + 1e-9 * np.eye(3)
    K = np.linalg.solve(G, Nw.T @ Q)    # m = -K a
    M = Q.T @ Q - Q.T @ Nw @ K           # = Q^T (I - N G^-1 N^T) Q
    vals, vecs = np.linalg.eigh(M)
    a = vecs[:, 0]
    m = -K @ a
    c = np.cross(a, m)                   # foot of the axis nearest the origin
    return a / np.linalg.norm(a), c


def axis_residual(P, N, a, c):
    """The part of each normal that points around the pot (0 on a surface of revolution)."""
    v = np.cross(a, P - c)
    return np.einsum("ij,ij->i", N, v) / np.maximum(np.linalg.norm(v, axis=1), 1e-9)


def _best_point_for_direction(P, N, a):
    """For a fixed axis direction ``a`` the rule n . (a x (p - c)) = 0 is
    linear in the point ``c``: (n x a) . c = n . (a x p). Least squares."""
    A = np.cross(N, a)
    b = np.einsum("ij,ij->i", N, np.cross(a, P))
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return c - a * np.dot(c, a)


def _hemisphere(n: int) -> np.ndarray:
    """About n evenly spread unit vectors with z >= 0 (Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    z = i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    rr = np.sqrt(1 - z ** 2)
    return np.stack([rr * np.cos(phi), rr * np.sin(phi), z], 1)


def profile_residual(P, a, c, labels, knot_mm: float = 8.0) -> np.ndarray:
    """Distance (mm, along r) of each point from its face's profile curve.

    Around the true axis every face is a surface of revolution: its points
    follow one curve r = f(h). Here f is a least-squares cubic spline with
    a knot every ``knot_mm`` of height, flexible enough for any real
    profile (lips, necks, carinations), fitted separately for each face."""
    from scipy.interpolate import make_lsq_spline
    v = P - c
    h = v @ a
    r = np.linalg.norm(v - h[:, None] * a, axis=1)
    out = np.zeros(len(P))
    for lab in np.unique(labels):
        m = np.nonzero(labels == lab)[0]
        if len(m) < 30:
            continue
        o = m[np.argsort(h[m])]
        hs = h[o]
        lo, hi = hs[0], hs[-1]
        inner = np.arange(lo + knot_mm, hi - knot_mm / 2, knot_mm)
        # Keep only knots with data between them (Schoenberg-Whitney).
        inner = inner[np.searchsorted(hs, inner) - np.searchsorted(hs, inner - knot_mm) > 4]
        t = np.concatenate([[lo] * 4, inner, [hi] * 4])
        try:
            spl = make_lsq_spline(hs, r[o], t, k=3)
            out[o] = r[o] - spl(hs)
        except (ValueError, np.linalg.LinAlgError):
            f = np.polynomial.Chebyshev.fit(hs, r[o], 3)
            out[o] = r[o] - f(hs)
    return out


def fit_axis(P: np.ndarray, N: np.ndarray, labels: np.ndarray | None = None,
             profile_weight: float = 0.3, rng_seed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """Robust axis fit. Returns direction, a point on it, and the typical
    residual (radians) of the normals.

    Two rules are combined, both zero for a perfect pot:

    * the normals rule e(p, n) above (radians), and
    * the profile rule: on each face, the points lie on one curve r = f(h)
      (``profile_residual``, mm, weighted by ``profile_weight``).

    The normals rule alone hardly tells the axis apart from other lines in
    the plane of a tall narrow sherd; the profile rule can. The cost has
    local minima, so we start from many directions (the line-geometry
    estimate plus 400 spread over the half sphere, each with its best point
    from a linear solve), polish the 12 most promising (at least 10 degrees
    apart) by robust least squares on both rules, and keep the one with the
    smallest median errors.
    """
    rng = np.random.default_rng(rng_seed)
    sub = rng.choice(len(P), min(len(P), 2500), replace=False)
    Ps, Ns = P[sub], N[sub]
    Ls = np.zeros(len(sub), int) if labels is None else labels[sub]

    def cost(a, c):
        return float(np.median(np.abs(axis_residual(Ps, Ns, a, c))))

    def residuals(a, c):
        return np.concatenate([axis_residual(Ps, Ns, a, c),
                               profile_weight * profile_residual(Ps, a, c, Ls)])

    starts = []
    a0, c0 = axis_linear(Ps, Ns)
    starts.append((cost(a0, c0), a0, c0))
    for a in _hemisphere(400):
        c = _best_point_for_direction(Ps, Ns, a)
        starts.append((cost(a, c), a, c))
    starts.sort(key=lambda t: t[0])
    picked = []
    for st in starts:
        if all(abs(np.dot(st[1], q[1])) < np.cos(np.radians(10)) for q in picked):
            picked.append(st)
        if len(picked) >= 12:
            break

    def judge(a, c):  # robust: medians, so stray points do not matter
        return cost(a, c) + profile_weight * float(np.median(np.abs(profile_residual(Ps, a, c, Ls))))

    best = None
    for _, a, c in picked:
        e1, e2 = _perp_basis(a)

        def unpack(x, a=a, c=c, e1=e1, e2=e2):
            aa = a + x[0] * e1 + x[1] * e2
            aa /= np.linalg.norm(aa)
            return aa, c + x[2] * e1 + x[3] * e2

        sol = least_squares(lambda x: residuals(*unpack(x)), np.zeros(4), loss="soft_l1",
                            f_scale=0.01, x_scale=[0.05, 0.05, 5, 5], max_nfev=200)
        aa, cc = unpack(sol.x)
        cc = cc - aa * np.dot(cc, aa)
        j = judge(aa, cc)
        if best is None or j < best[0]:
            best = (j, aa, cc)
    _, a, c = best
    return a, c, float(np.median(np.abs(axis_residual(P, N, a, c))))


def segment_faces(P: np.ndarray, N: np.ndarray, var: np.ndarray, tree: cKDTree,
                  k: int = 8, max_turn_deg: float = 12.0, max_var: float = 0.03) -> np.ndarray:
    """Split the sherd into its two big smooth faces and the rest.

    Neighbouring points are linked when both lie on a smooth patch and their
    normals turn by less than ``max_turn_deg``. The sharp corner where a face
    meets a break cuts these links, so the two largest linked pieces are the
    outside and inside faces (which is which is decided later). Returns
    0 / 1 for the two faces and 2 for everything else (breaks, rim).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, idx = tree.query(P, k=k + 1)
    i = np.repeat(np.arange(len(P)), k)
    j = idx[:, 1:].ravel()
    ok = ((np.abs(np.einsum("ij,ij->i", N[i], N[j])) > np.cos(np.radians(max_turn_deg)))
          & (var[i] < max_var) & (var[j] < max_var))
    g = coo_matrix((np.ones(ok.sum()), (i[ok], j[ok])), shape=(len(P), len(P)))
    _, lab = connected_components(g, directed=False)
    sizes = np.bincount(lab)
    big = np.argsort(sizes)[::-1][:2]
    face = np.full(len(P), 2, np.int8)
    face[lab == big[0]] = 0
    if len(big) > 1 and sizes[big[1]] > 0.1 * sizes[big[0]]:
        face[lab == big[1]] = 1
    return face, lab


def _profile(h: np.ndarray, r: np.ndarray, bin_mm: float = 2.0):
    """Median radius of a face at each height, as an interpolating function."""
    b = np.floor(h / bin_mm).astype(int)
    keys = np.unique(b)
    hb = np.array([h[b == k].mean() for k in keys])
    rb = np.array([np.median(r[b == k]) for k in keys])
    return lambda x: np.interp(x, hb, rb)


@dataclass
class Sherd3D:
    """One scanned sherd, ready for matching. Distances are in the scan's
    units (millimetres for the generated pots)."""

    name: str
    points: np.ndarray            # (N, 3) as scanned
    colors: np.ndarray            # (N, 3) uint8
    frame: np.ndarray             # 4x4: scan coords -> sherd frame (axis = z)
    spacing: float                # typical distance between points
    cyl: np.ndarray               # (N, 3) per point: alpha, h, r in the sherd frame
    face: np.ndarray              # (N,) 0 outside, 1 inside, 2 break/rim
    R: float                      # typical outside radius (mm)
    axis_error: float             # median axis residual (radians)
    # Edge curve along the outside face, every ``step`` mm, anticlockwise in (u, h).
    edge: np.ndarray = field(default=None)          # (M, 4): alpha, h, r, thickness
    edge_color: np.ndarray = field(default=None)    # (M, 3) float
    natural: np.ndarray = field(default=None)       # (M,) bool: rim/base, not a break
    step: float = 1.0
    mask: np.ndarray = field(default=None)          # outside face, unrolled (u, h) raster
    mask_origin: tuple = (0.0, 0.0)                 # (u0, h0) of pixel (0, 0)
    mask_px: float = 0.5
    sample: np.ndarray = field(default=None)        # a few hundred (alpha, h) points of the faces
    inner_edge: np.ndarray = field(default=None)    # (K, 2): alpha, h of the inside face's edge
    normals: np.ndarray = field(default=None)
    skin: np.ndarray = field(default=None)          # (N,) bool: points on the outside surface
    edge_slope: np.ndarray = field(default=None)    # (M,) dr/dh of the outside surface at the edge

    @property
    def n_points(self) -> int:
        return len(self.points)

    @property
    def area(self) -> float:
        return float(self.mask.sum()) * self.mask_px ** 2

    def inside_mask(self, alpha: np.ndarray, h: np.ndarray, erode: int = 0) -> np.ndarray:
        """Whether (alpha, h) points (this sherd's frame) fall on its outside face."""
        m = self.mask if erode == 0 else _erode(self.mask, erode)
        x = np.round((alpha * self.R - self.mask_origin[0]) / self.mask_px).astype(np.int64)
        y = np.round((h - self.mask_origin[1]) / self.mask_px).astype(np.int64)
        ok = (x >= 0) & (x < m.shape[1]) & (y >= 0) & (y < m.shape[0])
        out = np.zeros(len(alpha), bool)
        out[ok] = m[y[ok], x[ok]] > 0
        return out


_ERODED: dict = {}


def _erode(mask: np.ndarray, n: int) -> np.ndarray:
    key = (id(mask), n)
    if key not in _ERODED:
        _ERODED[key] = cv2.erode(mask, np.ones((2 * n + 1, 2 * n + 1), np.uint8))
    return _ERODED[key]


def _outline(u: np.ndarray, h: np.ndarray, px: float, close: int):
    """Raster of the points in the (u, h) plane, holes filled, largest piece kept."""
    u0, h0 = u.min() - 4 * px * close, h.min() - 4 * px * close
    W = int((u.max() - u0) / px) + 4 * close + 3
    Hh = int((h.max() - h0) / px) + 4 * close + 3
    img = np.zeros((Hh, W), np.uint8)
    img[np.round((h - h0) / px).astype(int), np.round((u - u0) / px).astype(int)] = 255
    k = np.ones((2 * close + 1, 2 * close + 1), np.uint8)
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(img, connectivity=8)
    if n > 1:
        img = np.where(lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]), 255, 0).astype(np.uint8)
    cnts, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(img)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    c = max(cnts, key=cv2.contourArea)[:, 0, :].astype(float)
    return filled, (u0, h0), c


def _resample(curve: np.ndarray, step: float) -> np.ndarray:
    """Closed polyline resampled at equal arc length."""
    pts = np.vstack([curve, curve[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(int(s[-1] / step), 8)
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)


def _smooth_closed(c: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return c
    pad = np.vstack([c[-k:], c, c[:k]])
    ker = np.ones(k) / k
    out = np.stack([np.convolve(pad[:, j], ker, mode="same") for j in range(2)], 1)
    return out[k:-k]


def prepare_sherd(name: str, points: np.ndarray, colors: np.ndarray | None = None,
                  step: float = 1.0) -> Sherd3D:
    P = np.asarray(points, float)
    if colors is None:
        colors = np.full((len(P), 3), 170, np.uint8)
    tree = cKDTree(P)
    d, _ = tree.query(P, k=2)
    spacing = float(np.median(d[:, 1]))
    N, var = estimate_normals(P)
    face, comp = segment_faces(P, N, var, tree)

    # Axis from the two faces only (the breaks do not obey the rule).
    on_face = face < 2
    a, c, err = fit_axis(P[on_face] - P.mean(0), N[on_face], face[on_face])
    c = c + P.mean(0)

    # Frame: z along the axis, x towards the sherd's centre, origin on the axis.
    g = P.mean(0)
    o = c + a * np.dot(g - c, a)
    x = g - o
    x -= a * np.dot(x, a)
    x /= np.linalg.norm(x)
    y = np.cross(a, x)
    F = np.eye(4)
    F[:3, :3] = np.stack([x, y, a])
    F[:3, 3] = -F[:3, :3] @ o
    Q = P @ F[:3, :3].T + F[:3, 3]
    r = np.hypot(Q[:, 0], Q[:, 1])
    alpha = np.arctan2(Q[:, 1], Q[:, 0])
    h = Q[:, 2]
    # The outside face is the one farther from the axis.
    if (face == 0).any() and (face == 1).any() and np.median(r[face == 0]) < np.median(r[face == 1]):
        face = np.where(face == 0, 1, np.where(face == 1, 0, face)).astype(np.int8)
    # Smaller smooth patches cut off from the main faces (a lobe joined by a
    # narrow neck, say) join the face whose height-radius profile they follow.
    if (face == 0).any() and (face == 1).any():
        p_out = _profile(h[face == 0], r[face == 0])
        p_in = _profile(h[face == 1], r[face == 1])
        t_typ = float(np.median(p_out(h[face == 0]) - p_in(h[face == 0])))
        sizes = np.bincount(comp)
        main = {comp[face == 0][0], comp[face == 1][0]}
        for cid in np.nonzero(sizes >= 30)[0]:
            if cid in main:
                continue
            sel = comp == cid
            d_out = np.median(np.abs(r[sel] - p_out(h[sel])))
            d_in = np.median(np.abs(r[sel] - p_in(h[sel])))
            if min(d_out, d_in) < 0.15 * t_typ:
                face[sel] = 0 if d_out < d_in else 1

    R = float(np.median(r[face == 0])) if (face == 0).any() else float(np.median(r))
    # The "skin": face points plus break points within a hair of the outside
    # surface. Its outline is the break line on the outside face, right up
    # to the corner (the face alone stops short of the rounded corner).
    skin = face == 0
    if (face == 0).any() and (face == 1).any():
        p_out = _profile(h[face == 0], r[face == 0])
        hair = max(0.08 * t_typ, 0.4)
        skin = skin | ((face == 2) & (np.abs(r - p_out(h)) < hair))
    s = Sherd3D(name, P, np.asarray(colors, np.uint8), F, spacing, np.stack([alpha, h, r], 1),
                face, R, err, step=step, normals=N, skin=skin)
    _trace_edge(s)
    return s


def _trace_edge(s: Sherd3D) -> None:
    alpha, h, r = s.cyl.T
    out = s.skin
    u = alpha * s.R
    px = max(s.spacing * 0.75, 0.2)
    close = 2
    mask, origin, cnt = _outline(u[out], h[out], px, close)
    s.mask, s.mask_origin, s.mask_px = mask, origin, px
    cu = cnt[:, 0] * px + origin[0]
    ch = cnt[:, 1] * px + origin[1]
    curve = _smooth_closed(np.stack([cu, ch], 1), 3)
    # Push the traced boundary half a pixel outwards (it runs through the
    # centres of the border pixels, i.e. slightly inside the face).
    tang = np.roll(curve, -1, 0) - np.roll(curve, 1, 0)
    nrm = np.stack([tang[:, 1], -tang[:, 0]], 1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    # Orientation: make the polygon anticlockwise in (u, h); then outward is (t_h, -t_u).
    area = 0.5 * np.sum(curve[:, 0] * np.roll(curve[:, 1], -1) - np.roll(curve[:, 0], -1) * curve[:, 1])
    if area < 0:
        curve = curve[::-1]
        tang = -tang[::-1]
        nrm = np.stack([tang[:, 1], -tang[:, 0]], 1)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    curve = curve + 0.5 * px * nrm
    E = _resample(curve, s.step)
    ea = E[:, 0] / s.R
    eh = E[:, 1]
    # Radius, wall thickness and paint colour just inside the edge.
    paint = s.face == 0
    tree_out = cKDTree(np.stack([u[paint], h[paint]], 1))
    _, idx = tree_out.query(E, k=12)
    out_idx = np.nonzero(paint)[0][idx]
    er = np.median(r[out_idx], axis=1)
    inner = s.face == 1
    if inner.any():
        dt, _ = cKDTree(s.points[inner]).query(s.points[out_idx.ravel()])
        et = np.median(dt.reshape(out_idx.shape), axis=1)
    else:
        et = np.zeros(len(E))
    col = s.colors[out_idx].astype(float).mean(1)
    # Slope dr/dh of the outside surface next to the edge (least squares
    # over the nearest face points). Matching sherds must agree on it.
    _, idx30 = tree_out.query(E, k=40)
    nb = np.nonzero(paint)[0][idx30]
    hn, rn = h[nb], r[nb]
    hc = hn - hn.mean(1, keepdims=True)
    slope = (hc * (rn - rn.mean(1, keepdims=True))).sum(1) / np.maximum((hc ** 2).sum(1), 1e-9)
    s.edge_slope = slope
    natural = natural_edge(E, s.step) | _natural_from_rim_face(s, E, u, h, r)
    s.edge = np.stack([ea, eh, er, et], 1)
    s.edge_color = col
    s.natural = natural

    if inner.sum() > 20:
        _, iorg, icnt = _outline(u[inner], h[inner], px, close)
        s.inner_edge = np.stack([(icnt[:, 0] * px + iorg[0]) / s.R, icnt[:, 1] * px + iorg[1]], 1)
    faces = np.nonzero(s.face < 2)[0]
    pick = faces[np.linspace(0, len(faces) - 1, min(600, len(faces))).astype(int)]
    s.sample = np.stack([alpha[pick], h[pick]], 1)


def natural_edge(E: np.ndarray, step: float, half_window_mm: float = 10.0,
                 max_slope: float = 0.08, max_dev: float = 0.8) -> np.ndarray:
    """Mark parts of the edge that run level and straight around the pot.

    A rim or a base is a circle at one height, so unrolled it is a straight
    level line; a break almost never is, over 20 mm, to within 0.8 mm
    (for 80% of the points, so a few chipped notches do not count). ``E`` holds (u, h) points every ``step`` mm.
    """
    n = len(E)
    w = max(3, int(half_window_mm / step))
    if n < 2 * w + 1:
        return np.zeros(n, bool)
    idx = (np.arange(n)[:, None] + np.arange(-w, w + 1)[None]) % n
    U, Hh = E[idx, 0], E[idx, 1]
    Uc = U - U.mean(1, keepdims=True)
    slope = (Uc * (Hh - Hh.mean(1, keepdims=True))).sum(1) / np.maximum((Uc ** 2).sum(1), 1e-9)
    res = Hh - Hh.mean(1, keepdims=True) - slope[:, None] * Uc
    dev = np.quantile(np.abs(res), 0.8, axis=1)
    flags = (np.abs(slope) < max_slope) & (dev < max_dev)
    # A flagged window marks all its points, then short runs are dropped.
    grown = np.zeros(n, bool)
    for k in range(-w // 2, w // 2 + 1):
        grown |= np.roll(flags, k)
    return _min_runs(grown, int(1.5 * half_window_mm / step))


def _natural_from_rim_face(s: Sherd3D, E: np.ndarray, u, h, r, half_u: float = 10.0,
                           half_h: float = 4.0, max_dev: float = 0.5,
                           max_slope: float = 0.08) -> np.ndarray:
    """Second test for rims, using the rim surface itself rather than the
    traced line: next to a rim, the non-face points fit  h = a + b u + c r
    (a level circle, possibly bevelled) to within ``max_dev`` over 20 mm."""
    brk = s.face == 2
    if brk.sum() < 30:
        return np.zeros(len(E), bool)
    ub, hb, rb = u[brk], h[brk], r[brk]
    tree = cKDTree(np.stack([ub / half_u, hb / half_h], 1))
    lists = tree.query_ball_point(np.stack([E[:, 0] / half_u, E[:, 1] / half_h], 1), r=1.0, p=np.inf)
    out = np.zeros(len(E), bool)
    for i, near in enumerate(lists):
        if len(near) < 40:
            continue
        near = np.asarray(near)
        if np.ptp(ub[near]) < 1.5 * half_u:  # must run along most of the window
            continue
        X = np.stack([np.ones(len(near)), ub[near] - E[i, 0], rb[near] - rb[near].mean()], 1)
        coef, *_ = np.linalg.lstsq(X, hb[near], rcond=None)
        res = np.abs(hb[near] - X @ coef)
        out[i] = abs(coef[1]) < max_slope and np.quantile(res, 0.8) < max_dev
    return _min_runs(out, int(half_u / s.step))


def _min_runs(flags: np.ndarray, n: int) -> np.ndarray:
    """Drop True runs shorter than n (on a closed loop)."""
    if flags.all() or not flags.any():
        return flags
    out = flags.copy()
    start = np.argmin(flags)  # begin at a False so runs do not wrap
    f = np.roll(flags, -start)
    i = 0
    m = len(f)
    while i < m:
        if f[i]:
            j = i
            while j < m and f[j]:
                j += 1
            if j - i < n:
                out[(np.arange(i, j) + start) % m] = False
            i = j
        else:
            i += 1
    return out


def load_sherds(folder: str | Path, step: float = 1.0) -> list[Sherd3D]:
    files = sorted(Path(folder).glob("*.pcd"))
    files = [f for f in files if f.stem not in ("whole_pot", "reassembled")]
    if not files:
        raise SystemExit(f"No .pcd files found in {folder}")
    out = []
    for f in files:
        pc = read_pcd(f)
        out.append(prepare_sherd(f.name, pc.points, pc.colors, step))
    return out


def has_point_clouds(path: str | Path) -> bool:
    p = Path(path)
    return p.is_dir() and any(p.glob("*.pcd"))
