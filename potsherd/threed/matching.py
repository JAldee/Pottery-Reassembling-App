"""Find how pairs of sherds could fit together along their breaks.

Once each sherd's symmetry axis is known, placing sherd B against sherd A
leaves only three unknowns (the axes must coincide):

* ``s`` = +1 or -1: whether B is upside down relative to A,
* ``da``: a turn about the axis (angle),
* ``dh``: a slide along the axis (height).

In cylindrical coordinates the move is  (alpha, h, r) -> (s alpha + da,
s h + dh, r),  so radii must already agree: a strong test that photos do
not have.

**Edge descriptor.** At edge point i (every 1 mm along the outside break
line) and for offsets k = +-2, +-4, ... mm along the edge we record

    [ r_i (alpha_{i+k} - alpha_i),  h_{i+k} - h_i ]       (shape)
    and  r_i,  t_i                                       (radius, thickness)

the cylindrical descriptor [dh, r dalpha, r, t]. Two sherds that share a
break run along it in opposite directions, so B's descriptor is read
backwards (k -> -k), and if B is upside down its dalpha and dh change sign.

**Candidates.** Pairs (i, j) with the closest descriptors each propose a
move (s, da, dh). Each proposal is refined like ICP, but for a translation
in the (r alpha, h) plane only, using just the points that touch (so the
matched stretch of edge can be any length: flexible matching rather than a
fixed window). A proposal is kept if enough edge touches (``contact``),
radii, thicknesses and the slope dr/dh of the outside surface agree along
it (the surface must continue smoothly across the break), and the two
sherds do not overlap.
The colours next to the break on both sides are compared too.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..core import PairMatch
from .sherd import Sherd3D


@dataclass
class MatchSettings3D:
    offsets_mm: tuple = (2, 4, 6, 8, 11, 14)
    seeds: int = 60              # descriptor pairs tried per sherd pair and flip
    touch: float = 1.0           # mm: edge points this close count as touching
    radius_tol: float = 1.2      # mm: radii must agree this well where they touch
    thick_tol: float = 1.0       # mm
    slope_tol: float = 0.2       # dr/dh of the outside surface must agree this well
    min_contact: float = 12.0    # mm of touching edge for a fit to be kept
    max_overlap: float = 0.02    # fraction of a sherd's face allowed inside the other
    color_scale: float = 25.0    # typical-colour difference (RGB) that cuts the score by e
    keep: int = 3                # best fits kept per pair


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def move(T: np.ndarray, alpha: np.ndarray, h: np.ndarray):
    """Apply an axis-preserving move (4x4) to cylindrical coordinates."""
    s = 1.0 if T[2, 2] > 0 else -1.0
    da = np.arctan2(T[1, 0], T[0, 0])
    return wrap(s * alpha + da), s * h + T[2, 3]


def axis_move(s: float, da: float, dh: float) -> np.ndarray:
    """4x4 matrix of the move (alpha, h) -> (s alpha + da, s h + dh)."""
    c, n = np.cos(da), np.sin(da)
    Rz = np.array([[c, -n, 0], [n, c, 0], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = Rz @ np.diag([1.0, s, s])
    T[2, 3] = dh
    return T


def _descriptors(S: Sherd3D, offsets_steps: np.ndarray, flip: float, backwards: bool) -> np.ndarray:
    a, h, r = S.edge[:, 0], S.edge[:, 1], S.edge[:, 2]
    n = len(a)
    k = -offsets_steps if backwards else offsets_steps
    idx = (np.arange(n)[:, None] + k[None]) % n
    da = wrap(a[idx] - a[:, None]) * r[:, None] * flip
    dh = (h[idx] - h[:, None]) * flip
    return np.concatenate([da, dh], 1)


def _overlap(A: Sherd3D, B: Sherd3D, T: np.ndarray) -> float:
    """Fraction of B's face (moved by T into A's frame) lying on A's face."""
    a, h = move(T, B.sample[:, 0], B.sample[:, 1])
    erode = max(1, int(round(1.0 / A.mask_px)))
    return float(A.inside_mask(a, h, erode).mean())


def overlap_both(A: Sherd3D, B: Sherd3D, T: np.ndarray) -> float:
    Ti = np.linalg.inv(T)
    return max(_overlap(A, B, T), _overlap(B, A, Ti))


class EdgeIndex:
    """Edge points of a sherd in its own (r alpha, h) plane, for fast lookups."""

    def __init__(self, S: Sherd3D):
        self.S = S
        self.ok = ~S.natural
        e = S.edge[self.ok]
        self.e = e
        self.col = S.edge_color[self.ok]
        self.slope = S.edge_slope[self.ok]
        self.tree = cKDTree(np.stack([e[:, 0] * S.R, e[:, 1]], 1))

    def touch(self, B: Sherd3D, T: np.ndarray, st: MatchSettings3D, radius: float):
        """B's (non-natural) edge points moved by T, and their nearest A edge point."""
        okb = ~B.natural
        a, h = move(T, B.edge[okb, 0], B.edge[okb, 1])
        d, j = self.tree.query(np.stack([a * self.S.R, h], 1), distance_upper_bound=radius)
        hit = np.isfinite(d)
        jj = np.where(hit, j, 0)
        dr = np.abs(B.edge[okb, 2] - self.e[jj, 2])
        dt = np.abs(B.edge[okb, 3] - self.e[jj, 3])
        good = hit & (dr < st.radius_tol) & (dt < st.thick_tol)
        return a, h, jj, d, good, okb


def evaluate(IA: EdgeIndex, B: Sherd3D, T: np.ndarray, st: MatchSettings3D):
    """Refine the move T (B frame -> A frame) and measure the fit."""
    A = IA.S
    s = 1.0 if T[2, 2] > 0 else -1.0
    da = np.arctan2(T[1, 0], T[0, 0])
    dh = T[2, 3]
    for radius in (4.0, 2.5, 1.5, 1.5):
        T = axis_move(s, da, dh)
        a, h, jj, d, good, _ = IA.touch(B, T, st, radius)
        if good.sum() < 5:
            return None
        da += float(np.median(wrap(IA.e[jj[good], 0] - a[good])))
        dh += float(np.median(IA.e[jj[good], 1] - h[good]))
    T = axis_move(s, da, dh)
    a, h, jj, d, good, okb = IA.touch(B, T, st, st.touch)
    # Count each stretch once, on whichever side has fewer touching points.
    contact = float(min(good.sum(), len(np.unique(jj[good])))) * B.step
    if contact < st.min_contact:
        return None
    ov = overlap_both(A, B, T)
    if ov > st.max_overlap:
        return None
    colB = B.edge_color[okb][good]
    colA = IA.col[jj[good]]
    color_diff = float(np.median(np.linalg.norm(colA - colB, axis=1)))  # median: painted lines that cross the break at a slight offset do not count
    dr = float(np.abs(B.edge[okb, 2][good] - IA.e[jj[good], 2]).mean())
    # The outside surface must continue smoothly across the break: same
    # slope dr/dh on both sides (upside down, B's slope changes sign).
    dslope = float(np.median(np.abs(IA.slope[jj[good]] - s * B.edge_slope[okb][good])))
    if dslope > st.slope_tol:
        return None
    score = contact * float(np.exp(-color_diff / st.color_scale)) * float(np.exp(-dr / 2.0))
    return T, score, contact, color_diff, ov


def match_pair(A: Sherd3D, B: Sherd3D, ia: int, ib: int, st: MatchSettings3D,
               IA: EdgeIndex | None = None) -> list[PairMatch]:
    IA = IA or EdgeIndex(A)
    steps = np.array([o / A.step for o in st.offsets_mm], int)
    steps = np.concatenate([steps, -steps])
    DA = _descriptors(A, steps, 1.0, False)
    okA = np.nonzero(~A.natural)[0]
    okB = np.nonzero(~B.natural)[0]
    if len(okA) < 10 or len(okB) < 10:
        return []
    found = []
    for flip in (1.0, -1.0):
        DB = _descriptors(B, steps, flip, True)
        # Shape distance, plus radius and thickness differences.
        X = np.concatenate([DA[okA], 3 * A.edge[okA, 2:4]], 1)
        Y = np.concatenate([DB[okB], 3 * B.edge[okB, 2:4]], 1)
        d2 = (X ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None] - 2 * X @ Y.T
        flat = np.argsort(d2, axis=None)[:st.seeds * 4]
        tried: list[tuple[float, float]] = []
        for f in flat:
            i, j = okA[f // len(okB)], okB[f % len(okB)]
            da = float(wrap(A.edge[i, 0] - flip * B.edge[j, 0]))
            dh = float(A.edge[i, 1] - flip * B.edge[j, 1])
            if any(abs(wrap(da - a0)) * A.R < 3 and abs(dh - h0) < 3 for a0, h0 in tried):
                continue
            tried.append((da, dh))
            res = evaluate(IA, B, axis_move(flip, da, dh), st)
            if res is not None:
                T, score, contact, cd, ov = res
                found.append(PairMatch(ia, ib, T, score, contact, cd, ov))
            if len(tried) >= st.seeds:
                break
    # Keep the best few distinct fits.
    found.sort(key=lambda m: -m.score)
    out: list[PairMatch] = []
    for m in found:
        if all(_pose_gap(m.transform, o.transform, A.R) > 3 for o in out):
            out.append(m)
        if len(out) >= st.keep:
            break
    return out


def _pose_gap(T1, T2, R) -> float:
    if np.sign(T1[2, 2]) != np.sign(T2[2, 2]):
        return np.inf
    da = np.arctan2(T1[1, 0], T1[0, 0]) - np.arctan2(T2[1, 0], T2[0, 0])
    return float(np.hypot(wrap(da) * R, T1[2, 3] - T2[2, 3]))


def match_all(sherds: list[Sherd3D], st: MatchSettings3D | None = None, progress=None) -> list[PairMatch]:
    st = st or MatchSettings3D()
    idx = [EdgeIndex(s) for s in sherds]
    pairs = [(i, j) for i in range(len(sherds)) for j in range(i + 1, len(sherds))]
    out = []
    for n, (i, j) in enumerate(pairs, 1):
        out += match_pair(sherds[i], sherds[j], i, j, st, idx[i])
        if progress:
            progress(n, len(pairs))
    return out
