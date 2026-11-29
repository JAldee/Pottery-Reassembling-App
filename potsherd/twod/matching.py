"""Find which fragment edges fit together, and how.

For every pair of fragments (A, B):

1. Compare every short stretch of A's outline with every stretch of B's
   outline, run backwards (touching edges run in opposite directions).
   A good stretch pair bends in mirror-image ways and has matching colours.
2. For the most promising stretch pairs, work out the rotation and shift
   that lays B's stretch onto A's.
3. Polish that placement (an ICP-style refinement), then score it: how much
   edge touches, how well colours agree, and whether the pieces would
   overlap (which real pieces cannot do).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..core import PairMatch, apply, kabsch
from .fragment import Fragment2D


@dataclass
class MatchSettings:
    window: int = 20             # outline samples per stretch (x spacing = pixels)
    curvature_scale: float = 0.12
    color_scale: float = 12.0
    color_weight: float = 0.6
    shortlist: int = 600         # stretch pairs checked geometrically
    max_fit_error: float = 2.5   # pixels, for the stretch-to-stretch fit
    hypotheses: int = 40         # distinct placements polished per pair
    contact_distance: float = 2.5
    min_contact: float = 45.0    # pixels of touching edge to count as a match
    max_overlap_ratio: float = 0.015
    keep_per_pair: int = 3
    smooth_edge: float = 0.10    # edges less jagged than this look like the pot's own edge
    # Used only when both pieces have an inside photo too.
    inside_slack: float = 1.5    # pixels the inside photo may be off from its outside photo
    slant_min: float = 2.5       # pixels; below this a break counts as straight through the wall
    slant_tolerance: float = 2.0 # pixels
    slant_weight: float = 0.3    # how much the slant counts when shortlisting stretches
    inside_color_weight: float = 0.3


def _both(A: Fragment2D, B: Fragment2D) -> bool:
    return A.has_inside and B.has_inside


def _sqdist(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.maximum((X * X).sum(1)[:, None] + (Y * Y).sum(1)[None, :] - 2 * X @ Y.T, 0)


def overlap_area(fa: Fragment2D, Ta: np.ndarray, fb: Fragment2D, Tb: np.ndarray) -> float:
    """Pixels where the (slightly shrunk) pieces would sit on top of each other."""
    ca, cb = apply(Ta, fa.corners), apply(Tb, fb.corners)
    # Only the region where both bounding boxes meet matters.
    lo = np.maximum(np.floor(ca.min(0)), np.floor(cb.min(0))) - 1
    hi = np.minimum(np.ceil(ca.max(0)), np.ceil(cb.max(0))) + 1
    if np.any(hi <= lo):
        return 0.0
    size = (int(hi[0] - lo[0]) + 1, int(hi[1] - lo[1]) + 1)
    off = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]])
    wa = cv2.warpAffine(fa.core_mask.astype(np.uint8), (off @ Ta)[:2], size, flags=cv2.INTER_NEAREST)
    wb = cv2.warpAffine(fb.core_mask.astype(np.uint8), (off @ Tb)[:2], size, flags=cv2.INTER_NEAREST)
    return float(np.count_nonzero(wa & wb))


def _refine(A_tree: cKDTree, A: Fragment2D, B: Fragment2D, T: np.ndarray) -> np.ndarray:
    for thr in (8.0, 6.0, 4.0, 3.0, 3.0, 2.5):
        d, idx = A_tree.query(apply(T, B.points))
        sel = d < thr
        if sel.sum() < 8:
            break
        T = kabsch(B.points[sel], A.points[idx[sel]])
    return T


def inside_touch(A: Fragment2D, B: Fragment2D, T: np.ndarray, A_inner: cKDTree,
                 s: "MatchSettings") -> np.ndarray:
    """Which of B's inside-face outline points touch A's when B sits at ``T``.

    Each inside photo was laid on its outside photo by matching outlines,
    which can be off by a pixel or two. So the inside edges are allowed a
    small extra nudge before we check where they touch.
    """
    P = apply(T, B.inner_points)
    d, idx = A_inner.query(P)
    for thr in (s.inside_slack + 3.0, s.inside_slack + 1.5, s.contact_distance + 1.0):
        sel = d < thr
        if sel.sum() < 8:
            break
        V = kabsch(P[sel], A.inner_points[idx[sel]])
        if np.linalg.norm(apply(V, P) - P, axis=1).max() > s.inside_slack:
            break  # only a small correction is allowed
        d, idx = A_inner.query(apply(V, P))
    return d < s.contact_distance + 0.5


def slant_agreement(A: Fragment2D, B: Fragment2D, T: np.ndarray, A_inner: cKDTree,
                    touch: np.ndarray, idx: np.ndarray, s: "MatchSettings") -> float | None:
    """Do the two pieces share the same slanted break? Returns 0..1, or None.

    Only the stretches where the break is clearly slanted are informative:
    there the inside edge is not where the outside edge is, and for true
    neighbours the inside edges must still meet. Where the break runs
    straight through the wall, the inside edge repeats the outside one and
    tells us nothing new, so those stretches are skipped (None if that is
    all of it).
    """
    oa, ob = A.offsets[idx], B.offsets
    slanted = touch & ((np.abs(ob) > s.slant_min) | (np.abs(oa) > s.slant_min))
    if slanted.sum() < 6:
        return None
    # Where one sticks out, the other must stay back by the same amount ...
    mirror = float(np.mean(np.abs(oa + ob)[slanted] < s.slant_tolerance))
    # ... and the inside edges must meet.
    inner_ok = inside_touch(A, B, T, A_inner, s)
    _, near = cKDTree(B.inner_points).query(B.points[slanted])
    return 0.5 * (mirror + float(inner_ok[near].mean()))


def evaluate(A: Fragment2D, B: Fragment2D, T: np.ndarray, A_tree: cKDTree,
             s: MatchSettings, A_inner: cKDTree | None = None) -> PairMatch | None:
    d, idx = A_tree.query(apply(T, B.points))
    touch = d < s.contact_distance
    contact = float(touch.sum() * B.spacing)
    if contact < s.min_contact:
        return None
    cdiff = float(np.linalg.norm(B.colors[touch] - A.colors[idx[touch]], axis=1).mean())
    ov = overlap_area(A, np.eye(3), B, T)
    if ov > s.max_overlap_ratio * min(A.area, B.area):
        return None
    # Wiggly edges are much more telling than straight ones: reward bending.
    bend = float(np.abs(B.curvature[touch]).mean())
    score = contact * np.exp(-cdiff / 25.0) * (0.5 + min(bend / 0.15, 1.5))
    # A smooth edge is usually an original edge of the pot (rim, base), not
    # a break, so it should not be joined to anything.
    rough = 0.5 * (float(B.roughness[touch].mean()) + float(A.roughness[idx[touch]].mean()))
    score *= float(np.clip((rough - s.smooth_edge) / 0.15, 0.1, 1.0))
    if A_inner is not None and _both(A, B):
        agree = slant_agreement(A, B, T, A_inner, touch, idx, s)
        if agree is not None:
            score *= 0.25 + 1.0 * agree ** 2
        icdiff = float(np.linalg.norm(B.inner_colors[touch] - A.inner_colors[idx[touch]], axis=1).mean())
        score *= np.exp(-icdiff / 50.0)
    return PairMatch(A.id, B.id, T, score, contact, cdiff, ov)


def match_pair(A: Fragment2D, B: Fragment2D, s: MatchSettings | None = None) -> list[PairMatch]:
    s = s or MatchSettings()
    L = s.window
    nA, nB = len(A.points), len(B.points)
    if nA < L or nB < L:
        return []
    iA = (np.arange(nA)[:, None] + np.arange(L)[None, :]) % nA
    iB = (np.arange(nB)[:, None] - np.arange(L)[None, :]) % nB  # backwards

    KA, KB = A.curvature[iA], -B.curvature[iB]
    CA = A.colors[iA].reshape(nA, -1)
    CB = B.colors[iB].reshape(nB, -1)
    D = (_sqdist(KA, KB) / (L * s.curvature_scale ** 2)
         + s.color_weight * _sqdist(CA, CB) / (L * s.color_scale ** 2))
    if _both(A, B):
        # The slant of the break, seen from each side, is mirror-image.
        D += s.slant_weight * _sqdist(A.offsets[iA], -B.offsets[iB]) / (L * s.slant_tolerance ** 2)
        IA = A.inner_colors[iA].reshape(nA, -1)
        IB = B.inner_colors[iB].reshape(nB, -1)
        D += s.inside_color_weight * _sqdist(IA, IB) / (L * s.color_scale ** 2)

    k = min(s.shortlist, D.size - 1)
    flat = np.argpartition(D.ravel(), k)[:k]
    flat = flat[np.argsort(D.ravel()[flat])]

    A_tree = cKDTree(A.points)
    A_inner = cKDTree(A.inner_points) if _both(A, B) else None
    found: list[np.ndarray] = []
    results: list[PairMatch] = []
    for f in flat:
        i, j = divmod(int(f), nB)
        P, Q = B.points[iB[j]], A.points[iA[i]]
        T = kabsch(P, Q)
        if np.sqrt(((apply(T, P) - Q) ** 2).sum(1).mean()) > s.max_fit_error:
            continue
        # Skip placements we already tried (same angle and position).
        dup = False
        for U in found:
            ang = np.arctan2(T[1, 0], T[0, 0]) - np.arctan2(U[1, 0], U[0, 0])
            ang = abs((ang + np.pi) % (2 * np.pi) - np.pi)
            c = B.points.mean(0)
            if ang < np.radians(6) and np.linalg.norm(apply(T, c[None]) - apply(U, c[None])) < 10:
                dup = True
                break
        if dup:
            continue
        found.append(T)
        m = evaluate(A, B, _refine(A_tree, A, B, T), A_tree, s, A_inner)
        if m is not None:
            results.append(m)
        if len(found) >= s.hypotheses:
            break
    results.sort(key=lambda m: -m.score)
    return results[: s.keep_per_pair]


def match_all(frags: list[Fragment2D], s: MatchSettings | None = None,
              progress=None) -> list[PairMatch]:
    s = s or MatchSettings()
    out: list[PairMatch] = []
    pairs = list(combinations(range(len(frags)), 2))
    for n, (a, b) in enumerate(pairs):
        out.extend(match_pair(frags[a], frags[b], s))
        if progress:
            progress(n + 1, len(pairs))
    return out
