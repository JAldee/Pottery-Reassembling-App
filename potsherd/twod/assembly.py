"""Put the whole pot together from the pairwise matches.

Start from the biggest fragment. Then, again and again, add the fragment
whose best match fits most firmly against everything already placed,
as long as it does not overlap any placed piece. Fragments that cannot
be joined start a new group (for example when pieces are missing).

Two clean-up steps fix the mistakes this step-by-step approach makes:

* **Settle** (``settle``): small fitting errors add up along a chain of
  pieces. Every few additions, each piece is nudged to fit *all* of its
  neighbours at once, not just the one it was joined to, which spreads the
  error out instead of letting it pile up.
* **Undo and redo** (``repair``): at the end, each piece is lifted out and
  every place it could go is tried again. If another spot fits the rest of
  the pot clearly better, the piece moves there.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..core import Assembly, PairMatch, apply, kabsch
from .fragment import Fragment2D
from .matching import overlap_area


def assemble(frags: list[Fragment2D], matches: list[PairMatch], contact_distance: float = 2.5,
             max_overlap_ratio: float = 0.015, candidates_per_step: int = 15,
             settle_every: int = 4, repair_rounds: int = 2,
             set_aside_doubtful: bool = True) -> Assembly:
    edges = matches + [m.reversed() for m in matches]
    unplaced = set(range(len(frags)))
    result = Assembly()

    while unplaced:
        start = max(unplaced, key=lambda k: frags[k].area)
        group = {start: np.eye(3)}
        unplaced.discard(start)
        while True:
            options = sorted((e for e in edges if e.a in group and e.b in unplaced),
                             key=lambda e: -e.score)[:candidates_per_step]
            if not options:
                break
            placed_pts = np.vstack([apply(group[k], frags[k].points) for k in group])
            tree = cKDTree(placed_pts)
            best, best_support, best_pose = None, -1.0, None
            for e in options:
                pose = group[e.a] @ e.transform
                B = frags[e.b]
                limit = max_overlap_ratio * B.area
                if any(overlap_area(frags[k], group[k], B, pose) > limit for k in group):
                    continue
                d, _ = tree.query(apply(pose, B.points))
                # Total edge touching all placed pieces, not just one neighbour.
                support = e.score * (1.0 + 0.5 * (np.count_nonzero(d < contact_distance) * B.spacing
                                                  / max(e.contact, 1.0) - 1.0))
                if support > best_support:
                    best, best_support, best_pose = e, support, pose
            if best is None:
                break
            group[best.b] = best_pose
            unplaced.discard(best.b)
            result.joins.append(best)
            if settle_every and len(group) % settle_every == 0:
                settle(frags, group, fixed=start, sweeps=3)
        if len(group) > 2:
            settle(frags, group, fixed=start)
            for _ in range(repair_rounds):
                if not repair(frags, group, edges, contact_distance, max_overlap_ratio):
                    break
                settle(frags, group, fixed=start)
        if set_aside_doubtful and len(group) > 2:
            for k in doubtful(frags, group, edges, start, contact_distance, max_overlap_ratio):
                del group[k]
                result.groups.append({k: np.eye(3)})
                result.joins = [j for j in result.joins if k not in (j.a, j.b)]
        result.groups.append(group)
    result.groups.sort(key=len, reverse=True)
    return result


def stand_upright(frags: list[Fragment2D], asm: Assembly,
                  truth: dict[str, np.ndarray] | None = None) -> Assembly:
    """Turn each group to a natural viewing angle (only changes the picture).

    With a known answer, match the original picture's orientation. Otherwise
    turn the group so its longest direction points up and down.
    """
    groups = []
    for g in asm.groups:
        ref = max(g, key=lambda k: frags[k].area)
        if truth and frags[ref].name in truth:
            S = np.linalg.inv(g[ref] @ np.linalg.inv(truth[frags[ref].name]))
        else:
            pts = np.vstack([apply(T, frags[k].points) for k, T in g.items()])
            c = pts.mean(0)
            w, v = np.linalg.eigh(np.cov((pts - c).T))
            major = v[:, np.argmax(w)]
            ang = np.pi / 2 - np.arctan2(major[1], major[0])
            R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
            S = R @ np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1]])
        groups.append({k: S @ T for k, T in g.items()})
    return Assembly(groups=groups, joins=asm.joins)


def _contact(frags, group, k, pose, trees, contact_distance) -> float:
    """Length of edge that piece ``k`` at ``pose`` shares with the other placed pieces."""
    pts = apply(pose, frags[k].points)
    touching = np.zeros(len(pts), bool)
    for j, tree in trees.items():
        if j != k:
            d, _ = tree.query(pts, distance_upper_bound=contact_distance)
            touching |= d < contact_distance
    return float(touching.sum() * frags[k].spacing)


def settle(frags: list[Fragment2D], group: dict[int, np.ndarray], fixed: int,
           sweeps: int = 8, reach: float = 4.0) -> None:
    """Nudge every piece to fit all of its neighbours at once (in place)."""
    keys = [k for k in group if k != fixed]
    for _ in range(sweeps):
        world = {k: apply(T, frags[k].points) for k, T in group.items()}
        trees = {k: cKDTree(p) for k, p in world.items()}
        for k in keys:
            src, dst = [], []
            pts = apply(group[k], frags[k].points)
            for j, tree in trees.items():
                if j == k:
                    continue
                d, idx = tree.query(pts, distance_upper_bound=reach)
                sel = np.isfinite(d)
                src.append(frags[k].points[sel])
                dst.append(world[j][idx[sel]])
            src, dst = np.vstack(src), np.vstack(dst)
            if len(src) >= 10:
                group[k] = kabsch(src, dst)
                world[k] = apply(group[k], frags[k].points)
                trees[k] = cKDTree(world[k])


def repair(frags: list[Fragment2D], group: dict[int, np.ndarray], edges: list[PairMatch],
           contact_distance: float = 2.5, max_overlap_ratio: float = 0.015,
           min_gain: float = 1.3) -> int:
    """Lift each piece out and put it back where it fits best. Returns moves made."""
    moves = 0
    for k in sorted(group, key=lambda k: frags[k].area):
        trees = {j: cKDTree(apply(T, frags[j].points)) for j, T in group.items()}
        current = _contact(frags, group, k, group[k], trees, contact_distance)
        others = {j: T for j, T in group.items() if j != k}
        best, best_pose = current, None
        for e in edges:
            if e.b != k or e.a not in others:
                continue
            pose = others[e.a] @ e.transform
            c = _contact(frags, group, k, pose, trees, contact_distance)
            if c <= best * min_gain:
                continue
            limit = max_overlap_ratio * frags[k].area
            if any(overlap_area(frags[j], T, frags[k], pose) > limit for j, T in others.items()):
                continue
            best, best_pose = c, pose
        if best_pose is not None:
            group[k] = best_pose
            moves += 1
    return moves


def doubtful(frags: list[Fragment2D], group: dict[int, np.ndarray], edges: list[PairMatch],
             fixed: int, contact_distance: float = 2.5, max_overlap_ratio: float = 0.015,
             min_contact: float = 60.0, min_lead: float = 1.15) -> list[int]:
    """Pieces whose place is a guess. Returns them so they can be set aside.

    When some pieces of a pot are lost, a piece that bordered a lost one
    may still find *some* spot where it seems to fit. Such a forced fit
    usually touches only a short stretch of edge, or fits just as well in
    another spot. A piece is kept only if it touches enough edge and its
    spot is clearly better than any other spot it could take.
    """
    out = []
    for k in sorted(group, key=lambda k: frags[k].area):
        if k == fixed:
            continue
        trees = {j: cKDTree(apply(T, frags[j].points)) for j, T in group.items() if j not in out}
        here = _contact(frags, group, k, group[k], trees, contact_distance)
        centre = frags[k].points.mean(0)[None]
        others = {j: T for j, T in group.items() if j != k and j not in out}
        # How good the fit is along the touching edge (colours, slant, ...),
        # judged by the best pairwise match that puts the piece in that spot.
        quality_here, elsewhere = 0.0, 0.0
        for e in edges:
            if e.b != k or e.a not in others:
                continue
            pose = others[e.a] @ e.transform
            quality = e.score / max(e.contact, 1.0)
            if np.linalg.norm(apply(pose, centre) - apply(group[k], centre)) < 15:
                quality_here = max(quality_here, quality)  # same spot
                continue
            limit = max_overlap_ratio * frags[k].area
            if any(overlap_area(frags[j], T, frags[k], pose) > limit for j, T in others.items()):
                continue
            elsewhere = max(elsewhere, quality * _contact(frags, group, k, pose, trees, contact_distance))
        if here < min_contact or here * quality_here < min_lead * elsewhere:
            out.append(k)
    return out
