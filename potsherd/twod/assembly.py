"""Put the whole pot together from the pairwise matches.

Start from the biggest fragment. Then, again and again, add the fragment
whose best match fits most firmly against everything already placed,
as long as it does not overlap any placed piece. Fragments that cannot
be joined start a new group (for example when pieces are missing).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..core import Assembly, PairMatch, apply
from .fragment import Fragment2D
from .matching import overlap_area


def assemble(frags: list[Fragment2D], matches: list[PairMatch], contact_distance: float = 2.5,
             max_overlap_ratio: float = 0.015, candidates_per_step: int = 15) -> Assembly:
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
