"""Put the pot together from the pairwise fits, with a small beam search.

Each sherd's place in a group is an axis-preserving move G (4x4) from its
own frame to the group's frame. Joining B to an already placed A through a
fit T (B frame -> A frame) gives  G_B = G_A T.

**Beam search.** Instead of always taking the single best next join
(greedy, as in 2D), keep the ``beam`` best partial assemblies. Each step,
every kept assembly is extended by its ``branch`` best next joins:
a sherd not yet placed, put where a fit says, as long as it does not
overlap any placed sherd. A join is worth its *support*: the length of
break it touches on **all** placed sherds (with colour and radius checks),
not only on the sherd the fit came from. A wrong early join therefore
loses out later, when its group stops fitting the rest.

**Missing pieces.** A sherd whose support is short, or for which another
spot is almost as good, is set aside (``fits_nowhere``) instead of being
forced in: its true neighbours may be lost.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import Assembly, PairMatch
from .matching import EdgeIndex, MatchSettings3D, _pose_gap, move, overlap_both, wrap
from .sherd import Sherd3D


@dataclass
class _State:
    poses: dict[int, np.ndarray]
    joins: list[PairMatch] = field(default_factory=list)
    support: dict[int, float] = field(default_factory=dict)
    score: float = 0.0


def support(sherds, idx: list[EdgeIndex], poses: dict[int, np.ndarray], b: int, Gb: np.ndarray,
            st: MatchSettings3D, max_overlap: float) -> float | None:
    """Total length of b's break touching any placed sherd (None if b overlaps one)."""
    B = sherds[b]
    total = 0.0
    okb = ~B.natural
    hit_any = np.zeros(okb.sum(), bool)
    w_sum, w_n = 0.0, 0
    for k, Gk in poses.items():
        T = np.linalg.inv(Gk) @ Gb  # b frame -> k frame
        # Cheap reject: far apart around the pot or in height.
        a_c, h_c = move(T, np.array([0.0]), np.array([0.0]))
        if abs(a_c[0]) * sherds[k].R > 250 or abs(h_c[0]) > 250:
            continue
        if overlap_both(sherds[k], B, T) > max_overlap:
            return None
        a, h, jj, d, good, _ = idx[k].touch(B, T, st, st.touch)
        if good.any():
            hit_any |= good
            cd = np.median(np.linalg.norm(idx[k].col[jj[good]] - B.edge_color[okb][good], axis=1))
            w_sum += float(np.exp(-cd / st.color_scale)) * good.sum()
            w_n += good.sum()
    total = float(hit_any.sum()) * B.step
    if w_n:
        total *= w_sum / w_n
    return total


def assemble(sherds: list[Sherd3D], matches: list[PairMatch], st: MatchSettings3D | None = None,
             beam: int = 3, branch: int = 5, candidates: int = 12, max_overlap: float = 0.05,
             min_support: float = 15.0, doubt_ratio: float = 0.8,
             set_aside_doubtful: bool = True) -> Assembly:
    st = st or MatchSettings3D()
    idx = [EdgeIndex(s) for s in sherds]
    edges = matches + [m.reversed() for m in matches]
    unplaced = set(range(len(sherds)))
    result = Assembly()
    while unplaced:
        start = max(unplaced, key=lambda k: sherds[k].area)
        states = [_State({start: np.eye(4)})]
        while True:
            grown = []
            for S in states:
                opts = sorted((e for e in edges if e.a in S.poses and e.b not in S.poses and e.b in unplaced),
                              key=lambda e: -e.score)[:candidates]
                scored = []
                for e in opts:
                    Gb = S.poses[e.a] @ e.transform
                    sup = support(sherds, idx, S.poses, e.b, Gb, st, max_overlap)
                    if sup is None or sup < min_support:
                        continue
                    if any(o[1] == e.b and _pose_gap(o[2], Gb, sherds[e.b].R) < 3 for o in scored):
                        continue
                    scored.append((sup, e.b, Gb, e))
                scored.sort(key=lambda o: -o[0])
                for sup, b, Gb, e in scored[:branch]:
                    poses = dict(S.poses)
                    poses[b] = Gb
                    grown.append(_State(poses, S.joins + [e], {**S.support, b: sup}, S.score + sup))
            if not grown:
                break
            # Keep the best distinct assemblies.
            grown.sort(key=lambda s: -s.score)
            kept: list[_State] = []
            for g in grown:
                if not any(_same(g, k, sherds) for k in kept):
                    kept.append(g)
                if len(kept) >= beam:
                    break
            states = kept
        best = max(states, key=lambda s: s.score)
        poses = best.poses
        if set_aside_doubtful and len(poses) > 1:
            poses = _set_aside_doubtful(sherds, idx, poses, edges, st, max_overlap, min_support, doubt_ratio)
        joins = [j for j in best.joins if j.a in poses and j.b in poses]
        result.groups.append(poses)
        result.joins += joins
        unplaced -= set(poses)
    # Single sherds last, biggest groups first.
    result.groups.sort(key=lambda g: -len(g))
    return result


def _same(s1: _State, s2: _State, sherds) -> bool:
    if set(s1.poses) != set(s2.poses):
        return False
    return all(_pose_gap(s1.poses[k], s2.poses[k], sherds[k].R) < 3 for k in s1.poses)


def _set_aside_doubtful(sherds, idx, poses, edges, st, max_overlap, min_support, ratio):
    """Lift each sherd out and look for every other spot it could go.
    If its support is short, or another spot is nearly as good, set it aside.
    Repeat until nothing changes (removing one can weaken another)."""
    poses = dict(poses)
    root = next(iter(poses))
    changed = True
    while changed and len(poses) > 1:
        changed = False
        for b in list(poses):
            if b == root or b not in poses:
                continue
            rest = {k: v for k, v in poses.items() if k != b}
            here = support(sherds, idx, rest, b, poses[b], st, max_overlap) or 0.0
            alt = 0.0
            for e in edges:
                if e.b != b or e.a not in rest:
                    continue
                Gb = rest[e.a] @ e.transform
                # Small drift makes fits from different neighbours disagree by a
                # few mm; only a clearly different spot counts as an alternative.
                if _pose_gap(Gb, poses[b], sherds[b].R) < 12:
                    continue
                s = support(sherds, idx, rest, b, Gb, st, max_overlap)
                if s is not None:
                    alt = max(alt, s)
            if here < min_support or alt >= ratio * here:
                del poses[b]
                changed = True
        # A sherd may now hang on nothing: keep only what connects to the root.
        poses = _connected(sherds, idx, poses, root, st)
    return poses


def _connected(sherds, idx, poses, root, st) -> dict:
    keep = {root}
    frontier = [root]
    while frontier:
        k = frontier.pop()
        for b in poses:
            if b in keep:
                continue
            T = np.linalg.inv(poses[k]) @ poses[b]
            *_, good, _ = idx[k].touch(sherds[b], T, st, st.touch)
            if good.sum() * sherds[b].step >= 8:
                keep.add(b)
                frontier.append(b)
    return {k: poses[k] for k in poses if k in keep}


def settle(sherds, asm: Assembly, st: MatchSettings3D | None = None, rounds: int = 3) -> Assembly:
    """Nudge every placed sherd (turn and slide along the axis) so it fits
    all its neighbours at once; spreads small errors instead of piling them up."""
    st = st or MatchSettings3D()
    idx = [EdgeIndex(s) for s in sherds]
    for g in asm.groups:
        if len(g) < 3:
            continue
        root = next(iter(g))
        for _ in range(rounds):
            for b in g:
                if b == root:
                    continue
                da_l, dh_l, w = [], [], []
                for k in g:
                    if k == b:
                        continue
                    T = np.linalg.inv(g[k]) @ g[b]
                    a, h, jj, d, good, _ = idx[k].touch(sherds[b], T, st, 2.0)
                    if good.sum() < 5:
                        continue
                    # Residual moves in k's frame, mapped back to the group frame.
                    da = float(np.median(wrap(idx[k].e[jj[good], 0] - a[good])))
                    dh = float(np.median(idx[k].e[jj[good], 1] - h[good]))
                    sk = 1.0 if g[k][2, 2] > 0 else -1.0
                    da_l.append(sk * da), dh_l.append(sk * dh), w.append(good.sum())
                if not w:
                    continue
                w = np.array(w, float)
                da = float(np.dot(da_l, w) / w.sum())
                dh = float(np.dot(dh_l, w) / w.sum())
                c, s = np.cos(da), np.sin(da)
                M = np.eye(4)
                M[:2, :2] = [[c, -s], [s, c]]
                M[2, 3] = dh
                g[b] = M @ g[b]
    return asm


def _small_rigid(src: np.ndarray, dst: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    """One point-to-plane step: the small rotation w and shift t minimising
    sum ((R src + t - dst) . n)^2 with R ~ I + [w]x. Returns a 4x4."""
    A = np.hstack([np.cross(src, nrm), nrm])
    b = np.einsum("ij,ij->i", dst - src, nrm)
    x, *_ = np.linalg.lstsq(A.T @ A + 1e-6 * np.eye(6), A.T @ b, rcond=None)
    w, t = x[:3], x[3:]
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    R = np.eye(3) if th < 1e-12 else np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def refine_3d(sherds: list[Sherd3D], asm: Assembly,
              reaches: tuple = (4.0, 3.0, 2.5, 2.0, 2.0, 1.5, 1.5, 1.5, 1.2, 1.2, 1.0, 1.0)) -> dict[int, np.ndarray]:
    """Final fit in full 3D (all six degrees of freedom).

    The axis estimate of a sherd is slightly off, so lining sherds up only by
    turning and sliding along their axes leaves small errors. Here every
    sherd is moved, a little at a time, so that its break surface lies on
    the break surfaces of all its neighbours (iterative closest point,
    point-to-plane, as in the "settle" step of 2D). Returns, for every
    sherd, the 4x4 from its scan coordinates to its group's frame.
    """
    from scipy.spatial import cKDTree

    world = {}
    for g in asm.groups:
        for k, G in g.items():
            world[k] = G @ sherds[k].frame
    brk = {k: np.nonzero(s.face == 2)[0][:: max(1, int((s.face == 2).sum() // 4000))]
           for k, s in enumerate(sherds)}
    for g in asm.groups:
        if len(g) < 2:
            continue
        keys = list(g)
        root = keys[0]
        for reach in reaches:
            P = {k: sherds[k].points[brk[k]] @ world[k][:3, :3].T + world[k][:3, 3] for k in keys}
            Nn = {k: sherds[k].normals[brk[k]] @ world[k][:3, :3].T for k in keys}
            trees = {k: cKDTree(P[k]) for k in keys}
            for b in keys:
                if b == root:
                    continue
                src, dst, nrm = [], [], []
                for k in keys:
                    if k == b:
                        continue
                    d, j = trees[k].query(P[b], distance_upper_bound=reach)
                    ok = np.isfinite(d)
                    # Facing break surfaces: normals roughly (anti)parallel.
                    ok[ok] &= np.abs(np.einsum("ij,ij->i", Nn[b][ok], Nn[k][j[ok]])) > 0.7
                    if ok.sum() < 20:
                        continue
                    src.append(P[b][ok]), dst.append(P[k][j[ok]]), nrm.append(Nn[k][j[ok]])
                if not src:
                    continue
                step = _small_rigid(np.vstack(src), np.vstack(dst), np.vstack(nrm))
                world[b] = step @ world[b]
                P[b] = sherds[b].points[brk[b]] @ world[b][:3, :3].T + world[b][:3, 3]
                Nn[b] = sherds[b].normals[brk[b]] @ world[b][:3, :3].T
                trees[b] = cKDTree(P[b])
    return world
