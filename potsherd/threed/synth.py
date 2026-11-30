"""Make a synthetic 3D pot with a real wall thickness, break it, and save
each sherd as a ``.pcd`` point cloud, as a 3D scanner would.

The pot is a *surface of revolution*: at height ``h`` (mm) its outside
radius is ``R(h)``. The wall has thickness ``t`` measured along the
profile's normal. A point of the wall is given by (angle ``a``, height
``h``, depth ``d``) with ``0 <= d <= t``:

    X(a, h, d) = (R(h) - d n_r(h)) (cos a, sin a, 0) + (h - d n_h(h)) e_z

where (n_r, n_h) is the unit outward normal of the profile curve.

Breaking: the (angle, height) sheet is split into pieces by a jagged
Voronoi rule. Each piece k has a seed; a point belongs to the piece that
minimises  |p - seed_k| + noise_k(p),  where noise_k is a smooth random
field (wiggly cracks) plus a fine one (rough breaks). The rule is also
shifted with depth, so cracks run through the wall at a slant.

Each sherd gets random scanner-like sampling, a random rotation and shift,
and its own file. ``ground_truth.json`` stores, for every sherd, the 4x4
matrix taking its file coordinates back to the pot.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .pcd import write_pcd

H = 160.0  # pot height, mm


def profile(h: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Outside radius R(h) in mm: a vase with a belly, a neck and a lip."""
    s = h / H
    return (52 + 3 * j[0] + (24 + 3 * j[1]) * np.exp(-((s - 0.42 - 0.03 * j[2]) / 0.30) ** 2)
            - 10 * np.exp(-((s - 0.86) / 0.10) ** 2) + 5 * np.exp(-((s - 1.0) / 0.05) ** 2))


def profile_slope(h: np.ndarray, j: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    return (profile(h + eps, j) - profile(h - eps, j)) / (2 * eps)


def wall_point(a, h, d, j):
    """3D position of the point at angle a, height h, depth d."""
    R = profile(h, j)
    dR = profile_slope(h, j)
    nlen = np.sqrt(1 + dR ** 2)
    n_r, n_h = 1 / nlen, -dR / nlen  # outward normal of (R(h), h)
    rad = R - d * n_r
    return np.stack([rad * np.cos(a), rad * np.sin(a), h - d * n_h], -1)


class _Breaker:
    """Jagged Voronoi labelling of the wall (see module notes)."""

    def __init__(self, rng, n_pieces, R_ref, thickness, slant):
        self.R_ref = R_ref
        self.t = thickness
        circ = 2 * np.pi * R_ref
        # Well spread seeds: best of several random draws (largest gap).
        best, best_gap = None, -1.0
        for _ in range(40):
            s = np.stack([rng.uniform(0, circ, n_pieces), rng.uniform(8, H - 8, n_pieces)], 1)
            d = self._dist(s[:, None, :], s[None, :, :]) + np.eye(n_pieces) * 1e9
            if d.min() > best_gap:
                best, best_gap = s, d.min()
        self.seeds = best
        self.circ = circ
        # Smooth noise: a few random waves per piece. Periodic in angle.
        k = 6
        self.amp = rng.uniform(2.0, 4.5, (n_pieces, k)) * 1.2
        self.ku = rng.integers(1, 9, (n_pieces, k)) * (2 * np.pi / circ) * rng.choice([1, 2, 3], (n_pieces, k))
        self.kh = rng.uniform(-0.25, 0.25, (n_pieces, k))
        self.ph = rng.uniform(0, 2 * np.pi, (n_pieces, k))
        # Rough breaks: waves 4-20 mm long in every direction (rounded so
        # they still wrap around the pot).
        kf = 10
        kappa = 2 * np.pi / rng.uniform(4, 20, (n_pieces, kf))
        theta = rng.uniform(0, 2 * np.pi, (n_pieces, kf))
        self.famp = rng.uniform(0.35, 0.8, (n_pieces, kf))
        self.fku = np.round(kappa * np.cos(theta) * circ / (2 * np.pi)) * (2 * np.pi / circ)
        self.fkh = kappa * np.sin(theta)
        self.fph = rng.uniform(0, 2 * np.pi, (n_pieces, kf))
        ang = rng.uniform(0, 2 * np.pi)
        self.slant = slant * np.array([np.cos(ang), np.sin(ang)])

    def _dist(self, p, q):
        du = np.abs(p[..., 0] - q[..., 0])
        du = np.minimum(du, self.circ - du) if hasattr(self, "circ") else du
        return np.sqrt(du ** 2 + (p[..., 1] - q[..., 1]) ** 2)

    def scores(self, a, h, d):
        u = a * self.R_ref + self.slant[0] * d / self.t
        hh = h + self.slant[1] * d / self.t
        p = np.stack([u, hh], -1)[:, None, :]
        dist = self._dist(p, self.seeds[None])
        uu, hh2 = u[:, None, None], hh[:, None, None]
        noise = (self.amp * np.sin(self.ku * uu + self.kh * hh2 + self.ph)).sum(-1)
        noise += (self.famp * np.sin(self.fku * uu + self.fkh * hh2 + self.fph)).sum(-1)
        return dist + noise

    def label(self, a, h, d):
        out = np.empty(len(a), np.int64)
        gap = np.empty(len(a))
        for s in range(0, len(a), 200_000):
            sc = self.scores(a[s:s + 200_000], h[s:s + 200_000], d[s:s + 200_000])
            part = np.partition(sc, 1, axis=1)
            out[s:s + 200_000] = sc.argmin(1)
            gap[s:s + 200_000] = part[:, 1] - part[:, 0]
        return out, gap


def _colors(a, h, d, face, rng, plain, base):
    """Painted outside, plain clay inside, grey core on the breaks."""
    n = len(a)
    s = h / H
    col = np.tile(base, (n, 1)).astype(float)
    inner = np.array([205, 150, 110], float)
    core = np.array([120, 112, 105], float)
    dark = np.array([45, 28, 22], float)
    cream = np.array([232, 212, 172], float)
    out_face = face == 0
    if not plain:
        def band(lo, hi):
            return out_face & (s >= lo) & (s < hi)
        col[band(0.20, 0.23)] = dark
        col[band(0.30, 0.44)] = cream
        zig = 0.32 + 0.10 * np.abs(((a / (2 * np.pi / 14)) % 1.0) - 0.5) * 2
        col[band(0.30, 0.44) & (np.abs(s - zig) < 0.012)] = dark
        col[band(0.44, 0.46)] = dark
        du = ((a / (2 * np.pi / 20)) % 1.0) - 0.5
        col[out_face & ((du ** 2 * 30 + ((s - 0.58) / 0.03) ** 2) < 1)] = cream
        wave = 0.72 + 0.025 * np.sin(a * 9)
        col[out_face & (np.abs(s - wave) < 0.010)] = dark
        col[band(0.88, 0.90)] = dark
    col[face == 1] = inner
    col[face == 2] = core
    col += rng.normal(0, 5, (n, 3))
    return np.clip(col, 0, 255).astype(np.uint8)


def _random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def make_3d_pot(out_dir: str | Path, n_pieces: int = 10, seed: int = 1, thickness: float = 6.0,
                spacing: float = 0.8, missing: int = 0, plain: bool = False,
                slant: float = 4.0, noise: float = 0.05) -> Path:
    """Break a synthetic pot into ``n_pieces`` scanned sherds (``.pcd``).

    ``spacing`` is the typical distance between scanned points (mm),
    ``noise`` the scanner's random error (mm), ``slant`` how far a crack
    moves (mm) between the outside and inside faces. ``missing`` pieces
    are left out, as on a real dig. Returns the folder holding the files.
    """
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("sherd_*.pcd"):
        old.unlink()
    j = rng.uniform(-1, 1, 4)
    R_ref = float(profile(np.array([H / 2]), j)[0])
    brk = _Breaker(rng, n_pieces, R_ref, thickness, slant)
    base = np.array([190, 100, 60], float) + rng.uniform(-10, 10, 3)

    # Surface area element of a surface of revolution: R(h) sqrt(1+R'^2) da dh.
    hs = np.linspace(0, H, 400)
    area_out = np.trapezoid(profile(hs, j) * np.sqrt(1 + profile_slope(hs, j) ** 2), hs) * 2 * np.pi
    a_list, h_list, d_list, face_list = [], [], [], []

    def sample_face(depth, face_id):
        m = int(area_out / spacing ** 2)
        # Rejection sampling for uniform density on the curved surface.
        a = rng.uniform(0, 2 * np.pi, int(m * 1.6))
        h = rng.uniform(0, H, int(m * 1.6))
        w = profile(h, j) * np.sqrt(1 + profile_slope(h, j) ** 2)
        keep = rng.uniform(0, w.max(), len(w)) < w
        a, h = a[keep], h[keep]
        a_list.append(a), h_list.append(h), d_list.append(np.full(len(a), depth)), face_list.append(np.full(len(a), face_id))

    sample_face(0.0, 0)
    sample_face(thickness, 1)

    # Break faces: measure the total crack length on a fine grid at mid-wall,
    # then sample the wall volume and keep points within a hair of a crack.
    # Each crack has two faces (one on each sherd), each about t mm tall.
    gu = np.arange(0, 2 * np.pi * R_ref, 0.5)
    gh = np.arange(0, H, 0.5)
    GA, GH = np.meshgrid(gu / R_ref, gh)
    glab, _ = brk.label(GA.ravel(), GH.ravel(), np.full(GA.size, thickness / 2))
    glab = glab.reshape(GA.shape)
    changes = (glab[:, 1:] != glab[:, :-1]).sum() + (glab[1:] != glab[:-1]).sum()
    crack_len = changes * 0.5 * np.pi / 4  # grid steps over-count slanted lines by 4/pi on average
    want = int(2 * crack_len * thickness / spacing ** 2)
    # Candidates: random spots within reach of a crack (cracks move by up to
    # ``slant`` through the wall), then pushed onto the crack by Newton steps
    # on g = (second best score) - (best score), which is 0 on a crack.
    from scipy.ndimage import distance_transform_edt
    edge = np.zeros_like(glab, bool)
    edge[:, 1:] |= glab[:, 1:] != glab[:, :-1]
    edge[1:] |= glab[1:] != glab[:-1]
    near = np.argwhere(distance_transform_edt(~edge) * 0.5 < slant + 2.5)
    got_a, got_h, got_d = [], [], []
    kept = 0
    for _ in range(50):
        m = int(want * 1.5) + 1000
        pick = near[rng.integers(0, len(near), m)]
        u = gu[pick[:, 1]] + rng.uniform(0, 0.5, m)
        h = gh[pick[:, 0]] + rng.uniform(0, 0.5, m)
        d = rng.uniform(0, thickness, m)
        sc = brk.scores(u / R_ref, h, d)
        two = np.argsort(sc, 1)[:, :2]
        rows = np.arange(m)

        def g(uu, hh):
            s2 = brk.scores(uu / R_ref, hh, d)
            return s2[rows, two[:, 1]] - s2[rows, two[:, 0]]
        for _ in range(3):
            g0 = g(u, h)
            gu_ = (g(u + 0.05, h) - g0) / 0.05
            gh_ = (g(u, h + 0.05) - g0) / 0.05
            nn = gu_ ** 2 + gh_ ** 2 + 1e-9
            u, h = u - g0 * gu_ / nn, h - g0 * gh_ / nn
        h = np.clip(h, 0, H)
        lab2, gap = brk.label(u / R_ref % (2 * np.pi), h, d)
        sel = (gap < 0.1) & np.isin(lab2, two[:, 0]) & (lab2 == two[:, 0])
        got_a.append((u / R_ref % (2 * np.pi))[sel]), got_h.append(h[sel]), got_d.append(d[sel])
        kept += sel.sum()
        if kept >= want:
            break
    ca, ch, cd = (np.concatenate(v)[:want] for v in (got_a, got_h, got_d))
    a_list.append(ca), h_list.append(ch), d_list.append(cd), face_list.append(np.full(len(ca), 2))
    # Rim (top) and base (bottom) faces: natural, smooth edges.
    for hh in (0.0, H):
        m = int(2 * np.pi * R_ref * thickness / spacing ** 2)
        a = rng.uniform(0, 2 * np.pi, m)
        a_list.append(a), h_list.append(np.full(m, hh)), d_list.append(rng.uniform(0, thickness, m))
        face_list.append(np.full(m, 3))

    a = np.concatenate(a_list)
    h = np.concatenate(h_list)
    d = np.concatenate(d_list)
    face = np.concatenate(face_list)
    lab, _ = brk.label(a, h, d)
    xyz = wall_point(a, h, d, j)
    xyz += rng.normal(0, noise, xyz.shape)
    col = _colors(a, h, d, np.where(face == 3, 2, face), rng, plain, base)

    order = rng.permutation(n_pieces)
    lost = set(order[:missing].tolist())
    truth, missing_names = {}, []
    names = []
    write_pcd(out / "whole_pot.pcd", xyz[::2], col[::2])
    for k in range(n_pieces):
        sel = lab == k
        name = f"sherd_{k + 1:02d}"
        if k in lost:
            missing_names.append(name)
            continue
        P = xyz[sel]
        if len(P) < 200:
            continue
        c = P.mean(0)
        R = _random_rotation(rng)
        t = rng.uniform(-60, 60, 3)
        pose = np.eye(4)  # pot -> file
        pose[:3, :3] = R
        pose[:3, 3] = t - R @ c
        Q = P @ R.T + pose[:3, 3]
        perm = rng.permutation(len(Q))  # scanners give no particular order
        write_pcd(out / f"{name}.pcd", Q[perm], col[sel][perm])
        truth[f"{name}.pcd"] = np.linalg.inv(pose).round(6).tolist()  # file -> pot
        names.append(name)
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=1))
    if missing_names:
        (out / "missing.json").write_text(json.dumps(missing_names))
    (out / "pot_info.json").write_text(json.dumps({
        "pieces": n_pieces, "seed": seed, "thickness_mm": thickness, "height_mm": H,
        "point_spacing_mm": spacing, "scanner_noise_mm": noise, "slant_mm": slant,
        "missing": missing_names, "plain": plain}, indent=1))
    return out
