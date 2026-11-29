"""Dimension-independent building blocks.

A *pose* is a rigid transform stored as a homogeneous (d+1)x(d+1) matrix:
3x3 in 2D, 4x4 in 3D. Everything here works for either size, so the 3D
version can reuse the same assembly bookkeeping.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def rigid_2d(theta: float, tx: float, ty: float) -> np.ndarray:
    """Homogeneous 2D rotation (radians) followed by translation."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, tx], [s, c, ty], [0.0, 0.0, 1.0]])


def apply(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply homogeneous transform ``T`` to an (N, d) array of points."""
    d = T.shape[0] - 1
    return pts @ T[:d, :d].T + T[:d, d]


def invert(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid homogeneous transform."""
    d = T.shape[0] - 1
    R, t = T[:d, :d], T[:d, d]
    out = np.eye(d + 1)
    out[:d, :d] = R.T
    out[:d, d] = -R.T @ t
    return out


def kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Best rigid transform (no mirroring) taking points ``P`` onto ``Q``.

    Works for any dimension d; returns a (d+1)x(d+1) homogeneous matrix.
    """
    d = P.shape[1]
    mp, mq = P.mean(0), Q.mean(0)
    H = (P - mp).T @ (Q - mq)
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(d)
    D[-1, -1] = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ D @ U.T
    T = np.eye(d + 1)
    T[:d, :d] = R
    T[:d, d] = mq - R @ mp
    return T


def rotation_angle_2d(T: np.ndarray) -> float:
    return float(np.arctan2(T[1, 0], T[0, 0]))


@dataclass
class PairMatch:
    """A proposed way of fitting fragment ``b`` against fragment ``a``.

    ``transform`` maps coordinates of ``b`` into the frame of ``a``.
    """

    a: int
    b: int
    transform: np.ndarray
    score: float
    contact: float  # length (pixels in 2D) of edge that touches
    color_diff: float  # average colour difference along the touching edge
    overlap: float  # area where the two pieces would overlap (should be ~0)

    def reversed(self) -> "PairMatch":
        return PairMatch(self.b, self.a, invert(self.transform), self.score,
                         self.contact, self.color_diff, self.overlap)

    def to_dict(self) -> dict:
        return {
            "a": self.a, "b": self.b, "score": round(self.score, 2),
            "contact": round(self.contact, 1),
            "color_diff": round(self.color_diff, 2),
            "overlap": round(self.overlap, 1),
            "transform": np.round(self.transform, 4).tolist(),
        }


@dataclass
class Assembly:
    """Result of reassembly: one or more groups of joined fragments.

    ``poses[k]`` places fragment ``k`` in its group's frame. Fragments that
    could not be joined to anything form groups of one.
    """

    groups: list[dict[int, np.ndarray]] = field(default_factory=list)
    joins: list[PairMatch] = field(default_factory=list)

    @property
    def poses(self) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for g in self.groups:
            out.update(g)
        return out
