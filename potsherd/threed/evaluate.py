"""Check a 3D reassembly against the known answer (for generated pots)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import Assembly, apply
from .sherd import Sherd3D


def load_truth(path: str | Path) -> dict[str, np.ndarray]:
    return {k: np.array(v) for k, v in json.loads(Path(path).read_text()).items()}


def scan_pose(s: Sherd3D, G: np.ndarray) -> np.ndarray:
    """4x4 from the sherd's scan coordinates to the group's (pot) frame."""
    return G @ s.frame


def score_assembly(sherds: list[Sherd3D], asm: Assembly, truth: dict[str, np.ndarray],
                   tolerance: float = 3.0, world: dict[int, np.ndarray] | None = None) -> dict:
    """How many sherds ended up in the right place (mean error under
    ``tolerance`` mm). Each group may be turned, slid or upside down
    compared with the original, so it is lined up on each of its sherds
    in turn and the best is kept."""
    correct: set[int] = set()
    errors: dict[str, float] = {}
    pose = (lambda k, G: world[k]) if world is not None else (lambda k, G: scan_pose(sherds[k], G))
    pts = {k: s.points[:: max(1, len(s.points) // 300)] for k, s in enumerate(sherds)}
    for group in asm.groups:
        best_ok, best_err = set(), {}
        for ref in group:
            if sherds[ref].name not in truth:
                continue
            S = pose(ref, group[ref]) @ np.linalg.inv(truth[sherds[ref].name])
            ok, err = set(), {}
            for k, G in group.items():
                name = sherds[k].name
                if name not in truth:
                    continue
                e = np.linalg.norm(apply(pose(k, G), pts[k])
                                   - apply(S @ truth[name], pts[k]), axis=1).mean()
                err[name] = float(e)
                if e < tolerance:
                    ok.add(k)
            if len(ok) > len(best_ok):
                best_ok, best_err = ok, err
        if len(best_ok) > 1:
            correct |= best_ok
        errors.update(best_err)
    return {
        "fragments": len(sherds),
        "correctly_joined": len(correct),
        "misplaced": sum(len(g) for g in asm.groups if len(g) > 1) - len(correct),
        "groups": len(asm.groups),
        "largest_group": len(asm.groups[0]) if asm.groups else 0,
        "mean_error_mm": round(float(np.mean([errors[sherds[k].name] for k in correct])), 2) if correct else None,
    }
