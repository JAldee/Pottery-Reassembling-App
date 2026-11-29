"""Check a reassembly against the known answer (for generated test pots)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import Assembly, apply
from .fragment import Fragment2D


def load_truth(path: str | Path) -> dict[str, np.ndarray]:
    return {k: np.array(v) for k, v in json.loads(Path(path).read_text()).items()}


def score_assembly(frags: list[Fragment2D], asm: Assembly, truth: dict[str, np.ndarray],
                   tolerance: float = 5.0) -> dict:
    """How many fragments ended up in the right place (within ``tolerance`` px).

    The whole result may be rotated or shifted compared with the original,
    so for each group we try lining it up using each of its fragments and
    keep the best.
    """
    correct: set[int] = set()
    errors: dict[str, float] = {}
    for group in asm.groups:
        best_ok, best_err = set(), {}
        for ref in group:
            name = frags[ref].name
            if name not in truth:
                continue
            S = group[ref] @ np.linalg.inv(truth[name])  # original -> assembly frame
            ok, err = set(), {}
            for k, P in group.items():
                f = frags[k]
                if f.name not in truth:
                    continue
                e = np.linalg.norm(apply(P, f.points) - apply(S @ truth[f.name], f.points), axis=1).mean()
                err[f.name] = float(e)
                if e < tolerance:
                    ok.add(k)
            if len(ok) > len(best_ok):
                best_ok, best_err = ok, err
        if len(best_ok) > 1:  # a lone piece is not "reassembled"
            correct |= best_ok
        errors.update(best_err)
    biggest = asm.groups[0] if asm.groups else {}
    return {
        "fragments": len(frags),
        "correctly_joined": len(correct),
        # Joined to something, but in the wrong spot.
        "misplaced": sum(len(g) for g in asm.groups if len(g) > 1) - len(correct),
        "groups": len(asm.groups),
        "largest_group": len(biggest),
        "mean_error_px": float(np.mean([errors[frags[k].name] for k in correct])) if correct else None,
        # Pieces in the right neighbourhood but shifted a few pixels (small drift).
        "within_10px": sum(1 for v in errors.values() if v < 10),
    }
