"""One call that runs the whole 2D process and writes the result pictures."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .assembly import assemble, stand_upright
from .evaluate import load_truth, score_assembly
from .fragment import is_two_sided, load_fragments
from .matching import MatchSettings, match_all
from .render import (comparison, flatten_rgba, render_assembly, render_scattered, save_rgb,
                     vstack)
from ..core import apply


def _read_rgb(path) -> "np.ndarray":
    return flatten_rgba(cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA))


def _inside_alignment(frags, truth_out, truth_in) -> float | None:
    """Average error (pixels) in laying each inside photo onto its outside photo."""
    errs = []
    for f in frags:
        if f.has_inside and f.name in truth_out and f.name in truth_in:
            true_T = np.linalg.inv(truth_out[f.name]) @ truth_in[f.name]
            ys, xs = np.nonzero(f.inside_rgba[..., 3] >= 128)
            P = np.stack([xs, ys], 1)[::25].astype(float)
            errs.append(np.linalg.norm(apply(true_T, P) - apply(f.inside_to_outside, P), axis=1).mean())
    return round(float(np.mean(errs)), 2) if errs else None


def reassemble(fragments_path: str | Path, out_dir: str | Path, original: str | Path | None = None,
               truth: str | Path | None = None, settings: MatchSettings | None = None,
               verbose: bool = True, one_side: bool = False,
               original_inside: str | Path | None = None) -> dict:
    """Load the pieces, fit them together, save pictures and ``report.json``.

    If ``fragments_path`` has ``outside`` and ``inside`` sub-folders, both
    faces of every piece are used (unless ``one_side``). Files named
    ``original.png``, ``original_inside.png``, ``ground_truth.json`` and
    ``ground_truth_inside.json`` in that folder are picked up automatically.
    """
    two = is_two_sided(fragments_path) and not one_side
    if is_two_sided(fragments_path):
        base = Path(fragments_path)
        original = original or (base / "original.png" if (base / "original.png").exists() else None)
        truth = truth or (base / "ground_truth.json" if (base / "ground_truth.json").exists() else None)
        if two:
            p = base / "original_inside.png"
            original_inside = original_inside or (p if p.exists() else None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)
    t0 = time.time()

    frags = load_fragments(fragments_path, one_side=one_side)
    n_in = sum(f.has_inside for f in frags)
    say(f"Loaded {len(frags)} fragments from {fragments_path}"
        + (f" ({n_in} with an inside photo too)" if n_in else ""))

    def progress(i, n):
        if verbose and (i == n or i % max(1, n // 10) == 0):
            print(f"  comparing edges: {i}/{n} pairs", end="\r" if i < n else "\n")

    matches = match_all(frags, settings, progress)
    say(f"Found {len(matches)} possible edge fits")
    asm = assemble(frags, matches)
    known = load_truth(truth) if truth and Path(truth).exists() else None
    asm = stand_upright(frags, asm, known)
    say(f"Joined fragments into {len(asm.groups)} group(s); biggest has {len(asm.groups[0])} pieces")

    scattered = render_scattered(frags)
    result = render_assembly(frags, asm)
    save_rgb(out_dir / "fragments.png", scattered)
    save_rgb(out_dir / "reassembled.png", result)
    panels = []
    if original and Path(original).exists():
        panels.append(("Original pot", _read_rgb(original)))
    panels += [("Broken fragments (input)", scattered), ("Reassembled", result)]
    rows = [comparison(panels)]
    if n_in:
        scattered_in = render_scattered(frags, side="inside")
        result_in = render_assembly(frags, asm, side="inside")
        save_rgb(out_dir / "fragments_inside.png", scattered_in)
        save_rgb(out_dir / "reassembled_inside.png", result_in)
        panels = []
        if original_inside and Path(original_inside).exists():
            panels.append(("Inside of the pot", _read_rgb(original_inside)))
        panels += [("Inside faces (input)", scattered_in), ("Reassembled, seen from inside", result_in)]
        rows.append(comparison(panels))
    save_rgb(out_dir / "comparison.png", vstack(rows))

    lone = [frags[g_[0]].name for g_ in (list(g) for g in asm.groups) if len(g_) == 1]
    if lone:
        say(f"{len(lone)} piece(s) could not be placed with confidence (their neighbours may be missing): {', '.join(lone)}")
    report = {
        "fragments": [f.name for f in frags],
        "both_sides_used": two and n_in > 0,
        "groups": [[frags[k].name for k in g] for g in asm.groups],
        "fits_nowhere": lone,
        "joins": [{**m.to_dict(), "a": frags[m.a].name, "b": frags[m.b].name} for m in asm.joins],
        "seconds": round(time.time() - t0, 1),
    }
    if known:
        report["accuracy"] = score_assembly(frags, asm, known)
        acc = report["accuracy"]
        say(f"Check against the known answer: {acc['correctly_joined']} of {acc['fragments']} "
            f"fragments in the right place, {acc['misplaced']} in a wrong place")
        truth_in = Path(truth).with_name("ground_truth_inside.json")
        if n_in and truth_in.exists():
            acc["inside_photo_alignment_px"] = _inside_alignment(frags, known, load_truth(truth_in))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    say(f"Done in {report['seconds']}s. Pictures saved in {out_dir}/")
    return report
