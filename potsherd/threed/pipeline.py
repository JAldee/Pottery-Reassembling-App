"""One call that runs the whole 3D process and writes the results."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..core import apply
from .assembly import assemble, refine_3d
from .evaluate import load_truth, score_assembly
from .matching import MatchSettings3D, match_all
from .pcd import read_pcd, write_pcd
from .render import hstack, label, render_points, save_rgb, view_matrix, vstack
from .sherd import load_sherds


def _grid(sherds, size=200, cols=6) -> np.ndarray:
    """Each sherd as scanned (its own position and turn), in a grid."""
    tiles = []
    for s in sherds:
        P = s.points - s.points.mean(0)
        tiles.append(label(render_points(P, s.colors, np.eye(3), size=size), s.name.replace(".pcd", "")))
    rows = [hstack(tiles[i:i + cols], 4) for i in range(0, len(tiles), cols)]
    return vstack(rows, 4) if rows else np.full((size, size, 3), 255, np.uint8)


def _group_cloud(sherds, group, world):
    pts, cols = [], []
    for k in group:
        pts.append(apply(world[k], sherds[k].points))
        cols.append(sherds[k].colors)
    return np.vstack(pts), np.vstack(cols)


def reassemble_3d(fragments_path: str | Path, out_dir: str | Path, truth: str | Path | None = None,
                  settings: MatchSettings3D | None = None, verbose: bool = True) -> dict:
    """Load the ``.pcd`` sherds in a folder, fit them together, and save
    ``comparison.png``, ``fragments.png``, ``reassembled.png``,
    ``reassembled.pcd`` (open it in CloudCompare or MeshLab) and
    ``report.json``. A ``ground_truth.json`` or ``whole_pot.pcd`` next to
    the sherds is picked up automatically (generated test pots have them).
    """
    base = Path(fragments_path)
    truth = truth or (base / "ground_truth.json" if (base / "ground_truth.json").exists() else None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)
    t0 = time.time()

    sherds = load_sherds(base)
    say(f"Loaded {len(sherds)} sherds from {base}")
    for s in sherds:
        if (s.face == 1).sum() == 0:
            say(f"  warning: {s.name}: could not find an inside face (is it a single surface?)")

    def progress(i, n):
        if verbose and (i == n or i % max(1, n // 10) == 0):
            print(f"  comparing breaks: {i}/{n} pairs", end="\r" if i < n else "\n")

    st = settings or MatchSettings3D()
    matches = match_all(sherds, st, progress)
    say(f"Found {len(matches)} possible break fits")
    asm = assemble(sherds, matches, st)
    world = refine_3d(sherds, asm)
    say(f"Joined sherds into {len(asm.groups)} group(s); biggest has {len(asm.groups[0])} pieces")

    known = load_truth(truth) if truth and Path(truth).exists() else None

    # Pictures.
    big = asm.groups[0]
    P, C = _group_cloud(sherds, big, world)
    if known:  # the result can come out upside down; for the picture, match the original
        ref = next(iter(big))
        S = world[ref] @ np.linalg.inv(known[sherds[ref].name])  # original -> result
        if S[2, 2] < 0:
            P = P * np.array([1.0, -1.0, -1.0])
    # The group's z axis is the pot's axis (it may come out upside down).
    centre = P.mean(0)
    views = [label(render_points(P, C, view_matrix(az), center=centre), f"Reassembled, turned {az} deg")
             for az in (0, 120, 240)]
    save_rgb(out_dir / "reassembled.png", hstack(views))
    frag_img = _grid(sherds)
    save_rgb(out_dir / "fragments.png", frag_img)
    rows = []
    whole = base / "whole_pot.pcd"
    if whole.exists():
        wp = read_pcd(whole)
        ov = [label(render_points(wp.points, wp.colors, view_matrix(az), center=wp.points.mean(0)),
                    f"Original pot, turned {az} deg") for az in (0, 120, 240)]
        rows.append(hstack(ov))
    rows.append(hstack(views))
    rows.append(label(frag_img, "Sherds as scanned (input)"))
    save_rgb(out_dir / "comparison.png", vstack(rows, 10))
    write_pcd(out_dir / "reassembled.pcd", P, C)

    lone = [sherds[next(iter(g))].name for g in asm.groups if len(g) == 1]
    if lone:
        say(f"{len(lone)} sherd(s) could not be placed with confidence (their neighbours may be missing): "
            f"{', '.join(lone)}")
    report = {
        "fragments": [s.name for s in sherds],
        "groups": [[sherds[k].name for k in g] for g in asm.groups],
        "fits_nowhere": lone,
        "joins": [{**m.to_dict(), "a": sherds[m.a].name, "b": sherds[m.b].name} for m in asm.joins],
        "poses": {sherds[k].name: np.round(world[k], 5).tolist() for g in asm.groups for k in g},
        "sherd_checks": {s.name: {"points": s.n_points, "point_spacing_mm": round(s.spacing, 3),
                                  "radius_mm": round(s.R, 1),
                                  "wall_thickness_mm": round(float(np.median(s.edge[:, 3])), 2),
                                  "axis_fit_deg": round(float(np.degrees(s.axis_error)), 2)}
                         for s in sherds},
        "seconds": round(time.time() - t0, 1),
    }
    if known:
        acc = score_assembly(sherds, asm, known, world=world)
        report["accuracy"] = acc
        say(f"Check against the known answer: {acc['correctly_joined']} of {acc['fragments']} "
            f"sherds in the right place (within 3 mm), {acc['misplaced']} in a wrong place")
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    say(f"Done in {report['seconds']}s. Results saved in {out_dir}/")
    return report
