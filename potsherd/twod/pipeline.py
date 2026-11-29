"""One call that runs the whole 2D process and writes the result pictures."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2

from .assembly import assemble, stand_upright
from .evaluate import load_truth, score_assembly
from .fragment import load_fragments
from .matching import MatchSettings, match_all
from .render import comparison, flatten_rgba, render_assembly, render_scattered, save_rgb


def reassemble(fragments_path: str | Path, out_dir: str | Path, original: str | Path | None = None,
               truth: str | Path | None = None, settings: MatchSettings | None = None,
               verbose: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)
    t0 = time.time()

    frags = load_fragments(fragments_path)
    say(f"Loaded {len(frags)} fragments from {fragments_path}")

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
        orig = cv2.cvtColor(cv2.imread(str(original), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        panels.append(("Original pot", flatten_rgba(orig)))
    panels += [("Broken fragments (input)", scattered), ("Reassembled", result)]
    save_rgb(out_dir / "comparison.png", comparison(panels))

    report = {
        "fragments": [f.name for f in frags],
        "groups": [[frags[k].name for k in g] for g in asm.groups],
        "joins": [{**m.to_dict(), "a": frags[m.a].name, "b": frags[m.b].name} for m in asm.joins],
        "seconds": round(time.time() - t0, 1),
    }
    if known:
        report["accuracy"] = score_assembly(frags, asm, known)
        acc = report["accuracy"]
        say(f"Check against the known answer: {acc['correctly_joined']} of {acc['fragments']} "
            f"fragments in the right place")
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    say(f"Done in {report['seconds']}s. Pictures saved in {out_dir}/")
    return report
