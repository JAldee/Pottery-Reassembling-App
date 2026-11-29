"""Command line: ``python -m potsherd <command>``.

  demo      make a broken pot, put it back together, save pictures
  generate  only make a broken pot (fragment images + the right answer)
  solve     put together fragments from your own folder of images

Add ``--two-sided`` to ``demo`` or ``generate`` to photograph each piece on
both faces, and ``--missing N`` to lose N pieces, like on a real dig.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .twod.pipeline import reassemble
from .twod.synth import make_broken_pot, make_two_sided_pot


def _pot_options(sp) -> None:
    sp.add_argument("--pieces", type=int, default=8)
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--scale", type=float, default=1.0, help="pot size (1.0 = 520x640 px)")
    sp.add_argument("--two-sided", action="store_true",
                    help="photograph each piece on both faces; breaks go through the wall at a slant")
    sp.add_argument("--missing", type=int, default=0, help="lose this many pieces (needs --two-sided)")
    sp.add_argument("--plain", action="store_true", help="undecorated pot (needs --two-sided)")
    sp.add_argument("--slant", type=float, default=10.0,
                    help="how far a crack moves between outside and inside face, in pixels")


def _make(a, out) -> Path:
    if a.two_sided or a.missing or a.plain:
        return make_two_sided_pot(out, a.pieces, a.seed, a.scale, a.missing, a.plain, a.slant)
    return make_broken_pot(out, a.pieces, a.seed, a.scale)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="potsherd", description="Reassemble broken pottery (2D).")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="break a synthetic pot and reassemble it")
    _pot_options(d)
    d.add_argument("--out", default="output/demo")

    g = sub.add_parser("generate", help="make a synthetic broken pot")
    _pot_options(g)
    g.add_argument("--out", default="data/broken_pot")

    s = sub.add_parser("solve", help="reassemble fragments from a folder or image")
    s.add_argument("fragments", help="folder of fragment images, or one photo with several sherds")
    s.add_argument("--out", default="output/result")
    s.add_argument("--original", help="optional picture of the whole pot, for the comparison image")
    s.add_argument("--truth", help="optional ground_truth.json, to measure accuracy")
    s.add_argument("--one-side", action="store_true",
                   help="ignore the inside photos and use the outside only")

    a = p.parse_args(argv)
    if a.cmd == "generate":
        frag_dir = _make(a, a.out)
        print(f"Saved fragments to {frag_dir}/")
    elif a.cmd == "demo":
        data = Path(a.out) / "input"
        frag_dir = _make(a, data)
        reassemble(frag_dir, a.out, data / "original.png", data / "ground_truth.json")
    else:
        reassemble(a.fragments, a.out, a.original, a.truth, one_side=a.one_side)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
