"""Command line: ``python -m potsherd <command>``.

  demo      make a broken pot, put it back together, save pictures
  generate  only make a broken pot (fragment images + the right answer)
  solve     put together fragments from your own folder of images
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .twod.pipeline import reassemble
from .twod.synth import make_broken_pot


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="potsherd", description="Reassemble broken pottery (2D).")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="break a synthetic pot and reassemble it")
    d.add_argument("--pieces", type=int, default=8)
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--out", default="output/demo")
    d.add_argument("--scale", type=float, default=1.0, help="pot size (1.0 = 520x640 px)")

    g = sub.add_parser("generate", help="make a synthetic broken pot")
    g.add_argument("--pieces", type=int, default=8)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--out", default="data/broken_pot")
    g.add_argument("--scale", type=float, default=1.0, help="pot size (1.0 = 520x640 px)")

    s = sub.add_parser("solve", help="reassemble fragments from a folder or image")
    s.add_argument("fragments", help="folder of fragment images, or one photo with several sherds")
    s.add_argument("--out", default="output/result")
    s.add_argument("--original", help="optional picture of the whole pot, for the comparison image")
    s.add_argument("--truth", help="optional ground_truth.json, to measure accuracy")

    a = p.parse_args(argv)
    if a.cmd == "generate":
        frag_dir = make_broken_pot(a.out, a.pieces, a.seed, a.scale)
        print(f"Saved fragments to {frag_dir}/")
    elif a.cmd == "demo":
        data = Path(a.out) / "input"
        frag_dir = make_broken_pot(data, a.pieces, a.seed, a.scale)
        reassemble(frag_dir, a.out, data / "original.png", data / "ground_truth.json")
    else:
        reassemble(a.fragments, a.out, a.original, a.truth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
