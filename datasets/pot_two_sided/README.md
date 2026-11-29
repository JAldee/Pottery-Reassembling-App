# Plain pot, both faces, 2 pieces lost

A plain (undecorated) pot broken into 21 pieces. The breaks go through the
wall at a slant, as real breaks usually do. Two pieces were lost, so 19
are left. Each piece is photographed on both faces:

* `outside/` – the outer face of each piece, randomly turned.
* `inside/` – the same piece turned over (same file name), randomly turned.
  Where a break is slanted, the grey broken clay shows as a strip along the
  edge, as it does in a real photo taken from above.
* `original.png`, `original_inside.png` – the whole pot from outside and
  from inside.
* `ground_truth.json`, `ground_truth_inside.json` – where each picture
  really belongs (only used to check the result, never to solve it).
* `missing.json` – size and position of the 2 lost pieces.

Made with
`python -m potsherd generate --two-sided --plain --pieces 22 --missing 2 --scale 1.5 --seed 23 --out datasets/pot_two_sided`.

## Try it

In Anaconda Prompt, from the top folder of the repository:

```
python -m potsherd solve datasets/pot_two_sided --out output/two_sided
```

It takes about half a minute. Then open `output/two_sided/comparison.png`:
the outside is on top, the inside below, and the two lost pieces show as
holes. All 19 pieces end up in the right place.

To see why the inside photos matter, run it again with the outside only:

```
python -m potsherd solve datasets/pot_two_sided --one-side --out output/one_side
```

Without the inside photos, only 14 of the 19 pieces end up in the right
place: a plain pot gives no colour clues, and the outlines alone are not
enough.
