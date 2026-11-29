# Pottery Reassembling App

Put broken pottery back together from pictures of its pieces.

This first version works in **2D**: each fragment is a flat picture of its
painted face. A **3D** version (fragments as scanned 3D shapes) comes next
and will reuse the same core code.

![Original pot, its scattered fragments, and the automatic reassembly](docs/demo.png)

## Try it

You need Python 3.10 or newer.

```bash
pip install -r requirements.txt
python -m potsherd demo
```

This makes a decorated pot, breaks it into 8 randomly turned pieces, puts it
back together, and saves pictures in `output/demo/`:

| File | What it shows |
| --- | --- |
| `comparison.png` | original pot, the broken pieces, and the result side by side |
| `fragments.png` | the pieces as the program received them |
| `reassembled.png` | the pieces put back together |
| `report.json` | which pieces were joined, and how well they fit |

Options: `--pieces 12` for more pieces, `--seed 5` for a different pot,
`--scale 1.5` for a bigger, more detailed pot.

### Ready-made 30-piece test set

`datasets/pot_30_pieces/` holds a pot broken into 30 pieces. See
[its README](datasets/pot_30_pieces/README.md) for the one command to run.

### Your own fragments

```bash
python -m potsherd solve path/to/fragments --out output/mine
```

`path/to/fragments` can be:

* a **folder of images**, one fragment per image. PNG files with a
  transparent background work best;
* **one photo with several sherds** lying apart on a plain, evenly lit
  background (a sheet of paper or cloth in a colour unlike the pottery).
  Each separate shape becomes one fragment.

Take all photos from straight above, at the same distance (same scale).

## How it works

1. **Outline.** For each piece, trace its outline and sample it every
   3 pixels. At each point note how sharply the edge bends and the colour just
   inside the edge.
2. **Compare edges.** Two pieces that broke apart share a stretch of edge:
   where one bends left the other bends right, and the paint lines up. Every
   stretch of one piece is compared with every stretch of the other.
3. **Fit.** For the best-looking stretch pairs, work out the turn and shift
   that lays one piece against the other, then polish the fit. Keep it if a
   long piece of edge touches, the colours agree, and the pieces do not
   overlap.
4. **Assemble.** Start from the biggest piece and keep adding the piece that
   fits most firmly against everything already placed. Pieces that fit nowhere
   are shown as separate groups.
5. **Settle.** Small fitting errors add up along a chain of pieces, so every
   few steps each piece is nudged to fit all its neighbours at once.
6. **Undo and redo.** At the end, each piece is lifted out and tried in every
   spot it could go. If another spot fits clearly better, it moves there.

## How well it does

On 26 generated pots (5 pots each of 6, 8, 12 and 16 pieces, plus 6 pots of 30 pieces):

* 6 to 12 pieces: every piece placed correctly on all 15 pots, typically
  within about 2 pixels. Each pot takes 2 to 8 seconds.
* 16 pieces: 76 of 80 pieces placed correctly. The misses were very small
  chips, whose short edges carry little information.
* 30 pieces (pot at `--scale 1.5`), 6 pots: every piece ended up in the
  right spot (within 10 pixels), and 169 of 177 within 5 pixels. Each pot
  takes about 40 seconds.

Run the tests with `pip install pytest && python -m pytest`.

## Known limits (things to improve next)

* Pieces must be photographed at the same scale, painted side up.
* Very small chips are sometimes put in the wrong place (on 16-piece pots at
  the default size, 4 of 80 pieces).
* Worn or chipped edges, and missing pieces between neighbours, will make
  matching harder than on the clean generated pots.
* Without a reference picture, the result may come out upside down.

## Code layout

```
potsherd/
  core.py            ideas shared by 2D and 3D: poses, fitting, matches, assemblies
  twod/
    synth.py         make a decorated pot and break it (test data with a known answer)
    fragment.py      load images, find outlines, bends and edge colours
    matching.py      compare edges of two pieces and find how they fit
    assembly.py      join all pieces into the whole pot
    render.py        draw the pictures
    evaluate.py      compare a result with the known answer
    pipeline.py      run all steps and save results
tests/
```

Poses are stored as standard rigid-transform matrices (3x3 in 2D, 4x4 in 3D),
and the fitting and assembly bookkeeping in `core.py` already works in either
dimension. The 3D version will add a `threed/` package with its own fragment
loading (meshes or point clouds), edge description and matching, and reuse the
rest.
