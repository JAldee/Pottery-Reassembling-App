# Pottery Reassembling App

Put broken pottery back together from pictures of its pieces.

This first version works in **2D**: each fragment is a flat picture of its
painted face, and optionally a second picture of its inside face. A **3D**
version (fragments as scanned 3D shapes) comes next and will reuse the same
core code.

![Original pot, its scattered fragments, and the automatic reassembly](docs/demo.png)

## Try it

**On Windows, new to Python?** Follow the [step-by-step guide](docs/how-to-run-on-windows.md).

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

### Both faces of every piece, with pieces missing

A pot rarely breaks straight through its wall: the break usually runs at a
slant, so a sherd's outline from the outside differs from its outline from
the inside. Photographing both faces lets the app check that two pieces
fit on **both** faces and share the same slanted break, which rules out
many pieces that only look alike. It is also the first step towards 3D.

```bash
python -m potsherd demo --two-sided --pieces 12 --missing 2
```

This makes a pot whose cracks run through the wall at a slant, photographs
each piece on both faces, loses 2 pieces (as on a real dig), and puts the
rest back together. `comparison.png` shows the outside on top and the
inside below. Add `--plain` for an undecorated pot, where the painted
pattern cannot help.

![Plain pot with 2 pieces lost, put back together from both faces](docs/two-sided-demo.png)

`datasets/pot_two_sided/` is a ready-made set (a plain pot, 19 pieces,
2 lost): see [its README](datasets/pot_two_sided/README.md). To photograph your own
sherds on both sides, follow [this guide](docs/photographing-sherds.md).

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

If `path/to/fragments` has two folders inside it, `outside` and `inside`,
both faces are used. See [how to photograph sherds on both
sides](docs/photographing-sherds.md). Add `--one-side` to use the outside
photos only.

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

**With inside photos**, each inside photo is first flipped (turning a sherd
over swaps left and right) and laid on its outside photo. Along the edge,
the app measures how far the inside edge sticks out past the outside edge,
or stays back from it: that is the slant of the break. In steps 2 and 3,
two true neighbours must touch on both faces, and where one sticks out the
other must stay back by the same amount. Their inside colours must agree
too.

## How well it does

On 26 generated pots (5 pots each of 6, 8, 12 and 16 pieces, plus 6 pots of 30 pieces):

* 6 to 12 pieces: every piece placed correctly on all 15 pots, typically
  within about 2 pixels. Each pot takes 2 to 8 seconds.
* 16 pieces: 77 of 80 pieces placed correctly. Of the other 3 (very small
  chips, whose short edges carry little information), 2 were set aside as
  "could not place with confidence" and 1 was put in a wrong spot.
* 30 pieces (pot at `--scale 1.5`), 6 pots: every piece ended up in the
  right spot (within 10 pixels), and 169 of 177 within 5 pixels. Each pot
  takes about 40 seconds.

Run the tests with `pip install pytest && python -m pytest`.

### Both faces versus outside only

On 24 generated pots with slanted breaks (12 and 16 pieces; half decorated,
half plain; half with 2 pieces lost), 312 pieces in all:

| | in the right place | in a wrong place | set aside |
| --- | --- | --- | --- |
| outside photos only (`--one-side`) | 253 | 41 | 18 |
| both faces | **302** | **8** | 2 |

The gain is biggest on plain pots, where colour gives no help (148 of 156
right with both faces, 121 with the outside only), and on pots with lost
pieces (138 of 144 versus 105).

### Missing pieces

When pieces are lost, a piece that bordered a lost one may still find
*some* spot where it seems to fit. After assembling, every piece is checked:
if it touches too little edge, or another spot would suit it almost as
well, it is **set aside** instead of being forced in. Set-aside pieces are
shown on their own next to the pot and listed under `fits_nowhere` in
`report.json`. The gaps left by lost pieces show as holes.

## Known limits (things to improve next)

* Pieces must be photographed at the same scale.
* The two-face model treats the wall as flat. On a real pot the inside
  surface is curved and slightly smaller than the outside; the 3D version
  will handle that.
* Very small chips are sometimes put in the wrong place (on 16-piece pots at
  the default size, 4 of 80 pieces).
* Worn or chipped edges will make matching harder than on the clean
  generated pots.
* Without a reference picture, the result may come out upside down.

## Code layout

```
potsherd/
  core.py            ideas shared by 2D and 3D: poses, fitting, matches, assemblies
  twod/
    synth.py         make a decorated pot and break it (test data with a known answer),
                     optionally with slanted breaks, inside photos and lost pieces
    fragment.py      load images, find outlines, bends and edge colours;
                     lay each inside photo on its outside photo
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
