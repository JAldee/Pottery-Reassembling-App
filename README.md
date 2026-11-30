# Pottery Reassembling App

Put broken pottery back together from pictures or 3D scans of its pieces.

* **2D**: each fragment is a flat picture of its painted face, and
  optionally a second picture of its inside face.
* **3D** (first version): each fragment is a 3D scan saved as a `.pcd`
  point cloud. See [3D scans](#3d-scans-pcd-point-clouds) below.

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

## 3D scans (.pcd point clouds)

```bash
python -m potsherd demo3d
```

This makes a 3D pot with a 6 mm wall, breaks it into 10 sherds with rough,
slanted breaks, "scans" each sherd into its own `.pcd` file (random
position and turn, about one point every 0.8 mm, a little scanner noise),
puts them back together, and saves in `output/demo3d/`:

| File | What it shows |
| --- | --- |
| `comparison.png` | the original pot, the result from three sides, and the sherds as scanned |
| `reassembled.pcd` | the reassembled pot as one point cloud: open it in CloudCompare or MeshLab to turn it around |
| `report.json` | which sherds were joined, how well they fit, each sherd's pose, and per-sherd checks (radius, wall thickness, axis fit) |

![A 3D pot, reassembled from 10 scanned sherds](docs/3d-demo.png)

Options: `--pieces 16`, `--seed 5`, `--missing 2` (lose 2 sherds),
`--plain` (undecorated), `--thickness 8`, `--spacing 1.0`, `--slant 4`.
`python -m potsherd generate3d --out my_test_pot` only makes the `.pcd`
files.

**Your own scans:** put one `.pcd` file per sherd in a folder and run

```bash
python -m potsherd solve path/to/scans --out output/my_scans
```

`solve` notices the `.pcd` files and uses the 3D method. Each file must
hold **one whole sherd** (both faces and the break edges, as you get by
scanning it from both sides and merging), in millimetres. Colour (`rgb`)
is used if present; normals are not needed. `ascii`, `binary` and
`binary_compressed` files all work; no extra package is needed. See
[scanning sherds](docs/scanning-sherds.md).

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

### In 3D

The full mathematics is in the project's write-up (section 8). In short:

1. **Faces.** Fit a small plane around every point to get its normal.
   Link neighbouring points whose normals agree; the sharp corner where a
   face meets a break cuts the links, so the two largest linked parts are
   the outside and inside faces, and the rest is breaks (and rim).
2. **Axis.** A pot is a surface of revolution, so every surface normal
   meets the pot's axis, and on each face points at the same height are at
   the same distance from it. The axis is the line that best satisfies both
   rules (robust least squares, started from many directions).
3. **Edge curve.** In cylindrical coordinates (height h, radius r, angle
   alpha) around that axis, unroll the outside face onto a plane and trace
   its border every 1 mm. Each edge point carries the cylindrical
   descriptor [dh, r dalpha, r, t] (shape of the edge, radius, wall
   thickness), the slope of the profile and the paint colour. Level,
   straight stretches (rims, bases) are marked *natural* and never matched.
4. **Fit two sherds.** With both axes on the same line, only three things
   are free: upside down or not, a turn about the axis, a slide along it.
   Similar descriptors propose a placement; it is polished on the touching
   points only (any length of edge, not a fixed window) and kept if radius,
   thickness and profile slope agree, the colours agree and the sherds do
   not overlap.
5. **Assemble.** A small beam search (3 partial pots kept, 5 next joins
   tried for each) adds sherds by how much break they touch on all sherds
   already placed. A sherd whose spot is unsure is set aside
   (`fits_nowhere`), as in 2D.
6. **Final 3D fit.** Each placed sherd is nudged in all six degrees of
   freedom so its break surface lies on its neighbours' break surfaces
   (point-to-plane ICP), which also corrects small axis errors.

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

### 3D

First version. On 18 generated pots (6 pots each of 10 and 16 decorated
sherds, and 6 plain pots broken into 12 with 2 lost), a sherd counts as
right if it ends up within 3 mm of its true place:

| pots | right | wrong place | set aside |
| --- | --- | --- | --- |
| 10 sherds, decorated (60 sherds) | 57 | 3 | 0 |
| 16 sherds, decorated (96 sherds) | 72 | 19 | 5 |
| 12 sherds, plain, 2 lost (60 sherds left) | 40 | 17 | 3 |

Right sherds sit on average 1 to 2 mm from their true place. Each pot
takes 25 to 45 seconds. Four of the six 10-sherd pots and two of the
16-sherd pots came out completely right. Most errors come from one wrong
early join that carries a whole cluster of correctly joined sherds with it
into the wrong spot.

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
* 3D: only wheel-made (axially symmetric) vessel walls; bases, handles and
  flat sherds have no usable axis yet. Each `.pcd` must hold one complete,
  cleaned sherd (both faces). Results on real scans are untested so far.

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
  threed/
    pcd.py           read and write .pcd point clouds (ascii, binary, compressed)
    synth.py         make a 3D pot with a real wall, break it, save .pcd scans
    sherd.py         normals, faces, symmetry axis, edge curve and descriptor
    matching.py      fit pairs of sherds (flip, turn and slide along the axis)
    assembly.py      beam search, missing-piece check, final 3D fit (ICP)
    render.py        pictures of point clouds
    evaluate.py      compare a result with the known answer
    pipeline.py      run all steps and save results
tests/
```

Poses are stored as standard rigid-transform matrices (3x3 in 2D, 4x4 in 3D);
`core.py` (Kabsch fitting, matches, assemblies) is shared by both.
