# How to photograph sherds on both sides

A pot rarely breaks straight through its wall. Usually the break runs at a
slant, so the outline of a sherd seen from the outside is a little different
from its outline seen from the inside. Two pieces that broke apart share
that slanted break: where one piece's inside edge sticks out, its
neighbour's inside edge is cut back by the same amount. The app uses this to
tell true neighbours from pieces that only look alike, so it helps to give
it a photo of **both faces** of every piece.

## What you need

* A plain background in a colour unlike the pottery: a sheet of white or
  light grey paper, or a dark cloth for very pale pottery. No pattern, no
  wrinkles.
* Even light with no hard shadows. Daylight near a window (not direct sun),
  or two lamps from opposite sides, works well.
* A camera or phone held **straight above** the table, always at the
  **same height**. A stand or a stack of books helps. Turn off zoom.
* Optional but useful: a small ruler in a corner of the first photo, so you
  can tell real sizes later.

## The easy way: one photo for each side

1. Lay the sherds on the paper, **outside face up**, with a finger's width
   of space between them so they do not touch.
2. Take one photo from straight above. Save it as `outside/table1.jpg`.
3. Turn **each sherd over where it lies**, without moving it to a new spot.
   It is fine if it shifts a little.
4. Take a second photo from the same place, with the camera at the same
   height. Save it as `inside/table1.jpg` (same name as the first photo).
5. If you have more sherds than fit on one sheet, repeat with
   `table2.jpg`, `table3.jpg` and so on.

Your folder then looks like this:

```
my_pot/
  outside/
    table1.jpg
    table2.jpg
  inside/
    table1.jpg
    table2.jpg
```

The app finds each sherd in the photos and pairs its two faces by where it
lies on the paper. That is why each sherd must be turned over in place.

## The other way: one photo for each sherd

If you prefer, take a separate photo of each sherd. Give both photos of a
sherd the **same file name**, one in each folder:

```
my_pot/
  outside/
    sherd_01.jpg
    sherd_02.jpg
  inside/
    sherd_01.jpg
    sherd_02.jpg
```

## Then run

In Anaconda Prompt, go to the app's folder and run:

```
python -m potsherd solve C:\path\to\my_pot --out output\my_pot
```

Open `output\my_pot\comparison.png` to see the result. The outside is
shown on top, and the inside below it.

## Tips

* Where a break is slanted, you will see a thin strip of broken clay along
  the edge in the photo. That is fine and useful: the app finds that strip by
  its colour (the clay inside the wall usually looks different from the
  surfaces) and uses it to measure the slant. If your pottery has the same
  colour all the way through, it still works, but the inside photos help less.
* Wipe off loose dirt, but do not glue or fill anything.
* Keep the same camera height for every photo: pieces photographed at
  different sizes will not fit.
* Pieces that are missing are fine. The app joins what it can, and lists
  the pieces it could not place in `report.json` under `fits_nowhere`.
* If a sherd has no inside photo, the app still uses its outside photo.
* To compare with the old way, add `--one-side` to the command: the inside
  photos are then ignored.
