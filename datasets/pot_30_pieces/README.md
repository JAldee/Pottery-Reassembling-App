# Test pot broken into 30 pieces

* `fragments/` – 30 fragment images (PNG with transparent background), each
  turned at a random angle and shuffled, so the file order gives no hints.
* `original.png` – the whole pot before it was broken.
* `ground_truth.json` – where each fragment really belongs (used only to
  check the result, never to solve it).

Made with `python -m potsherd generate --pieces 30 --seed 21 --scale 1.5`.

## Try it

From the top folder of the repository:

```bash
python -m potsherd solve datasets/pot_30_pieces/fragments \
    --original datasets/pot_30_pieces/original.png \
    --truth datasets/pot_30_pieces/ground_truth.json \
    --out output/pot_30
```

It takes about 40 seconds, then open `output/pot_30/comparison.png`.
On this set the app puts all 30 pieces in the right spot: 28 within
5 pixels and the last 2 within 10 pixels.
