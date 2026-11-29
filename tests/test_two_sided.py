import json

import cv2
import numpy as np

from potsherd.twod.fragment import load_fragments
from potsherd.twod.pipeline import reassemble
from potsherd.twod.render import BG
from potsherd.twod.synth import make_two_sided_pot


def test_two_sided_pot_with_missing_pieces(tmp_path):
    pot = make_two_sided_pot(tmp_path / "pot", n_pieces=9, seed=3, missing=1)
    assert len(json.loads((pot / "missing.json").read_text())) == 1
    report = reassemble(pot, tmp_path / "out", verbose=False)
    acc = report["accuracy"]
    assert report["both_sides_used"]
    assert acc["fragments"] == len(list((pot / "outside").glob("*.png")))
    assert acc["misplaced"] == 0
    assert acc["correctly_joined"] + len(report["fits_nowhere"]) >= acc["fragments"] - 1
    assert acc["inside_photo_alignment_px"] < 4
    for name in ("comparison.png", "reassembled_inside.png", "fragments_inside.png"):
        assert (tmp_path / "out" / name).exists()


def test_one_side_mode_still_works_on_two_sided_data(tmp_path):
    pot = make_two_sided_pot(tmp_path / "pot", n_pieces=6, seed=2)
    report = reassemble(pot, tmp_path / "out", verbose=False, one_side=True)
    assert not report["both_sides_used"]
    assert report["accuracy"]["correctly_joined"] == 6


def _photo(images, centres, size=(900, 900)):
    """Lay pieces on a plain background, centred at the given points."""
    canvas = np.ones((size[1], size[0], 3), np.float32) * np.array(BG, np.float32)
    for img, (cx, cy) in zip(images, centres):
        h, w = img.shape[:2]
        x, y = int(cx - w / 2), int(cy - h / 2)
        a = img[..., 3:4].astype(np.float32) / 255.0
        canvas[y:y + h, x:x + w] = canvas[y:y + h, x:x + w] * (1 - a) + img[..., :3] * a
    return cv2.cvtColor(canvas.astype(np.uint8), cv2.COLOR_RGB2BGR)


def test_pairs_sherds_turned_over_in_place(tmp_path):
    pot = make_two_sided_pot(tmp_path / "pot", n_pieces=4, seed=5)
    names = sorted(p.name for p in (pot / "outside").glob("*.png"))
    read = lambda p: cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
    centres = [(220, 220), (660, 230), (230, 670), (670, 660)][:len(names)]
    photos = tmp_path / "photos"
    for side in ("outside", "inside"):
        (photos / side).mkdir(parents=True)
        imgs = [read(pot / side / n) for n in names]
        # Turned over where it lay: about the same spot, a little shifted.
        cs = centres if side == "outside" else [(x + 9, y - 7) for x, y in centres]
        cv2.imwrite(str(photos / side / "table.jpg"), _photo(imgs, cs))
    frags = load_fragments(photos)
    assert len(frags) == len(names)
    assert all(f.has_inside for f in frags)
    # Each piece got its own inside: the inside photo covers about the same area.
    for f in frags:
        inside_area = (f.inside_rgba[..., 3] >= 128).sum()
        assert abs(inside_area - f.area) < 0.2 * f.area
