import cv2
import numpy as np

from potsherd.twod.fragment import load_fragments
from potsherd.twod.pipeline import reassemble
from potsherd.twod.render import render_scattered
from potsherd.twod.synth import make_broken_pot


def test_reassembles_synthetic_pot(tmp_path):
    frag_dir = make_broken_pot(tmp_path / "pot", n_pieces=6, seed=2)
    report = reassemble(frag_dir, tmp_path / "out", tmp_path / "pot/original.png",
                        tmp_path / "pot/ground_truth.json", verbose=False)
    acc = report["accuracy"]
    assert acc["correctly_joined"] == 6
    assert acc["groups"] == 1
    assert acc["mean_error_px"] < 4
    for name in ("fragments.png", "reassembled.png", "comparison.png", "report.json"):
        assert (tmp_path / "out" / name).exists()


def test_loads_several_sherds_from_one_photo(tmp_path):
    frag_dir = make_broken_pot(tmp_path / "pot", n_pieces=5, seed=4)
    frags = load_fragments(frag_dir)
    photo = render_scattered(frags, labels=False)  # pieces on a plain background, no transparency
    path = tmp_path / "photo.jpg"
    cv2.imwrite(str(path), cv2.cvtColor(photo, cv2.COLOR_RGB2BGR))
    from_photo = load_fragments(path)
    assert len(from_photo) == len(frags)
    areas = sorted(f.area for f in frags)
    photo_areas = sorted(f.area for f in from_photo)
    assert np.allclose(areas, photo_areas, rtol=0.1)
