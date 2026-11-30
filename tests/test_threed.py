import json

import numpy as np
import pytest

from potsherd.__main__ import main
from potsherd.threed.pcd import _lzf_decompress, read_pcd, write_pcd
from potsherd.threed.sherd import prepare_sherd
from potsherd.threed.synth import make_3d_pot


def _lzf_compress(data: bytes) -> bytes:
    """Small LZF compressor (literal runs and back references), for testing."""
    out = bytearray()
    lit = bytearray()
    last: dict[bytes, int] = {}
    i, n = 0, len(data)

    def flush():
        for s in range(0, len(lit), 32):
            chunk = lit[s:s + 32]
            out.append(len(chunk) - 1)
            out.extend(chunk)
        lit.clear()

    while i < n:
        key = data[i:i + 3]
        ref = last.get(key)
        last[key] = i
        if ref is not None and len(key) == 3 and 0 < i - ref <= 8192:
            ln = 3
            while i + ln < n and ln < 264 and data[ref + ln] == data[i + ln]:
                ln += 1
            flush()
            off = i - ref - 1
            L = ln - 2
            if L < 7:
                out.append((L << 5) | (off >> 8))
            else:
                out.append((7 << 5) | (off >> 8))
                out.append(L - 7)
            out.append(off & 0xFF)
            i += ln
        else:
            lit.append(data[i])
            i += 1
    flush()
    return bytes(out)


def test_lzf_round_trip():
    data = bytes(np.random.default_rng(0).integers(0, 4, 5000).astype(np.uint8)) + b"abcabcabc" * 200
    assert _lzf_decompress(_lzf_compress(data), len(data)) == data


@pytest.mark.parametrize("binary", [True, False])
def test_pcd_write_read(tmp_path, binary):
    rng = np.random.default_rng(1)
    P = rng.normal(size=(500, 3)) * 50
    C = rng.integers(0, 256, (500, 3)).astype(np.uint8)
    write_pcd(tmp_path / "a.pcd", P, C, binary=binary)
    pc = read_pcd(tmp_path / "a.pcd")
    assert np.allclose(pc.points, P, atol=1e-3)
    assert (pc.colors == C).all()


def test_pcd_binary_compressed_and_extra_fields(tmp_path):
    """A PCL-style compressed file with an extra field and a NaN point."""
    rng = np.random.default_rng(2)
    n = 300
    P = rng.normal(size=(n, 3)).astype(np.float32)
    P[5] = np.nan
    C = rng.integers(0, 256, (n, 3)).astype(np.uint32)
    rgb = ((C[:, 0] << 16) | (C[:, 1] << 8) | C[:, 2]).astype(np.uint32).view(np.float32)
    inten = rng.random(n).astype(np.float32)
    cols = [P[:, 0], P[:, 1], P[:, 2], inten, rgb]
    raw = b"".join(np.ascontiguousarray(c).tobytes() for c in cols)
    comp = _lzf_compress(raw)
    head = (f"VERSION 0.7\nFIELDS x y z intensity rgb\nSIZE 4 4 4 4 4\nTYPE F F F F F\nCOUNT 1 1 1 1 1\n"
            f"WIDTH {n}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary_compressed\n").encode()
    (tmp_path / "c.pcd").write_bytes(head + np.array([len(comp), len(raw)], np.uint32).tobytes() + comp)
    pc = read_pcd(tmp_path / "c.pcd")
    keep = np.ones(n, bool)
    keep[5] = False
    assert len(pc.points) == n - 1
    assert np.allclose(pc.points, P[keep])
    assert (pc.colors == C[keep]).all()


def test_axis_and_thickness_of_a_sherd(tmp_path):
    pot = make_3d_pot(tmp_path / "pot", n_pieces=6, seed=4)
    truth = json.loads((pot / "ground_truth.json").read_text())
    name = sorted(truth)[0]
    pc = read_pcd(pot / name)
    s = prepare_sherd(name, pc.points, pc.colors)
    M = np.array(truth[name])  # scan -> pot; the pot's axis is z
    true_axis = M[:3, :3].T @ [0, 0, 1]
    assert np.degrees(np.arccos(min(1, abs(s.frame[2, :3] @ true_axis)))) < 1.0
    assert abs(np.median(s.edge[:, 3]) - 6.0) < 0.3  # wall thickness, mm
    assert (s.face == 0).sum() > 0.2 * len(s.face) and (s.face == 1).sum() > 0.2 * len(s.face)


def test_demo3d_puts_the_pot_back_together(tmp_path):
    out = tmp_path / "demo"
    main(["demo3d", "--pieces", "6", "--seed", "2", "--out", str(out)])
    report = json.loads((out / "report.json").read_text())
    acc = report["accuracy"]
    assert acc["correctly_joined"] == acc["fragments"] == 6
    assert acc["misplaced"] == 0
    for name in ("comparison.png", "reassembled.png", "fragments.png", "reassembled.pcd"):
        assert (out / name).exists()


def test_solve_detects_point_clouds(tmp_path):
    pot = make_3d_pot(tmp_path / "pot", n_pieces=5, seed=3, missing=1)
    main(["solve", str(pot), "--out", str(tmp_path / "out")])
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["accuracy"]["misplaced"] == 0
    assert len(report["fragments"]) == 4
