import numpy as np

from potsherd.core import apply, invert, kabsch, rigid_2d


def test_kabsch_recovers_rotation_and_shift():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(30, 2)) * 50
    T = rigid_2d(0.7, 12.0, -5.0)
    assert np.allclose(kabsch(P, apply(T, P)), T, atol=1e-8)


def test_kabsch_works_in_3d():
    rng = np.random.default_rng(1)
    P = rng.normal(size=(30, 3))
    c, s = np.cos(0.4), np.sin(0.4)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [1, 2, 3]
    assert np.allclose(kabsch(P, apply(T, P)), T, atol=1e-8)


def test_invert():
    T = rigid_2d(1.1, 3.0, 4.0)
    assert np.allclose(invert(T) @ T, np.eye(3))
