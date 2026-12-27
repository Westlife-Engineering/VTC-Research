"""Synthetic native rasters only. No source images or Run inputs."""
from pathlib import Path

import numpy as np
import pytest

from transfer.shape import describe, texture


def test_native_box_order_contact_and_threshold():
    m = np.zeros((24, 40), dtype=bool)
    m[0, 38] = m[1, 39] = True
    m[3:6, 5:14] = True
    m[9:17, 8:11] = True
    m[-1, -1] = True
    assert describe(m) == [
        dict(component=1, pixels=2, aspect=1., edge=1, thickness=1., shape="compact"),
        dict(component=2, pixels=27, aspect=3., edge=0, thickness=3., shape="elongated"),
        dict(component=3, pixels=24, aspect=8/3, edge=0, thickness=3., shape="compact"),
        dict(component=4, pixels=1, aspect=1., edge=1, thickness=1., shape="compact"),
    ]


def test_original_scorer_parity(monkeypatch, tmp_path):
    monkeypatch.setenv("E001_RUN", str(tmp_path))
    monkeypatch.setenv("E002_RUN", str(tmp_path))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]/"E001-resolution-sensitivity"))
    from signalops.score import components

    rng = np.random.default_rng(42)
    nested = np.ones((11, 13), dtype=bool)
    nested[1:-1, 1:-1] = False
    nested[3:6, 4:7] = True
    for m in [nested, nested.T, *(rng.random((31, 55)) < p for p in (.01, .1, .35, .8, 1.))]:
        old = m.copy()
        out = describe(m)
        assert sum(r["pixels"] for r in out) == int(m.sum())
        for r, (info, _) in zip(out, components(m), strict=True):
            for key in ("component", "pixels", "edge", "thickness"):
                assert r[key] == info[key]
            ratio = max(info["right"]-info["left"], info["bottom"]-info["top"]) / info["short"]
            assert r["aspect"] == ratio
            assert r["shape"] == ("elongated" if ratio >= 3 else "compact")
        np.testing.assert_array_equal(m, old)


def reference(rgb):
    """Exact Python integer sums, centering via n*sum(y²)-sum(y)²."""
    y = [[299*r + 587*g + 114*b for r, g, b in row] for row in rgb.tolist()]
    values = sum(y, [])
    n = len(values)
    total = n*sum(v*v for v in values) - sum(values)**2
    e = 0
    for i, row in enumerate(y):
        for j, v in enumerate(row):
            if i:
                e += (y[i-1][j]-v)**2
            if j:
                e += (row[j-1]-v)**2
    return n*e/(8*total) if total else 0.


def test_texture_limits_structure_and_no_wrap():
    flat = np.full((11, 13, 3), [9, 37, 241], dtype=np.uint8)
    assert texture(flat) == texture(flat[:1, :1]) == 0.
    # Different colors, same luminance: 299*11 + 587 == 114*34.
    equal = np.array([[[11, 1, 0], [0, 0, 34]]], dtype=np.uint8)
    assert texture(equal) == 0.
    pair = np.array([[[0]*3, [255]*3]], dtype=np.uint8)
    assert texture(pair) == texture(pair.transpose(1, 0, 2)) == .25
    checker = np.repeat((np.indices((8, 8)).sum(0)%2)[..., None], 3, axis=2).astype(np.uint8)
    assert texture(checker) == .875
    assert texture(checker*70+20) == texture(checker)
    assert texture(checker) > texture(np.sort(checker, axis=1))


def test_texture_integer_reference_and_strides():
    rng = np.random.default_rng(41)
    arr = rng.integers(0, 256, size=(17, 23, 3), dtype=np.uint8)
    old = arr.copy()
    for x in (arr, arr[:1], arr[:, :1], arr[::-1], arr[:, ::-2], arr.transpose(1, 0, 2)):
        value = texture(x)
        assert type(value) is float and 0 <= value <= 1
        assert value == pytest.approx(reference(x), abs=1.e-15)
    np.testing.assert_array_equal(arr, old)


@pytest.mark.parametrize("mask", [np.zeros((3, 4), bool), np.empty((0, 3), bool),
                                  np.ones((5, 8), np.uint8), np.ones((2, 3, 1), bool), None])
def test_bad_mask(mask):
    with pytest.raises(ValueError):
        describe(mask)


@pytest.mark.parametrize("rgb", [np.zeros((3, 4, 3), float), np.empty((0, 2, 3), np.uint8),
                                 np.ones((5, 8), np.uint8), np.ones((2, 3, 4), np.uint8), None])
def test_bad_texture(rgb):
    with pytest.raises(ValueError):
        texture(rgb)
