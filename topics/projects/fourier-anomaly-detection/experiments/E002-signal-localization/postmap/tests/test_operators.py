"""Synthetic checks only. No archive, image, label, GPU or filesystem inputs."""

import json
from itertools import product

import numpy as np
import pytest

from postmap.operators import SPECS, _changes, _order, transform


def run(a):
    grid = np.asarray(a, dtype=np.float32)
    return transform(grid, np.ones_like(grid, dtype=bool))


def test_schema_precision_repeatability_and_no_mutation():
    a = np.random.default_rng(140).random((13, 19), dtype=np.float32)
    valid = a > np.float32(.12)
    a[~valid] = np.nan
    a.setflags(write=False)
    valid.setflags(write=False)
    first, diagnostics = transform(a, valid)
    again, repeated = transform(a, valid)
    assert tuple(first) == tuple(SPECS)
    assert len(first) == 9
    assert diagnostics == repeated
    assert all(type(v) in (int, float, bool) for v in diagnostics.values())
    json.dumps([SPECS, diagnostics], allow_nan=False)
    for name, response in first.items():
        assert set(SPECS[name]) == {"controls", "setup"}
        controls = SPECS[name]["controls"]
        assert set(controls) <= set(first) - {name}
        assert name == "Raw" or "Raw" in controls
        assert response.dtype == np.float32 and response.shape == a.shape
        assert np.isfinite(response).all() and 0 <= response.min() <= response.max() <= 2
        assert not np.any(response[~valid])
        np.testing.assert_array_equal(response, again[name])
        assert not np.shares_memory(response, a)
    assert diagnostics["Raw_moved"] == 0
    assert not any(diagnostics[f"Raw_{k}"] for k in ("split", "merged", "reversed"))


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (2, 1), (7, 8)])
@pytest.mark.parametrize("constant", [0, .1, 2])
def test_exact_flat_fields_even_at_boundaries(shape, constant):
    a = np.full(shape, constant, dtype=np.float32)
    maps, d = run(a)
    for name in ("Raw", "Smooth", "AxisMean", "Line", "Bend"):
        np.testing.assert_array_equal(maps[name], a)
    for name in ("Demean", "Hot", "Density", "Connect"):
        assert not maps[name].any()
    assert not d["hot_count"] and not d["dense_rank"]
    assert all(d[f"{name}_levels"] == 1 and d[f"{name}_moved"] == 0 for name in maps)


def test_padded_canvas_equals_valid_crop_and_ignores_nonfinite_fill():
    a = np.random.default_rng(112).random((7, 9), dtype=np.float32)
    crop, _ = run(a)
    valid = np.zeros((8, 12), dtype=bool)
    valid[:7, :9] = True
    for fill in (np.nan, np.inf, -5, 2):
        canvas = np.full(valid.shape, fill, np.float32)
        canvas[valid] = a.ravel()
        maps, d = transform(canvas, valid)
        for name in maps:
            np.testing.assert_array_equal(maps[name][:7, :9], crop[name])
            assert not maps[name][~valid].any()
        assert (d["valid"], d["invalid"], d["axis_fallback"]) == (63, 33, 28)


def test_staircase_bits_hot_ties_and_strictly_monotone_negative_control():
    a = np.repeat(np.arange(5, dtype=np.float32) / 4, 5).reshape(5, 5)
    a[0, 1] = np.float32(-0.0)
    maps, d = run(a)
    np.testing.assert_array_equal(maps["Raw"].view(np.uint32), a.view(np.uint32))
    assert (d["hot_quota"], d["hot_cut"], d["hot_count"]) == (3, 1, 5)
    assert d["Hot_merged"] and not d["Hot_split"] and not d["Hot_reversed"]
    assert d["Hot_moved"] == 20 and d["Raw_levels"] == 5
    original = a.ravel()
    monotone = np.square(original) + np.float32(1)
    assert _changes(_order(original), monotone) == dict(
        levels=5, moved=0, reversed=False, merged=False, split=False
    )


def test_rank_flags_exhaustive_against_pairwise_oracle():
    reference = np.array([0, 0, .25, 1], np.float32)
    raw = np.sign(reference[:, None] - reference)
    for scores in product(range(3), repeat=4):
        values = np.array(scores, np.float32)
        now = np.sign(values[:, None] - values)
        expected = dict(
            moved=np.count_nonzero(raw.sum(1) != now.sum(1)),
            reversed=np.any(raw * now < 0),
            merged=np.any((raw != 0) & (now == 0)),
            split=np.any((raw == 0) & (now != 0)),
            levels=len(set(scores)),
        )
        assert _changes(_order(reference), values) == expected


def test_signed_fallback_preserves_raw_bits_and_tie_order():
    limit = np.finfo(np.float32).max
    a = np.array([[-limit, -2, -1], [-1, -0., 0.], [.25, 1, limit]], np.float32)
    normalized = np.array([[0, 1, 2], [2, 3, 3], [4, 5, 6]], np.float32) / 6
    with np.errstate(all="raise"):
        maps, d = run(a)
        expected, _ = run(normalized)
    assert d["dense_rank"] and d["Raw_moved"] == 0
    np.testing.assert_array_equal(maps["Raw"].view(np.uint32), a.view(np.uint32))
    for name in maps.keys() - {"Raw"}:
        np.testing.assert_array_equal(maps[name], expected[name])


def test_hole_excludes_middle_and_zero_border_never_wraps():
    a = np.zeros((7, 7), np.float32)
    a[0, 0] = a[0, 2] = a[-1, 0] = 1
    valid = np.ones(a.shape, bool)
    valid[0, 1] = False
    a[0, 1] = 2
    maps, _ = transform(a, valid)
    assert maps["Smooth"][0, 0] == pytest.approx(1/3)
    assert maps["Demean"][0, 0] == pytest.approx(2/3)
    assert maps["Density"][0, 0] == pytest.approx(2/13)
    assert maps["Connect"][0, 0] == pytest.approx(1/13)
    for name in ("Line", "Bend", "AxisMean"):
        assert maps[name][1, 1] == maps["Smooth"][1, 1]


def test_equal_histogram_line_and_corner_have_opposite_geometric_preferences():
    straight = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]], np.float32)
    bent = np.array([[0, 1, 0], [0, 1, 1], [0, 0, 0]], np.float32)
    for a, line, bend in [(straight, 1, 2/3), (bent, 2/3, 5/6)]:
        maps, _ = run(a)
        for name, value in dict(Smooth=1/3, Demean=2/3, AxisMean=.5, Line=line, Bend=bend).items():
            assert maps[name][1, 1] == pytest.approx(value)
        for k in range(4):
            for transformed in (np.rot90(a, k), np.rot90(a[:, ::-1], k)):
                result, _ = run(transformed)
                for name in maps:
                    assert result[name][1, 1] == maps[name][1, 1]


def test_rotations_and_reflections_equivariant_with_irregular_support():
    rng = np.random.default_rng(170)
    a = rng.random((9, 13), dtype=np.float32) * 2
    valid = rng.random(a.shape) > .08
    baseline, diagnostics = transform(a, valid)
    for k in range(4):
        for stride in (-1, 1):
            def rotate(x):
                return np.rot90(x[:, ::stride], k)

            maps, d = transform(rotate(a), rotate(valid))
            for name in maps:
                np.testing.assert_array_equal(maps[name], rotate(baseline[name]))
            assert d == diagnostics


def test_connectivity_reverses_a_distance_matched_density_preference():
    a = np.zeros((12, 12), np.float32)
    a[3, 3] = a[3, 1] = a[3, 5] = a[1, 3] = a[5, 3] = 1
    a[8, 8:10] = .8
    maps, d = run(a)
    assert maps["Density"][3, 3] > maps["Density"][8, 8]
    assert maps["Connect"][3, 3] < maps["Connect"][8, 8]
    assert d["Connect_reversed"] and not d["Hot_reversed"]


def test_local_connectivity_against_two_round_flood_fill():
    rng = np.random.default_rng(321)
    a = rng.integers(0, 2, (31, 27)).astype(np.float32)
    valid = rng.random(a.shape) > .05
    maps, _ = transform(a, valid)
    points = set(zip(*np.nonzero((a == 1) & valid)))
    for y, x in points:
        reachable = {(y, x)}
        for _ in range(2):
            reachable |= {(i+dy, j+dx) for i, j in reachable for dy, dx in
                          ((1, 0), (-1, 0), (0, 1), (0, -1))} & points
        nearby = sum(abs(y-i) + abs(x-j) <= 2 for i, j in points)
        assert maps["Connect"][y, x] == np.float32(len(reachable) / 13)
        assert maps["Density"][y, x] == np.float32(nearby / 13)
    assert np.all(maps["Connect"] <= maps["Density"])


@pytest.mark.parametrize("bad", [np.nan, -np.inf, np.inf])
def test_bad_values_and_malformed_inputs_are_rejected(bad):
    a = np.array([[1, bad]], np.float32)
    v = np.ones_like(a, dtype=bool)
    with pytest.raises(ValueError):
        transform(a, v)
    a.fill(1)
    for grid, valid in ((a.astype(np.float64), v), (a.ravel(), v.ravel()), (a, ~v),
                        (a, v.astype(np.uint8)), (a, v.T), (a[:0], v[:0])):
        with pytest.raises(ValueError):
            transform(grid, valid)
