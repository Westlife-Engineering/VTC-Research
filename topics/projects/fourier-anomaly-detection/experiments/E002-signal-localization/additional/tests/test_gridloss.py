"""Synthetic checks independent of the G image roster, GPU and run filesystem."""

from fractions import Fraction
from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.fft import idctn

from additional import gridloss as gl
from regrid.operators import transform


def _run(rgb, raw, mask):
    h, w = rgb.shape[1:]
    valid = np.zeros(raw.shape, bool)
    valid[:(h+13)//14, :(w+13)//14] = True
    maps, _ = transform(raw, valid, rgb)
    projection = gl._projection(*mask.shape[::-1], w, h, raw.shape)
    return gl._image(maps, rgb, mask, projection)


def _select(rows, **keys):
    match, = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    return match


def test_spectral_reversal_and_rank_drop_in_an_exact_synthetic_block_pattern():
    def patch(low, high):
        c = np.zeros((14, 14))
        c[0, 1], c[4, 4] = low, high
        return .5 + idctn(c, norm="ortho")

    mono = np.hstack([patch(.5, .10), patch(0., .08), patch(0., .02)])
    rgb = np.stack([mono]*3).astype(np.float32)
    mask = np.zeros(mono.shape, bool)
    mask[5, 5] = True
    rows = _run(rgb, np.array([[.9, .8, .1]], np.float32), mask)
    ranks = {r["signal"]: r for r in rows["rank"] if r["scope"] == "all"}
    assert ranks["T"]["value"] == pytest.approx(.26, abs=1e-6)
    assert ranks["H"]["value"] == pytest.approx(.01, abs=1e-6)
    assert ranks["F"]["value"] == pytest.approx(.01/.260001, abs=1e-6)
    assert ranks["H"]["midrank"] == ranks["T"]["midrank"] == ranks["Raw"]["midrank"] == 5/6
    assert ranks["F"]["midrank"] == 1/6
    assert ranks["DctJoin"]["midrank"] == .5
    assert ranks["DctJoin"]["minus_raw"] == -1/3
    assert ranks["DctJoin"]["down"] == 1.
    change = _select(rows["pairs"], scope="all", before="H", after="F")
    assert change["flip_down"] == change["loss"] == 1.
    assert change["gain"] == change["flip_up"] == 0.
    unchanged = _select(rows["pairs"], scope="hot_both", before="Raw", after="DctJoin")
    assert unchanged["positive_regions"] == 1 and unchanged["regions"] == 0
    assert "win_after" not in unchanged
    hot = _select(rows["hotspot"], control="Raw")
    assert hot["baseline"] == hot["loss"] == hot["loss_active"] == .03
    assert hot["dct"] == hot["kept"] == hot["gain"] == 0.


def test_region_weights_do_not_pool_pixels_or_count_a_shared_cell_twice_per_pixel():
    # First region spans two cells with 2:1 native pixel counts. Another hits the second cell only.
    parts = np.array([0, 0, 1, 1]), np.array([0, 3]), np.array([3, 1])
    w, n = gl._weights(parts, np.array([1, 1, 0]))
    np.testing.assert_allclose(w, [1/3, 2/3, 0])
    assert n == 2
    w, n = gl._weights(parts, np.array([3, 2, 0]))
    np.testing.assert_allclose(w, [3/8, 5/8, 0])
    assert n == 2
    w, n = gl._weights(parts, np.array([10, 0, 0]))
    np.testing.assert_array_equal(w, [1., 0., 0.])
    assert n == 1


def test_zero_low_active_and_partial_are_disjoint_and_no_background_means_missing():
    rgb = np.zeros((3, 14, 43), np.float32)
    rgb[:, 4, 18] = 1e-4
    rgb[:, 4, 32] = .75
    mask = np.zeros((14, 43), bool)
    mask[0, ::14] = True
    out = _run(rgb, np.ones((2, 4), np.float32), mask)
    g, = out["geometry"]
    assert (g["full_cells"], g["partial_cells"], g["background_cells"]) == (3, 1, 0)
    assert g["partial_area"] == pytest.approx(1/43)
    assert g["full_area"] == 196
    for bucket in ("zero", "low", "active", "partial"):
        assert g["defect_"+bucket] == .25
    assert all(r["regions"] == 0 and "loss" not in r for r in out["pairs"])
    for scope, regions in (("all", 3), ("hot_fg", 3), ("active", 1)):
        r = _select(out["rank"], scope=scope, signal="Raw")
        assert r["regions"] == regions and r["midrank"] == .5 and r["same"] == 1.
    assert _select(out["rank"], scope="active", signal="T")["midrank"] == 5/6


def test_zero_energy_ties_and_missing_active_subset():
    rgb = np.zeros((3, 28, 28), np.float32)
    mask = np.zeros((28, 28), bool)
    mask[[12, 13, 14, 26], [12, 13, 14, 26]] = True
    out = _run(rgb, np.full((2, 2), .2, np.float32), mask)
    for row in out["pairs"]:
        if row["scope"] == "active":
            assert row["regions"] == row["positive_regions"] == 0
        else:
            assert row["regions"] == 2 and row["tie_before"] == row["tie_after"] == 1.
            assert row["win_before"] == row["win_after"] == .5
            assert row["loss"] == row["gain"] == 0.
    assert all(row["kept"] == pytest.approx(.01) for row in out["hotspot"])


@pytest.mark.parametrize("w,h,shape", [(42, 14, (1, 3)), (7, 7, (1, 1))])
def test_zero_native_population_and_only_partial_cell(w, h, shape):
    rgb = np.zeros((3, h, w), np.float32)
    raw = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    out = _run(rgb, raw, np.ones((1, 1), bool))
    g, = out["geometry"]
    assert g["background_cells"] == 0
    assert all(r["regions"] == 0 for r in out["pairs"])
    if w == 42:
        assert g["empty_full_cells"] == 2
        assert _select(out["rank"], scope="all", signal="Raw")["midrank"] == .5
    else:
        assert g["full_cells"] == 0 and g["defect_partial"] == 1.
        assert all(r["regions"] == 0 for r in out["rank"])
    assert all(r["kept"] == .01 for r in out["hotspot"])


def test_pair_transitions_against_independent_enumeration_in_every_scope():
    rng = np.random.default_rng(204)
    values = {k: rng.integers(0, 3, 6) for ab in gl.CHANGES for k in ab}
    fg = {"all": (np.array([.25, .75, 0, 0, 0, 0]), 2),
          "active": (np.array([1., 0, 0, 0, 0, 0]), 1),
          "hot_fg": (np.array([.6, .4, 0, 0, 0, 0]), 2)}
    area = np.array([9, 7, 1, 2, 4, 0])
    active = np.array([True, False, False, True, True, True])
    hot = np.array([10, 2, 0, 1, 2, 0])
    bg = np.array([False, False, True, True, True, False])
    rows = list(gl._pairs(values, fg, bg, area, active, hot))
    assert len(rows) == 5*len(gl.CHANGES)
    for r in rows:
        scope = r["scope"]
        left = {"active": [1., 0], "hot_fg": [.6, .4], "hot_both": [.6, .4]}.get(scope, [.25, .75])
        right = {"active": [0, .5, .5], "area": [1/7, 2/7, 4/7],
                 "hot_both": [0, .2, .8]}.get(scope, [1/3]*3)
        parts = []
        for i, j in product(range(2), range(2, 5)):
            w = left[i]*right[j-2]
            def win(key):
                v = values[r[key]]
                return 1. if v[i] > v[j] else (.5 if v[i] == v[j] else 0.)
            a, b = win("before"), win("after")
            parts.append(w*np.array([a, b, a == .5, b == .5, max(b-a, 0), max(a-b, 0),
                                     a-b == 1, b-a == 1]))
        metrics = ("win_before", "win_after", "tie_before", "tie_after", "gain", "loss", "flip_down", "flip_up")
        np.testing.assert_allclose([r[k] for k in metrics], np.sum(parts, axis=0), atol=1e-15)
        assert r["win_after"] - r["win_before"] == pytest.approx(r["gain"] - r["loss"])


def test_fixed_partial_score_can_lose_mass_when_hot_full_cell_area_changes():
    counts = np.ones(150, np.int64)
    counts[1] = 2
    original = np.zeros(150, np.float32)
    original[[0, 1, -1]] = [1., .1, .6]
    moved = original.copy()
    moved[[1, 0]] = original[[0, 1]]
    weights = np.zeros(150)
    weights[[1, -1]] = .5
    partial = np.arange(150) == 149
    allocations = {m: gl._allocation(moved if m == "DctJoin" else original, counts) for m in gl.MAPS}
    buckets = {"partial": partial, "active": ~partial}
    hot = _select(list(gl._hotspot(allocations, weights, buckets, 2)), control="Raw")
    assert hot["loss"] == hot["loss_partial"] == .51/2
    assert hot["gain"] == hot["gain_active"] == 1.51/4
    assert hot["kept"] == 0.


def test_close_large_quota_fractions_are_subtracted_as_integers_without_overflow():
    # Use fractions whose distinct values collapse to the same float if divided first.
    x, y = 200_000_000_000, 199_999_999_999
    a, b = np.array([x-1]), np.array([y-1])
    assert float(Fraction(x-1, x)) == float(Fraction(y-1, y))
    assert gl._signed_delta((a, x), (b, y), [0])[0] == float(Fraction(1, x*y))


def test_hierarchy_conditional_missingness_and_minimum_group_suppression():
    rows = []
    def add(db, category, group, value, nr=1):
        rows.append(dict(arm="N", db=db, category=category, group=group, uid=len(rows),
                         scope="all", before="Raw", after="DctJoin", win_after=value,
                         regions=nr, positive_regions=max(nr, 1), all_regions=max(nr, 1)))
    add("a2", "a", 1, 1., 8)
    add("a2", "a", 1, 0.)
    for g in range(2, 6):
        add("a2", "a", g, 0.)
    add("a2", "b", 1, 1.)
    add("real", "c", 1, 0.)
    add("real", "c", 2, np.nan, 0)
    data = pd.DataFrame(rows)
    out = gl._aggregate("pairs", data)
    assert "uid" not in out and "group" not in out
    assert out.query("category == 'a'").iloc[0].win_after == .1
    assert out.query("category == 'b'").win_after.isna().all()
    real = out.query("db == 'real' and category == 'all'").iloc[0]
    assert (real.groups, real.images, real.regions, real.all_groups, real.positive_regions) == (1, 1, 1, 2, 2)
    macro = out.query("db == 'equal-db'").iloc[0]
    assert macro.win_after == .275 and (macro.groups, macro.classes, macro.databases) == (7, 3, 2)
    # Missing one database must also suppress a would-be macro with at least five groups.
    omitted = gl._aggregate("pairs", data.drop(index=7))
    macro = omitted.query("db == 'equal-db'").iloc[0]
    assert macro.groups == 6 and not macro.supported and np.isnan(macro.win_after)
    with pytest.raises(ValueError, match="support"):
        gl._aggregate("pairs", pd.concat([data, data.head(1)]))


def test_wrong_join_and_partial_changes_are_rejected():
    rgb = np.zeros((3, 14, 29), np.float32)
    mask = np.zeros((14, 29), bool)
    mask[0, 0] = True
    projection = gl._projection(29, 14, 29, 14, (1, 3))
    maps = {m: np.array([[.2, .4, .7]], np.float32) for m in gl.MAPS}
    maps["DctJoin"][0, :2] = [.4, .2]
    with pytest.raises(ValueError, match="placement"):
        gl._image(maps, rgb, mask, projection)
    maps["DctJoin"][0, 2] = .8
    with pytest.raises(ValueError, match="map"):
        gl._image(maps, rgb, mask, projection)


def test_diagnose_synthetic_four_arm_hierarchy_and_reference_round_trip(monkeypatch):
    rgb = np.zeros((3, 28, 28), np.float32)
    templates = {}
    for n in (2, 3):
        mask = np.zeros((28, 28), bool)
        mask[1:1+4*n:4, 2] = True
        templates[n] = _run(rgb, np.ones((2, 2), np.float32), mask)
    packets, reference = [], []
    for arm in "LMHN":
        uid = 0
        for c in range(7):
            packet = []
            db = "a2" if c < 4 else "real"
            for group in range(1 if not c else 8):
                for _ in range(7 if not c else (6 if db == "a2" else 1)):
                    n = 2 + int(uid < 94)
                    row = dict(uid=uid, arm=arm, db=db, group=group, category=str(c), all_regions=n)
                    packet.append((row, templates[n]))
                    uid += 1
            packets.append(packet)
        rows = [r for packet in packets for r, _ in packet if r["arm"] == arm]
        for db, cat in [("a2" if c < 4 else "real", str(c)) for c in range(7)] + [
                ("a2", "all"), ("real", "all"), ("equal-db", "all")]:
            selected = [r for r in rows if db in (r["db"], "equal-db") and cat in (r["category"], "all")]
            for method in gl.MAPS:
                reference.append(dict(arm=arm, db=db, category=cat, method=method, images=len(selected),
                                      groups=len({(r["category"], r["group"]) for r in selected}),
                                      regions=sum(r["all_regions"] for r in selected), coverage=.01))
    monkeypatch.setattr(gl, "_inputs", lambda: (packets, {}, pd.DataFrame(reference)))
    monkeypatch.setattr(gl, "_packet", lambda packet, _: iter(packet))
    output = gl.diagnose()
    assert {k: len(v) for k, v in output.items()} == {
        "gridloss_geometry": 40, "gridloss_rank": 1320, "gridloss_pairs": 1800, "gridloss_hotspot": 160}
    for frame in output.values():
        assert not set(frame) & {"uid", "group", "task", "source", "mask", "path"}
        assert not frame.loc[frame.groups < 5, "supported"].any()
    hot = output["gridloss_hotspot"]
    assert hot.loc[hot.category == "0", "baseline"].isna().all()
    assert hot.loc[hot.supported, "kept"].eq(.01).all()
    rank = output["gridloss_rank"]
    assert rank.loc[rank.scope == "active", "midrank"].isna().all()
    assert rank.loc[rank.supported, "midrank"].eq(.5).all()
    # G class comparisons are verified before the one-group category is hidden.
    reference[0]["coverage"] += .1
    fake = [{**i, **r} for packet in packets for i, run in packet for r in run["hotspot"]]
    with pytest.raises(AssertionError):
        gl._aggregate("hotspot", pd.DataFrame(fake), pd.DataFrame(reference))


def test_large_tied_native_background_quotas_preserve_integer_masses():
    ranks = {k: np.array([2, 1, 3]) for ab in gl.CHANGES for k in ab}
    foreground = {scope: (np.array([1., 0., 0.]), 1) for scope in ("all", "active", "hot_fg")}
    area = np.array([1, 100_000_003, 110_000_011])
    hot = np.full(3, area.sum(), np.int64)
    assert sum(map(int, area*hot)) > 2**53
    rows = list(gl._pairs(ranks, foreground, np.array([False, True, True]), area, area > 0, hot))
    result = _select(rows, scope="hot_both", before="H", after="F")
    assert result["win_before"] == result["win_after"] == 100_000_003/210_000_014
    assert result["loss"] == result["gain"] == 0.

