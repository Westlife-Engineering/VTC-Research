"""Synthetic, CPU-only checks for within-scene illumination effects."""
from itertools import product
from math import nextafter

import numpy as np
import pandas as pd
import pytest

from illumination.pairs import describe


def frames():
    def panel(scores, coverage, expected, miss):
        return pd.DataFrame({
            "group": list("abcdefgh"), "kind": ["normal"]*4 + ["tiny"]*4,
            "score": scores, "threshold": .5, "opened": [int(s > .5) for s in scores],
            "coverage": [np.nan]*4 + coverage, "expected": [np.nan]*4 + expected,
            "miss": [np.nan]*4 + miss,
            "category": "cat", "arm": "M", "method": "example",
        }).set_index("group")
    x = panel([.125, .5, .75, .625, .5, .375, .875, .875],
              [.5, .25, .75, .5], [0., .25, .75, .5], [0, 0, 0, 0])
    y = panel([.125, .75, .5, .875, .25, .875, .5, .75],
              [0., .75, .25, .875], [.75, .25, .5, .5], [1, 0, 0, 0])
    return x, y.iloc[::-1].copy()


def test_group_alignment_counts_and_decomposition():
    x, y = frames()
    copies = x.copy(), y.copy()
    out = describe(x, y)
    for frame, old in zip((x, y), copies):
        pd.testing.assert_frame_equal(frame, old)
    assert out == describe(x.iloc[::-1], y.iloc[::-1])
    keys = {"threshold", "pairs", "gate", "position", "gated_delta",
            "gate_expected", "position_expected", "gated_expected_delta"}
    for kind in ("normal", "tiny"):
        keys.update(f"{kind}_{field}" for field in
                    ("n", "00", "01", "10", "11", "up", "down", "same",
                     "margin_base", "margin_other", "open_base", "open_other"))
    for light in ("base", "other"):
        keys.update(f"{field}_{light}" for field in
                    ("win", "tie", "auc", "miss", "coverage", "expected", "gated", "gated_expected"))
    assert set(out) == keys and len(out) == 48
    assert all(type(v) in (int, float) for v in out.values())
    assert out["threshold"] == .5
    for kind in ("normal", "tiny"):
        assert out[kind+"_n"] == 4
        for label in ("00", "01", "10", "11"):
            assert out[kind+"_"+label] == 1
        for light, table in (("base", x), ("other", y)):
            subset = table[table.kind == kind]
            assert out[f"{kind}_open_{light}"] == .5
            assert out[f"{kind}_margin_{light}"] == subset.score.mean() - .5
    for k, counts in (("normal", [2, 1, 1]), ("tiny", [1, 3, 0])):
        assert [out[k+"_"+d] for d in ("up", "down", "same")] == counts
    assert out["pairs"] == 16
    assert (out["win_base"], out["tie_base"], out["auc_base"]) == (10, 1, 10.5/16)
    assert (out["win_other"], out["tie_other"], out["auc_other"]) == (7, 3, 8.5/16)
    assert (out["miss_base"], out["miss_other"]) == (0, .25)
    assert (out["coverage_base"], out["coverage_other"]) == (.5, 1.875/4)
    assert (out["expected_base"], out["expected_other"]) == (1.5/4, 2/4)
    assert (out["gated_base"], out["gated_other"]) == (1.25/4, 1.625/4)
    assert (out["gate"], out["position"], out["gated_delta"]) == (0, .375/4, .375/4)
    assert (out["gated_expected_base"], out["gated_expected_other"]) == (1.25/4, .75/4)
    assert (out["gate_expected"], out["position_expected"],
            out["gated_expected_delta"]) == (-.375/4, -.125/4, -.5/4)


def test_one_group_per_kind_ulp_boundary_and_equal_scores():
    x, y = (table.loc[["b", "e"]].drop(columns=["category", "arm", "method"])
            for table in frames())
    y.loc["b", ["score", "opened"]] = [.5, 0]
    y.loc["e", ["score", "opened"]] = [nextafter(.5, 1.), 1]
    out = describe(x, y)
    assert out["pairs"] == out["tie_base"] == out["win_other"] == 1
    assert out["tiny_01"] == out["normal_00"] == out["tiny_up"] == 1
    assert out["auc_base"] == .5 and out["auc_other"] == 1.
    assert out["gate"] == -out["position"] == .25
    assert out["gated_delta"] == 0
    assert out["gated_expected_delta"] == .75


def test_unequal_strata_brute_force_and_switching_order():
    x, y = (table.drop(index=["c", "d"]) for table in frames())
    rng = np.random.default_rng(42)
    for _ in range(12):
        for table in (x, y):
            table["score"] = rng.integers(0, 7, len(table)) / 6.
            table["opened"] = table.score > table.threshold
            table.loc[table.kind == "tiny", ["coverage", "expected"]] = rng.random((4, 2))
            table.loc[table.kind == "tiny", "miss"] = 0.
        out, reverse = describe(x, y), describe(y, x)
        for light, tab in (("base", x), ("other", y)):
            tiny, normal = tab[tab.kind == "tiny"], tab[tab.kind == "normal"]
            pairs = list(product(tiny.score, normal.score))
            assert out["pairs"] == len(pairs) == 8
            assert out["win_"+light] == sum(i > j for i, j in pairs)
            assert out["tie_"+light] == sum(i == j for i, j in pairs)
        for field, suffix in (("coverage", ""), ("expected", "_expected")):
            # Average the two possible orders of changing the gate and location.
            def outcome(gates, location):
                v = location.loc[location.kind == "tiny", field]
                return (gates.opened.loc[v.index] * v).mean()
            aa, ab, ba, bb = (outcome(a, b) for a, b in product((x, y), repeat=2))
            assert out["gate"+suffix] == pytest.approx(((ba-aa)+(bb-ab))/2)
            assert out["position"+suffix] == pytest.approx(((ab-aa)+(bb-ba))/2)
            delta = out["gated"+suffix+"_delta"]
            assert delta == out["gate"+suffix] + out["position"+suffix]
            assert delta == pytest.approx(bb-aa, abs=1e-15)
            assert reverse["gated"+suffix+"_delta"] == -delta


@pytest.mark.parametrize("change", [
    lambda y: y.rename(index={"g": "a"}),
    lambda y: y.rename(index={"h": "i"}),
    lambda y: y.rename(index={"a": None}),
    lambda y: y.rename_axis("uid"),
    lambda y: y.assign(kind="tiny"),
    lambda y: y.assign(kind="normal"),
    lambda y: y.assign(kind=y.kind.replace({"normal": "other"})),
    lambda y: y.assign(kind=y.kind.replace({"normal": "tiny", "tiny": "normal"})),
    lambda y: y.drop(columns="score"),
    lambda y: y.assign(threshold=.25, opened=y.score > .25),
    lambda y: y.assign(threshold=-.25, opened=1),
    lambda y: y.assign(threshold=np.inf, opened=0),
    lambda y: y.assign(threshold=y.score, opened=0),
    lambda y: y.assign(opened=y.score >= .5),
    lambda y: y.assign(opened=2),
    lambda y: y.assign(score=np.inf, opened=1),
    lambda y: y.assign(score=y.score.astype("float32")),
    lambda y: y.assign(expected=y.expected.astype("float32")),
    lambda y: y.assign(coverage=y.coverage.fillna(0)),
    lambda y: y.assign(miss=y.miss.fillna(0)),
    lambda y: y.assign(miss=y.miss*.5),
    lambda y: y.assign(expected=np.nan),
    lambda y: y.assign(coverage=-y.coverage),
    lambda y: y.assign(expected=2*y.expected),
    lambda y: y.assign(method="other"),
    lambda y: y.assign(category=y.index),
    lambda y: y.drop(columns="arm"),
])
def test_reject_invalid_inputs(change):
    x, y = frames()
    with pytest.raises(ValueError):
        describe(x, change(y))
