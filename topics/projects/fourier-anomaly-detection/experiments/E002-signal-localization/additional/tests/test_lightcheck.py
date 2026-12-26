"""Synthetic checks of the independent J light audit. No experiment files are read."""
from fractions import Fraction as F

import numpy as np
import pandas as pd
import pytest

from additional import lightcheck as lc


def _synthetic():
    """One matched light per class. All rows tied except one controlled reversal."""
    images, lights, gates = [], [], []
    for arm in "LMHN":
        for method, control in lc._PAIRS:
            gates.append(dict(arm=arm, method=method, control=control,
                              light_comparisons=1 if method == "PhiDLocRaw" else 2,
                              rank_reversals=int(method == "PhiD" or
                                                 (arm, method, control) == lc._CORRECTION)))
        for category, n, t in [("fabric", 5, 5), ("rice", 5, 5), ("sheet_metal", 4, 5), ("vial", 5, 1)]:
            for method in lc._METHODS:
                for view, other in [("standard", "shift_1"), ("shift_1", "standard")]:
                    flip = category == "fabric" and method in ("PhiD", "PhiDLocRaw", "PhiDLocQ19")
                    first = view == "standard"
                    rank = float(first) if flip else .5
                    c = 0. if category == "rice" and method == "PhiDLocRaw" else .5
                    meta = dict(arm=arm, db="a2", category=category, method=method, light=view)
                    for kind, count in (("normal", n), ("tiny", t)):
                        for i in range(count):
                            group = f"fixture/{category}/{kind}/{i}"
                            tiny = kind == "tiny"
                            images.append(dict(**meta, group=group, kind=kind, uid=group+"/"+view,
                                               regions=2 if tiny else 0, coverage=c if tiny else np.nan,
                                               score=.25+rank/2 if tiny else .5, area=10, hot=1, ref="main"))
                    allow = min(n, t) >= 5
                    row = dict(**meta, scope="paired", paired_light=other,
                               normal_groups=n, tiny_groups=t, covered_groups=t if c else 0,
                               uncovered_groups=0 if c else t, status="descriptive" if allow else "low_support")
                    if allow:
                        row.update(rank=rank, coverage=c, joint=c*rank, covered_fraction=float(c > 0),
                                   coverage_rank=rank if c else np.nan, rank_min=rank, rank_max=rank,
                                   coverage_min=c, coverage_max=c, group_rank_min=rank, group_rank_max=rank)
                        for end in ("", "_min", "_max"):
                            row[("covered" if c else "uncovered")+"_rank"+end] = rank
                        if not first:
                            change = -float(flip)
                            row.update(rank_delta=change, coverage_delta=0., rank_delta_min=change,
                                       rank_delta_max=change, coverage_rank_delta=change if c else np.nan)
                    lights.append(row)
    return tuple(pd.DataFrame(data).sample(frac=1., random_state=42) for data in (images, lights, gates))


def test_report_only_replaces_the_frozen_auxiliary_count_no_private_columns():
    inputs = _synthetic()
    original = [frame.copy(deep=True) for frame in inputs]
    result = lc.report(*inputs)
    assert list(result) == ["gates_corrected", "lights_verified", "composition"]
    assert all(not (lc.FORBIDDEN & set(frame)) for frame in result.values())
    for frame, saved in zip(inputs, original):
        pd.testing.assert_frame_equal(frame, saved, check_exact=True)
    expected = original[-1]
    changed = (expected.arm == "L") & (expected.method == "PhiMeanTop") & (expected.control == "PhiNegTop")
    expected.loc[changed, "rank_reversals"] = 0
    pd.testing.assert_frame_equal(expected, result["gates_corrected"], check_exact=True)
    verified = result["lights_verified"]
    assert len(verified) == 4 * 12 * 4
    weak = verified[verified.status == "low_support"]
    assert len(weak) == 4 * 12 * 2
    assert weak[["standard_delta", "other_delta", "reversal", "standard_method_rank"]].isna().all().all()
    zero = verified[verified.status == "zero_coverage"]
    assert len(zero) == 4 and not zero.eligible.any() and zero.reversal.isna().all()
    comp = result["composition"].query("category=='fabric'")
    assert len(comp) == 4 and comp.reversal.all()
    assert comp.standard_delta.eq(.5).all() and comp.other_delta.eq(-.5).all()
    assert comp.fixed_standard_reversal.all() and comp.fixed_other_reversal.all()
    assert comp.shared_covered_ge5.all()


def test_exact_tie_is_not_a_reversal_and_ties_receive_half_credit():
    # The two standard-light sums are 20/33. A floating product of the
    # deltas used to count the tiny rounding residue as a sign change.
    normal = {i: (i, None) for i in range(11)}
    def cell(wins):
        tiny = {i: (win-.5, F(1)) for i, win in enumerate(wins)}
        tiny.update({i: (4, F(0)) for i in range(3, 14)})
        return lc._cell(normal, tiny, range(11), range(14))

    pair = {"PhiMeanTop": (cell([4, 8, 8]), cell([5, 6, 8])),
            "PhiNegTop": (cell([5, 8, 7]), cell([4, 6, 7]))}
    assert pair["PhiMeanTop"][0].r[-1] == F(9, 22)
    result = lc._comparison({}, "PhiMeanTop", "PhiNegTop", pair)
    assert result["eligible"] and not result["covered_ge5"]
    assert result["standard_method_rank"] == result["standard_control_rank"] == 20/33
    assert result["standard_delta"] == 0 and result["other_delta"] == 2/33
    assert not result["reversal"]


def test_coverage_exchange_can_explain_an_apparent_light_reversal():
    c0, c1 = tuple(map(F, [1, 1, 1, 0, 0])), tuple(map(F, [1, 0, 0, 1, 1]))
    ref = (F(1, 2),) * 5
    data = {"PhiD": (lc._Cell(7, c0, c0), lc._Cell(7, c1, c0)),
            "Q11": (lc._Cell(7, c0, ref), lc._Cell(7, c1, ref))}
    row = lc._composition({}, data)
    assert row["shared_covered_groups"] == 1 and not row["shared_covered_ge5"]
    assert row["standard_delta"] == row["standard_C_other_R"] == .5
    assert row["other_delta"] == row["other_C_standard_R"] == -1/6
    assert row["reversal"] and not row["fixed_standard_reversal"] and not row["fixed_other_reversal"]


def test_groups_seen_in_only_one_light_have_no_vote():
    images, lights, gates = _synthetic()
    baseline = lc.report(images, lights, gates)
    extra = images[(images.category == "fabric") & (images.light == "standard")].copy()
    extra["group"] += "/unmatched"
    extra["uid"] += "/unmatched"
    extra["score"] = 0.
    updated = lc.report(pd.concat([images, extra], ignore_index=True), lights, gates)
    for field in baseline:
        pd.testing.assert_frame_equal(baseline[field], updated[field], check_exact=True)


def test_disjoint_normal_support_is_counts_only():
    images, lights, gates = _synthetic()
    disjoint = (images.category == "sheet_metal") & (images.kind == "normal") & (images.light == "shift_1")
    images.loc[disjoint, "group"] += "/new"
    lights.loc[lights.category == "sheet_metal", ["normal_groups", "status"]] = [0, "missing_support"]
    composition = lc.report(images, lights, gates)["composition"]
    rows = composition[composition.category == "sheet_metal"]
    assert rows.normal_groups.eq(0).all() and not rows.eligible.any()
    assert rows[["standard_delta", "other_delta", "reversal"]].isna().all().all()


@pytest.mark.parametrize("field", ["coverage", "rank", "rank_delta", "rank_reversals", "light_comparisons"])
def test_unexpected_discrepancies_stop_before_correcting(field):
    images, lights, gates = _synthetic()
    if field == "coverage":
        images.loc[images.kind.eq("tiny"), "coverage"] = .3
    elif field in ("rank_reversals", "light_comparisons"):
        gates.loc[gates.method.eq("PhiD"), field] = 0
    else:
        lights.loc[lights[field].notna(), field] += 1e-5
    with pytest.raises(ValueError):
        lc.report(images, lights, gates)
