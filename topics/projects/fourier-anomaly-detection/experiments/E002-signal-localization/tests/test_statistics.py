import json

import numpy as np
import pandas as pd
import pytest

from signalops.statistics import (
    ARMS,
    BOOTSTRAP_DRAWS,
    diagnostic_auc,
    false_open_groups,
    paired_metric,
    run,
)


def synthetic_roster():
    rows = []
    for db, category_count in (("a2", 3), ("real", 2)):
        for category_index in range(category_count):
            category = f"class{category_index}"
            for kind in ("tiny", "normal", "other"):
                for group_index in range(5):
                    group = f"{db}-{category}-{kind}-{group_index}"
                    image_count = 4 if kind == "tiny" and group_index == 0 else 1
                    for image_index in range(image_count):
                        rows.append({
                            "uid": f"{group}-{image_index}", "db": db, "category": category,
                            "group": group, "kind": kind, "stratum": kind, "light": f"light{image_index}",
                            "regions": 0 if kind == "normal" else 20, "pixels": 0 if kind == "normal" else 25,
                        })
    return pd.DataFrame(rows).set_index("uid").sort_index()


def test_image_group_class_and_db_weights_are_distinct():
    roster = synthetic_roster()
    tiny = roster["kind"].eq("tiny")
    candidate = pd.Series(0., index=roster.index)
    candidate.loc[roster["group"].eq("a2-class0-tiny-0")] = 1.
    opponent = pd.Series(0., index=roster.index)
    summary, _ = paired_metric(roster, candidate, opponent, tiny)
    assert summary["delta"] == pytest.approx(1 / 5 / 3 / 2)
    assert summary["image_increased"] == 4
    assert summary["group_increased"] == 1
    assert summary["status"] == "too-few-change-groups"
    assert summary["bootstrap_valid"] == BOOTSTRAP_DRAWS
    assert np.isnan(summary["ci_low"])


def test_bootstrap_and_support_missing_pairs_with_multiplicity():
    roster = synthetic_roster()
    tiny = roster["kind"].eq("tiny")
    candidate = pd.Series(.9, index=roster.index)
    candidate.loc[roster["group"].str.endswith("-0")] = .5
    opponent = pd.Series(.25, index=roster.index)
    summary, _ = paired_metric(roster, candidate, opponent, tiny, 8)
    assert summary["status"] == "eligible"
    assert summary["bootstrap_valid"] == BOOTSTRAP_DRAWS
    assert 0 < summary["simultaneous_low"] <= summary["ci_low"] < summary["delta"]
    assert summary["delta"] < summary["ci_high"] <= summary["simultaneous_high"]
    candidate.loc[tiny.idxmax()] = np.nan
    incomplete, _ = paired_metric(roster, candidate, opponent, tiny, 8)
    assert incomplete["status"] == "missing-pairs"
    assert incomplete["expected_images"] == incomplete["paired_images"] + 1
    assert np.isnan(incomplete["simultaneous_low"])
    degenerate, _ = paired_metric(roster, .5 + opponent, opponent, tiny, 8)
    assert degenerate["change_groups"] >= 5
    assert degenerate["status"] == "degenerate-bootstrap"
    assert np.isnan(degenerate["simultaneous_low"])


def test_weak_classes_can_reverse_and_auc_ties_count_half():
    roster = synthetic_roster()
    is_weak = roster["group"].str.startswith("a2-class0-tiny-")
    tiny = roster["kind"].eq("tiny") & (~is_weak | roster["group"].str.endswith("-0"))
    candidate = pd.Series(.4, index=roster.index).mask(is_weak, 1.)
    opponent = pd.Series(.5, index=roster.index).mask(is_weak, .3)
    summary, weak = paired_metric(roster, candidate, opponent, tiny)
    assert summary["delta"] > 0
    assert summary["unstable"]
    assert weak == [{"db": "a2", "category": "class0", "paired_groups": 1,
                     "full_delta": pytest.approx((-.1 + (.7 - .1 - .1) / 3) / 2),
                     "without_class_delta": pytest.approx(-.1), "reversal": True}]
    auc, p, n = diagnostic_auc(pd.Series([1., 2., 2., 3., np.nan]), pd.Series([False, True, False, True, True]))
    assert (auc, p, n) == (.875, 2, 2)


def test_false_open_bound_counts_independent_normal_groups():
    roster = synthetic_roster()
    opened = pd.Series(0., index=roster.index)
    eligible = roster["kind"].eq("normal")
    rows = false_open_groups(roster, opened, opened, eligible)
    assert rows[0]["independent_normal_groups_paired"] == 5
    assert rows[0]["zero_new_group_upper_95"] == pytest.approx(1 - .05 ** .2)
    changed = opened.copy()
    changed.loc[eligible.idxmax()] = 1
    rows = false_open_groups(roster, changed, opened, eligible)
    assert rows[0]["groups_with_new_false_open"] == 1
    assert np.isnan(rows[0]["zero_new_group_upper_95"])


def write_inputs(path, roster, *, confirm=False):
    path.mkdir(parents=True)
    roster.to_csv(path / "roster.csv")
    bundle = []
    methods = {"Q01": .4, "Q03": .4, "Q04": .3, "Q08": .8, "Q09": .65, "R01": .4,
               "R02": .45, "R04": .7, "R05": .6, "Q08_b1": .5}
    if confirm:
        methods["Q09"] = .95
    for arm in ARMS:
        for method, expected in methods.items():
            frame = roster.reset_index().assign(arm=arm, method=method, ref="main", area=10, hot=1.)
            defect = frame["kind"].ne("normal")
            special = frame["group"].str.endswith("-0")
            frame["coverage"] = (expected - .1 * special * (expected > .6)).where(defect)
            frame["miss"] = special.astype(float).where(defect)
            frame["region_miss"] = frame["miss"]
            frame["weighted"] = frame["coverage"]
            frame["first"] = frame["coverage"] * .5
            frame["actual"] = .099
            frame["score"] = defect.astype(float)
            frame["threshold"] = .5
            frame["opened"] = defect.astype(float)
            frame["empty"] = 0
            bundle.append(frame)
    pd.concat(bundle).to_pickle(path / "images.pkl")
    pd.DataFrame(columns=["db", "category", "arm", "method", "ref", "ap"]).to_csv(path / "pixel.csv", index=False)
    timing = []
    for arm in ARMS:
        for method, ms in (("Q01", 3), ("Q03", 2)):
            uid = roster.index[0]
            db, category = roster.loc[uid, ["db", "category"]]
            timing.extend([{"arm": arm, "method": method, "ref": "main", "uid": uid, "db": db, "category": category,
                            "ms": ms, "peak_bytes": 1024, "platform": "synthetic"}] * 4)
    pd.DataFrame(timing).to_csv(path / "timing.csv", index=False)
    (path / "catalog.json").write_text(json.dumps({
        "base": [method for method in methods if "_" not in method], "mech": {"Q08": ["Q08_b1"]}, "param": {}, "aux": {},
    }), encoding="utf-8")


def test_stage_lock_and_p3_never_rerank(tmp_path):
    development = tmp_path / "development"
    development_out = tmp_path / "development_out"
    write_inputs(development, synthetic_roster())
    run("P2b", development, development_out)
    lock_path = development_out / "candidate-lock.json"
    lock = json.loads(lock_path.read_text())
    assert lock["m"] == 8
    assert {(entry["candidate"], entry["opponent"]) for entry in lock["comparisons"]} == {("Q08", "Q03"), ("R04", "R02")}
    lock["confirmation_independence"] = True
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    confirmation = tmp_path / "confirmation"
    confirmation_out = tmp_path / "confirmation_out"
    roster = synthetic_roster()
    roster.index = "heldout-" + roster.index
    roster["group"] = "heldout-" + roster["group"]
    write_inputs(confirmation, roster, confirm=True)
    run("P3", confirmation, confirmation_out, lock_path)
    main = pd.read_csv(confirmation_out / "main_comparisons.csv")
    assert set(main["candidate"]) == {"Q08", "R04"}
    assert main["confirmation"].eq("confirmed").all()
    assert main["gate_result"].eq("recommended").all()
    assert not (confirmation_out / "rankings.csv").exists()
