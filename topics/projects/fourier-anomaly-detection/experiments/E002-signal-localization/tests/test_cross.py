import json

import numpy as np
import pandas as pd
import pytest

from signalops.cross import (
    MODEL_FIELDS,
    REGION_MODEL_FIELDS,
    accepted_parent,
    audit_summary,
    component_coverage,
    join_panels,
    location,
    location_summary,
    normal_joint,
    resolution_transitions,
    roster,
    score_rank_metrics,
    seal_support,
    threshold_readouts,
    tiny_by_model_detection,
    verify_files,
)
from signalops.provenance import sha


def test_location_uses_anonymous_selector_and_component_peak():
    native = np.zeros((10, 10), dtype=np.float32)
    native[1, 0], native[9, 8] = 4.0, 1.0
    labels = np.zeros(native.shape, dtype=np.int32)
    labels[1, 0] = 1
    labels[9, 8] = 2
    counts = np.bincount(labels.ravel())
    fields, regions = location("anonymous", native, labels, counts)
    assert (fields["model_peak_x"], fields["model_peak_y"], fields["model_peak_component"]) == (0, 1, 1)
    assert fields["model_miss"] == 0
    assert regions[0]["model_covered"] == 1 and regions[0]["model_peak_here"]
    assert not regions[1]["model_peak_here"]
    windows = [fields[f"model_{column}"] for column in ("x1", "y1", "x2", "y2", "side")]
    np.testing.assert_array_equal(component_coverage(labels, counts, windows), [r["model_covered"] for r in regions])
    fields, _ = location("anonymous", np.ones_like(native), labels, counts)
    assert fields["model_peak_component"] is None and fields["flat_peak"]


def example():
    roster, signal, raw, model, model_raw, expected = [], [], [], [], [], []
    identities = {"t1": "tiny", "t2": "tiny", "t3": "tiny", "t4": "tiny", "n": "normal"}
    transitions = {"t1": (0, 0), "t2": (1, 0), "t3": (0, 1), "t4": (1, 1), "n": (1, 1)}
    for uid, kind in identities.items():
        for i, arm in enumerate("LM"):
            expected.append(dict(uid=uid, arm=arm, method="Q01", ref="main"))
            identity = dict(uid=uid, arm=arm, db="a2", category="fabric", group=uid, light="standard", kind=kind)
            positive = kind == "tiny"
            roster.append(dict(identity, original_w=10, original_h=10, gt_pixels=2 if positive else 0))
            score, threshold = (0.6, 0.5) if uid != "t1" else (0.5, 0.5)
            covered = (0 if uid in {"t1", "t2"} and arm == "L" else 2) if positive else 0
            model_covered = 2 if uid in {"t2", "t4"} and positive else 0
            row = dict(
                identity, method="Q01", ref="main", area=10, hot=1.0, score=score,
                threshold=threshold, opened=int(score > threshold), x1=0, y1=0, x2=5, y2=5, side=2,
                regions=int(positive), pixels=2 if positive else 0,
                coverage=float(covered >= 1) if positive else np.nan, miss=float(covered == 0) if positive else np.nan,
            )
            signal.append(row)
            model_key = dict(uid=uid, arm=arm, model_scale="M", model_role="ref")
            model_open = transitions[uid][i]
            model_score = 0.8 if model_open else 0.6
            model.append(dict(
                model_key, model_score=model_score, model_threshold=0.7,
                model_opened=model_open, model_margin=model_score - 0.7,
                model_status="success", heatmap="available",
                model_coverage=int(model_covered > 0) if positive else np.nan,
                model_miss=int(model_covered == 0) if positive else np.nan,
            ))
            if positive:
                raw.append(dict(
                    uid=uid, arm=arm, method="Q01", ref="main", area=10, hot=1.0,
                    component=1, covered=covered, pixels=2, ratio=covered/2,
                ))
                model_raw.append(dict(model_key, component=1, pixels=2, model_covered=model_covered, model_peak_here=True))
    return (
        pd.DataFrame(signal), pd.DataFrame(raw), pd.DataFrame(roster), pd.DataFrame(expected),
        pd.DataFrame(model, columns=MODEL_FIELDS), pd.DataFrame(model_raw, columns=REGION_MODEL_FIELDS),
    )


def test_join_keeps_location_detection_transitions_and_normal_gates_separate():
    signal, regions, roster, expected, model, model_raw = example()
    images, regions, audit = seal_support("P2a", signal, regions, roster, expected)
    assert audit.empty
    pairs, spatial = join_panels("P2a", images, regions, model, model_raw, {"fabric": {"refs": {"ref": "r"}}})
    assert len(pairs) == 10 and pairs["joint_success"].all()
    assert len(spatial) == 8
    locations = location_summary(pairs, spatial)
    l = locations.loc[locations["arm"].eq("L")].iloc[0]
    assert l["regions_both"] == l["regions_neither"] == l["regions_signal_only"] == l["regions_model_only"] == 1
    assert l["same_defect_as_peak"] == 2
    normal = normal_joint(pairs)
    assert normal["images_both"].tolist() == [1, 1]
    by_detection = tiny_by_model_detection(pairs)
    assert len(by_detection) == 4
    transitions, counts = resolution_transitions(pairs)
    assert len(transitions) == 4
    assert set(counts["transition"]) == {"new_detection", "reverse_miss", "both_detected", "both_missed"}
    assert all(counts["groups"] == 1)
    assert all(audit_summary(pairs)["jointly_successful"] == 5)
    assert threshold_readouts(pairs)["signal_missing_threshold"].sum() == 0


def test_duplicates_conflicts_and_nas_stay_out_of_paired_denominators():
    signal, regions, roster, expected, model, model_raw = example()
    signal = pd.concat([signal, signal.iloc[[2]]], ignore_index=True)
    signal.loc[0, "db"] = "real"
    images, regions, audit = seal_support("P2a", signal, regions, roster, expected)
    assert set(audit["issue"]) == {"e002_identity_or_score_conflict", "duplicate_e002_image"}
    model.loc[model["uid"].eq("t3") & model["arm"].eq("L"), "heatmap"] = "missing_heatmap"
    pairs, spatial = join_panels("P2a", images, regions, model, model_raw, {"fabric": {"refs": {"ref": "r"}}})
    keys = audit_summary(pairs).set_index("arm")
    assert keys.at["L", "jointly_successful"] == 3
    assert keys.at["L", "model_only"] == 2
    assert keys.at["L", "model_missing_heatmap"] == 1
    assert len(spatial.loc[spatial["arm"].eq("L")]) == 1


def test_component_mismatch_isolated_without_dropping_other_rows():
    signal, regions, roster, expected, model, model_raw = example()
    model_raw.loc[model_raw["uid"].eq("t4") & model_raw["arm"].eq("L"), "pixels"] = 3
    images, regions, _ = seal_support("P2a", signal, regions, roster, expected)
    pairs, spatial = join_panels("P2a", images, regions, model, model_raw, {"fabric": {"refs": {"ref": "r"}}})
    affected = pairs.loc[pairs["uid"].eq("t4") & pairs["arm"].eq("L")].iloc[0]
    assert affected["model_status"] == "component_identity_conflict"
    assert not affected["joint_success"] and not affected["spatial_success"]
    assert len(spatial) == 7


def test_reference_matching_for_normal_gating_and_matched_scales():
    signal, regions, roster, expected, model, model_raw = example()
    for frame in (signal, regions, expected):
        frame["method"] = "R01"
    alt = signal.loc[signal["arm"].eq("L")].assign(ref="M")
    signal = pd.concat([signal, alt])
    expected = pd.concat([expected, alt[list(expected)]])
    regions = pd.concat([regions, regions.loc[regions["arm"].eq("L")].assign(ref="M")])
    wrong = model.loc[model["arm"].eq("L")].assign(model_scale="L", model_ref_uid="other")
    model["model_ref_uid"] = "correct"
    model = pd.concat([model, wrong])
    images, regions, _ = seal_support("P2b", signal, regions, roster, expected)
    pairs, _ = join_panels("P2b", images, regions, model, model_raw, {
        "fabric": {"refs": {"ref": "correct"}},
    })
    fixed = pairs.loc[pairs["comparison"].eq("fixed_reference_M_both")]
    assert len(fixed) == 10 and fixed["joint_success"].all() and fixed["signal_scale"].eq("M").all()
    wrong = pairs.loc[pairs["comparison"].eq("matched_scale") & pairs["arm"].eq("L")]
    assert wrong["model_status"].eq("reference_identity_conflict").all()


def test_rank_metrics_with_ties_and_missing_classes():
    assert score_rank_metrics([0, 0], [False, True]) == (0.5, 0.5)
    assert score_rank_metrics([0, 1], [False, True]) == (1.0, 1.0)
    assert score_rank_metrics([0, 1], [True, True]) == (None, None)


def test_parent_receipt_validates_hashes_and_rejects_unaccepted_attempt(tmp_path):
    stage = tmp_path / "P2a"
    quality = stage / "quality-vision"
    attempt = quality / "fresh"
    score = stage / "scored"
    attempt.mkdir(parents=True)
    score.mkdir()
    evidence = score / "summary.json"
    evidence.write_text("{}")
    raw = attempt / "grid.npz"
    raw.write_bytes(b"grid")
    ledger = quality / "passed.json"
    ledger.write_text(json.dumps({"attempt": attempt.name, "files": {"grid.npz": sha(raw)}}))
    versions = {"protocol_sha256": "protocol", "source_sha256": "source"}
    assert accepted_parent(tmp_path, "P2a", versions) is None
    receipt = stage / "accepted.json"
    receipt.write_text(json.dumps({
        "scores": score.name, "status": "passed", "stage": "P2a",
        "protocol_sha": "protocol", "source_sha": "source", "files": {"summary.json": sha(evidence)},
        "ledgers": {"quality-vision": sha(ledger)},
    }))
    _, _, missing, trace = accepted_parent(tmp_path, "P2a", versions)
    assert not missing and trace["attempt"] == attempt.name
    raw.unlink()
    _, _, missing, _ = accepted_parent(tmp_path, "P2a", versions)
    assert missing[raw] == "missing_heatmap"
    raw.write_text("different")
    _, _, missing, _ = accepted_parent(tmp_path, "P2a", versions)
    assert missing[raw] == "grid_hash_conflict"
    with pytest.raises(ValueError, match="fingerprint"):
        verify_files(attempt, {"grid.npz": "wrong"})
    evidence.write_text("altered")
    with pytest.raises(ValueError, match="fingerprint"):
        accepted_parent(tmp_path, "P2a", versions)



def test_view_and_stage_stratum_follow_e002_scored_roster():
    rows = {
        "small": dict(label=1, tiny=True),
        "large": dict(label=1, tiny=False),
    }
    for name, row in rows.items():
        row.update(
            dataset="real", camera="C1", lighting="standard", category="bottle_cap",
            group="same-object", role="dev", width=1024, height=1024,
            mask_pixels=1 if name == "small" else 10240,
            mask_sha256="mask", file_sha256="bytes", rgb_sha256="pixels",
            group_stratum="other_anomaly",
        )
    cfg = {"bottle_cap": {"queries": list(rows), "db": "real"}}
    pixels = {
        uid: {"shapes": {arm: {"rgb": "pixels", "width": 1024, "height": 1024} for arm in "LMHN"}}
        for uid in rows
    }
    result = roster(rows, cfg, pixels)
    assert set(result["light"]) == set(result["view"]) == {"C1"}
    assert set(result["source_lighting"]) == {"standard"}
    assert set(result["kind"]) == {"tiny", "other"}
    assert set(result["stratum"]) == {"other"}


def test_numeric_object_columns_and_missing_thresholds_remain_representable():
    signal, regions, identity, expected, model, model_raw = example()
    for frame, columns in (
        (signal, ("score", "threshold", "opened", "coverage", "pixels")),
        (regions, ("component", "pixels", "covered")),
        (model, ("model_score", "model_threshold", "model_opened", "model_margin")),
    ):
        for column in columns:
            frame[column] = frame[column].astype(object)
    signal.loc[0, ["threshold", "opened"]] = None
    model.loc[0, ["model_threshold", "model_opened", "model_margin"]] = None
    images, regions, audit = seal_support("P2a", signal, regions, identity, expected)
    assert audit.empty
    pairs, _ = join_panels("P2a", images, regions, model, model_raw, {"fabric": {"refs": {"ref": "r"}}})
    missing = pairs.loc[pairs["uid"].eq("t1") & pairs["arm"].eq("L")].iloc[0]
    assert missing["joint_success"] and not missing["paired_gate"]
    assert np.isnan(missing["model_margin"]) and np.isnan(missing["signal_margin"])


def test_scored_directory_requires_matching_seal_and_emits_full_receipt(tmp_path, monkeypatch):
    from signalops import cross
    from signalops.provenance import digest

    signal, regions, _, _, model, model_raw = example()
    monkeypatch.setattr(cross, "ROOT", tmp_path)
    meta = tmp_path / "meta"
    scored = tmp_path / "scored"
    out = tmp_path / "cross"
    meta.mkdir()
    scored.mkdir()
    inputs = {"bound": "fake E002 preflight"}
    (meta / "inputs.json").write_text(json.dumps(inputs))
    signal.to_pickle(scored / "images.pkl")
    regions.to_pickle(scored / "regions.pkl")
    score = {
        "stage": "P2a", "inputs": digest(inputs), "files": {
            "images.pkl": sha(scored / "images.pkl"), "regions.pkl": sha(scored / "regions.pkl"),
        },
    }
    (scored / "score.json").write_text(json.dumps(score))
    ids = {}
    pixels = {}
    for row in signal.drop_duplicates("uid").itertuples(index=False):
        ids[row.uid] = dict(
            dataset="a2", category="fabric", label=int(row.kind != "normal"), tiny=row.kind == "tiny",
            group=row.group, lighting="standard", role="dev", width=10, height=10, mask_pixels=row.pixels,
            mask_sha256="mask", file_sha256="bytes", rgb_sha256="rgb",
        )
        pixels[row.uid] = {"shapes": {arm: {"rgb": "rgb", "width": 10, "height": 10} for arm in "LMHN"}}
    stage_inputs = {"fabric": {"db": "a2", "queries": list(ids), "refs": {"ref": "support"}}}

    def precompute(stage, current):
        assert current == inputs and stage == "P2a"
        receipt = {"versions": {"manifest": "pinned-manifest"}, "issues": []}
        return model, model_raw, receipt, ids, stage_inputs, pixels

    monkeypatch.setattr(cross, "precompute", precompute)
    result = cross.run("P2a", scored, out)
    assert result["status"] == "passed" and result["joint_success"] == 10
    assert result["region_pairs"] == 8 and result["dataset_manifest"] == "pinned-manifest"
    assert result["e002_issues"] == {}
    assert result["files"]["images.pkl"] == sha(out / "images.pkl")
    (scored / "regions.pkl").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="fingerprint"):
        cross.run("P2a", scored, out)
