import pytest

from fad.metrics import calibrate, summarize


def row(image_id, score, *, label=0, tiny=False, group=None, role="dev", lighting="standard"):
    return {
        "id": image_id, "dataset": "a2", "category": "sheet_metal",
        "group": group or image_id, "role": role, "label": label, "tiny": tiny,
        "lighting": lighting, "width": 25, "height": 20,
        "mask_pixels": (1 if tiny else 2) if label else 0, "score": score,
    }


def calibration(n=19):
    return calibrate([row(f"cal-{i}", i / 100, role="cal") for i in range(n)])


def test_calibration_rank_and_strict_ties():
    assert calibration(18)["threshold"] is None
    assert calibration()["threshold"] == 0.18
    assert calibration(32)["threshold"] == 0.31
    assert calibration(39)["threshold"] == 0.37
    summary = summarize([
        row("normal-tie", 0.18), row("normal-alarm", 0.21, lighting="dark"),
        row("target-tie", 0.18, label=1, tiny=True), row("large", 0.3, label=1),
    ], calibration())
    assert summary["tiny_recall"] == 0
    assert summary["recall"] == 0.5
    assert summary["fpr"] == 0.5
    assert summary["counts"]["threshold_ties"] == 2
    assert summary["counts"]["normal_threshold_ties"] == 1
    assert summary["by_lighting"]["dark"]["fpr"] == 1
    assert summary["by_lighting_group"]["nonstandard"]["fpr"] == 1
    assert summary["roc_recall_at_5pct"] == 0.5
    assert summary["roc_tiny_recall_at_5pct"] == 0


def test_ranking_ties_and_invalid_language():
    rows = [
        dict(row("n1", 0.5), answer=None),
        dict(row("n2", 0.2), answer=0),
        dict(row("p1", 0.5, label=1), answer=1),
        dict(row("p2", 0.1, label=1), answer=None),
    ]
    summary = summarize(rows, calibration(0))
    assert summary["image_auroc"] == 0.375
    assert summary["image_ap"] == 0.5
    assert summary["balanced_accuracy"] == 0.5
    assert summary["invalid_rate"] == 0.5
    assert summary["fpr"] is None
    assert summary["tiny_recall"] is None


def test_groups_follow_max_area_and_mask_validation():
    rows = [
        row("tiny", 0.8, label=1, tiny=True, group="scene"),
        row("large", 0.7, label=1, group="scene"),
        row("normal", 0.1),
    ]
    summary = summarize(rows, calibration())
    assert summary["groups"]["assignments"] == {"scene": "other", "normal": "normal"}
    assert summary["groups"]["tiny_groups"] == 1
    with pytest.raises(ValueError, match="disagrees"):
        summarize([dict(rows[0], mask_pixels=2)], calibration())


def test_duplicate_images_and_calibration_groups_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        summarize([row("a", 0), row("a", 1)], calibration())
    with pytest.raises(ValueError, match="group"):
        calibrate([row("a", 0, role="cal", group="g"), row("b", 1, role="cal", group="g")])
