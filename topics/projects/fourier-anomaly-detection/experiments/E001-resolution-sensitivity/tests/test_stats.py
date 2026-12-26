import json

import numpy as np
import pytest

from fad.stats import aggregate_comparisons, compact, compare, confirm, development_scores, select_development
from test_metrics import calibration, row


def test_pair_by_id_report_discordance_and_deterministic_resamples():
    base = [row("t1", 0.1, label=1, tiny=True, group="g1"),
            row("t2", 0.1, label=1, tiny=True, group="g1", lighting="dark"),
            row("t3", 0.8, label=1, tiny=True, group="g2"),
            row("t4", 0.8, label=1, tiny=True, group="g3"),
            row("n1", 0.05), row("n2", 0.6), row("base-only", 1)]
    score_changes = {"t1": 0.5, "t2": 0.5, "t3": 0.05}
    candidate = [dict(item, score=score_changes.get(item["id"], item["score"]))
                 for item in base[:-1][::-1]] + [row("candidate-only", 0)]
    result = compare(base, candidate, calibration(), calibration())
    assert result["base_only_ids"] == ["base-only"]
    assert result["candidate_only_ids"] == ["candidate-only"]
    assert result["metrics"]["tiny_recall"]["delta"] == 0.25
    assert result["metrics"]["tiny_recall"]["valid_resamples"] == 2000
    assert result["metrics"]["tiny_recall"]["ci"][0] < 0
    tiny = result["changes"]["threshold"]["tiny"]
    assert tiny["wrong_to_right"] == 2
    assert tiny["right_to_wrong"] == 1
    assert tiny["changed_groups"] == 2
    assert tiny["descriptive_only"] is True
    normal = result["changes"]["threshold"]["normal"]
    assert normal["zero_new_error_upper_95"] == pytest.approx(1 - 0.05 ** 0.5)
    rerun = compare(base[::-1], candidate[::-1], calibration(), calibration())
    assert rerun == result
    json.dumps(result, allow_nan=False)
    json.dumps(compact(aggregate_comparisons([result])), allow_nan=False)
    with pytest.raises(ValueError, match="disagree"):
        compare(base, [dict(candidate[0], group="bad")] + candidate[1:],
                calibration(), calibration(), resamples=0)


def test_bootstrap_keeps_light_together_and_reports_invalid_draws():
    base = [row("tiny", 0.1, label=1, tiny=True, group="mixed"),
            row("same-scene", 0.4, label=1, group="mixed", lighting="dark"),
            row("other", 0.6, label=1, group="other"), row("normal", 0.1)]
    candidate = [dict(item, score=0.9) for item in base]
    result = compare(base, candidate, calibration(), calibration(), resamples=200)
    tiny = result["metrics"]["tiny_recall"]
    assert tiny["valid_resamples"] == sum(value is not None for value in tiny["draws"])
    assert 0 < tiny["valid_resamples"] < 200
    assert tiny["ci"] == [1, 1] and tiny["degenerate"]


def test_development_defers_on_incomplete_data_and_keeps_tolerance():
    metrics = {
        "L": {"fpr": 0.12, "pixel_ap": 0.58, "tiny_recall": 0.77, "p50": 1, "rows": 256},
        "M": {"fpr": 0.10, "pixel_ap": 0.60, "tiny_recall": 0.76, "p50": 2, "rows": 576},
        "H": {"fpr": 0.12, "pixel_ap": 0.61, "tiny_recall": 0.79, "p50": 3, "rows": 1296},
    }
    classes = [(dataset, str(i)) for dataset, count in (("a2", 4), ("real", 3)) for i in range(count)]
    class_summaries = {arm: {cls: summary for cls in classes} for arm, summary in metrics.items()}
    result = select_development(development_scores(class_summaries, metrics))
    assert result == {"selected": "L", "status": "selected", "eligible": ["L", "M", "H"],
                      "near_best": ["L", "H"]}
    assert select_development({})["selected"] == "M"
    del class_summaries["L"][classes[0]]
    assert development_scores(class_summaries, metrics) == {}


def confirmation(tiny, ap, fpr, *, tiny_sufficient=True, degenerate=False):
    metrics = {key: {"ci": ci, "delta": float(np.mean(ci)), "degenerate": degenerate, "n": 2}
               for key, ci in (("tiny_recall", tiny), ("pixel_ap", ap), ("fpr", fpr))}
    return {"tiny_sufficient": tiny_sufficient, "equal_dataset": metrics,
            "by_dataset": {"a2": metrics, "real": metrics}}


def test_confirmation_checks_intervals_and_rejects_zero_width_noninferiority():
    base = {
        "H-M": confirmation([0.01, 0.03], [0.01, 0.03], [-0.01, 0.02]),
        "H-U": confirmation([0.01, 0.03], [0.01, 0.03], [-0.02, 0.04]),
        "L-M": confirmation([-0.01, 0.03], [-0.01, 0.03], [-0.01, 0.005]),
    }
    result = confirm("L", base, faster=True)
    assert result["source_detail_upgrade"]["status"] == "supported"
    assert result["low_budget"]["status"] == "supported"
    base["L-M"] = confirmation([0, 0], [0, 0], [0, 0], degenerate=True)
    assert confirm("L", base, faster=True)["low_budget"]["status"] == "unresolved"
    base["H-U"] = confirmation([0.01, 0.03], [0.01, 0.03], [-0.02, 0.04], tiny_sufficient=False)
    assert confirm("L", base)["source_detail_upgrade"]["status"] == "unresolved"


def test_language_confirmation_uses_image_ap():
    lm = confirmation([-0.01, 0.03], [-0.01, 0.03], [-0.01, 0.005])
    scope = lm["equal_dataset"]
    scope["image_ap"] = scope["pixel_ap"]
    scope["pixel_ap"] = {"ci": None}
    assert confirm("L", {"L-M": lm}, faster=True)["low_budget"]["status"] == "unresolved"
    assert confirm("L", {"L-M": lm}, faster=True, ap_metric="image_ap")["low_budget"]["status"] == "supported"
