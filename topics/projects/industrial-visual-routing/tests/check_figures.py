"""Temporary fixtures strictly for plotting and stability checks. Deleted after use."""

import tempfile
from unittest.mock import patch
from pathlib import Path
from shared.specs import *
import quality_figures as q
import timing_figures as t
from fronts import on_front


def fixtures(dest):
    gap = {"low": -0.032, "value": -0.011, "high": 0.01, "primary": "1"}
    labels = t.labels("7B")
    data = [
        dict(
            arm=l,
            reference="D",
            slice=s,
            ok=30,
            n=100,
            coverage=0.42,
            gain=5,
            loss=5,
            n_right=30,
            n_wrong=70,
            both_wrong=65,
            both_right=25,
            gain_rate=0.1,
            loss_rate=0.1,
        )
        for l in labels
        for s in ("verified", "positive")
    ]
    diffs = {p: gap for p in [*q.IDEAS, *[(l, "D") for l in labels]]}
    scores = {
        l: dict(arm=l, fpr=0.05, recall=0.12, auroc=0.55, dense_fpr=0.04, dense_recall=0.09)
        for l in labels
    }
    problem = [
        dict(
            arm=l,
            slice=s,
            scale="7B",
            n=100,
            exact=6,
            empty=1,
            limit=3,
            format=20,
            wrong_digits=60,
            number_equal=6,
            point_only=4,
        )
        for l in labels
        for s in ("analog", "digital", "point")
    ]
    with (
        patch.object(q, "data", return_value=data),
        patch.object(q, "arm_gap", return_value=diffs),
        patch.object(q, "score_labels", return_value=scores),
    ):
        q.paired(dest / "host.png", None, None)
        q.primary_changes(dest / "delta.png", None)
        q.transfer_panel(dest / "cover.png", None)
        q.operating(dest / "alarm.png", None)
    with (
        patch.object(q, "verified_file", return_value="none"),
        patch.object(q, "read", return_value=problem),
    ):
        q.display_errors(dest / "display.png", None)
    data = []
    fixed = {"7B": [], "3B": []}
    stages = []
    for s in ("7B", "3B"):
        for i, l in enumerate(t.labels(s)):
            for group in ("reading", "defect"):
                if l != "D":
                    for n in (1, 16, 64):
                        fixed[s].append(
                            dict(
                                scale=s,
                                task=group,
                                fixed=n,
                                arm=l,
                                e2e_ratio=0.85,
                                scope="pooled",
                                ids="1",
                                requests_per_arm="200",
                            )
                        )
                    stages.append(
                        dict(
                            scale=s,
                            task=group,
                            arm=l,
                            prefill_projection_saved=23,
                            routing=14,
                            prefill_net_saved=9,
                            scope="pooled",
                            clock="wall",
                        )
                    )
            for d in q.SOURCES:
                entry = dict(
                    scale=s, task=group, arm=l, scope="pooled", source=d, score=0.6 + i * 0.001
                )
                for k in t.METRIC:
                    entry[k] = 1.0 - i * 0.001
                    entry["efficient_" + k] = "1" if i == 3 else "0"
                data.append(entry)
        for k in t.METRIC:
            t.fronts(dest, data, s, k)
    with (
        patch.object(t, "verified_file", side_effect=lambda r, f: r),
        patch.object(t, "read", side_effect=lambda r: fixed[r] if r in fixed else stages),
    ):
        t.subplots(dest, "stages")
        t.length_panel(dest, list(fixed))
    assert len(list(dest.glob("*.png"))) == 15
    same = [
        dict(arm=l, score=z, ttft=k)
        for l, z, k in [("a", 1, 1), ("b", 1, 1), ("c", 2, 2), ("d", 0.5, 2)]
    ]
    assert [on_front(x, same, ["ttft"]) for x in same] == [[], [], [], ["a", "b", "c"]]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="fixture-", dir=R / "tmp") as root:
        fixtures(Path(root))
        print("PASS 15 temporary layout checks and Pareto tie handling")
