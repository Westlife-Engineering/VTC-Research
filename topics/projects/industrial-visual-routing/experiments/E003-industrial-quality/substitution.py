"""After unblinding, tabulate attainable and shared errors among existing decisions.

No classifier selection, operating point or score modifications. Per-image counts
must reproduce the independently released within-host joint distribution.
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from analysis_core import derived, verified_file, slices
from consistency import CORE, DEF_GROUPS, TXT_GROUPS
from shared.statistics_utils import write, read, ci, weights, ratio, REPLICATES
from shared.evidence import IND, atomic, parentruns


def panel(arms, samples, scale, ocr):
    dense = None
    total = np.zeros(len(samples), dtype=int)
    complete = np.zeros(len(samples), dtype=bool)
    any_hit = complete.copy()
    boundary = complete.copy()
    for a in ["D", *CORE]:
        rows = arms[a]
        assert all(r["scale"] == scale and r["split"] == "test" for r in rows)
        if not ocr:
            assert all(
                r["alarm"] == (r["s"] > r["threshold"]) and r["ok"] == (r["alarm"] == r["gold"])
                for r in rows
            )
            boundary |= np.array([r["s"] == r["threshold"] for r in rows])
        success = np.array([bool(r["ok"]) if r["gold"] is not None else False for r in rows])
        if a == "D":
            dense = success
            continue
        total += success
        for i, r in enumerate(rows):
            s = samples[i]
            if "target" in s:
                assert (
                    0 <= r["hits"] <= r["target_cells"] == len(s["target"][0]) and r["target_cells"] > 0
                )
                complete[i] |= r["hits"] == r["target_cells"]
                any_hit[i] |= r["hits"] > 0
    assert len(CORE) == 8 and not (complete & ~any_hit).any()
    return dict(dense=dense, count=total, full=complete, any_hit=any_hit, tied=boundary)


def compute(d, runs, ledger, rows):
    ocr = d == "TRODO"
    panels = {}
    for scale, run in runs.items():
        ss, a = derived(run, d)
        # derived() looks up by id; validate the ordering and the corresponding labels across hosts.
        signature = [(r["id"], r["group_id"], r["category"], r["gold"]) for r in ss]
        if not panels:
            expected, samples = signature, ss
        assert signature == expected and len(set(x[0] for x in signature)) == len(ss)
        panels[scale] = panel(a, ss, scale, ocr)
        del a
    w = weights(samples)
    masks = slices(samples)
    for scale, data in panels.items():
        other = panels["3B" if scale == "7B" else "7B"]
        dense, count = data["dense"], data["count"]
        shared = ~dense & (count == 0)
        switches = ~dense & (count > 0)
        for name in TXT_GROUPS if ocr else DEF_GROUPS:
            m = masks[name]
            if not m.any():
                continue
            for k in range(9):
                ref = ledger.pop((d, scale, name, k))
                agree = m & (count == k)
                assert int(ref["n"]) == m.sum()
                assert int(ref["dense_correct"]) == (agree & dense).sum()
                assert int(ref["dense_wrong"]) == (agree & ~dense).sum()
                assert ref["arms"].split() == CORE
            targets = ocr or not (m & masks["normal"]).any()
            if not ocr:
                assert (m & masks["positive" if targets else "normal"]).sum() == m.sum()
            conditions = {
                "slice": (
                    m,
                    {
                        "dense_wrong": ~dense,
                        "dense_only_right": dense & (count == 0),
                        "route_only_all_wrong": count == 0,
                        "jointly_wrong": shared,
                        "can_repair_dense": switches,
                        "other_host_jointly_wrong_too": shared
                        & ~other["dense"]
                        & (other["count"] == 0),
                    },
                ),
                "dense_wrong": (
                    m & ~dense,
                    {"route_correct": count > 0, "only_one_correct": count == 1},
                ),
                "jointly_wrong": (
                    m & shared,
                    {
                        "other_host_dense_correct": other["dense"],
                        "other_host_any_correct": other["dense"] | (other["count"] > 0),
                    },
                ),
            }
            if not ocr:
                alarm = ((count > 0) | dense) if targets else ((count < 8) | ~dense)
                base_alarm = dense if targets else ~dense
                conditions["slice"][1].update(
                    dense_alarm=base_alarm, union_alarm=alarm, union_added=alarm & ~base_alarm
                )
                if targets:
                    assert np.array_equal((alarm & ~base_alarm)[m], switches[m])
                    conditions["jointly_wrong"][1].update(any_exact_tie=data["tied"])
            if targets:
                conditions["jointly_wrong"][1].update(
                    any_complete=data["full"], no_route_hit=~data["any_hit"]
                )
            for base, (eligible, events) in conditions.items():
                events_with_denominator = np.column_stack(
                    [eligible, *(eligible & event for event in events.values())]
                )
                counts = w @ events_with_denominator.astype(float)
                observed = counts[0].astype(int)
                assert np.array_equal(observed, events_with_denominator.sum(axis=0))
                for j, event in enumerate(events, 1):
                    rows.append(
                        dict(
                            source=d,
                            scale=scale,
                            slice=name,
                            n=int(m.sum()),
                            base=base,
                            condition_n=int(observed[0]),
                            event=event,
                            images=int(observed[j]),
                            **ci(ratio(counts[:, j], counts[:, 0])),
                        )
                    )


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    r7, r3, control = parentruns()
    checks = read(verified_file(control, "common_errors.csv"))
    ledger = {(r["source"], r["scale"], r["slice"], int(r["correct_arms"])): r for r in checks}
    assert len(ledger) == len(checks)
    rows = []
    for d in IND:
        compute(d, {"7B": r7, "3B": r3}, ledger, rows)
    assert not ledger
    assert len({(r["scale"], r["source"], r["slice"], r["base"], r["event"]) for r in rows}) == len(
        rows
    )
    write(dest / "substitution.csv", rows)
    atomic(
        dest / "summary.json",
        dict(
            seed=42,
            reps=REPLICATES,
            exploratory=True,
            reference_rows=len(checks),
            tables=dict(substitution=len(rows)),
        ),
    )
