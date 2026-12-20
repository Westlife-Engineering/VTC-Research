"""Score the alternate SDPA implementation, with per-pair Full and identical questions."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import argparse

import numpy as np

from .agreement import differences, local_values
from .endpoints import assemble, bootstrap, question_metadata, transitions
from .estimates import csv_write
from .spec import read
from .tables import admit, aggregate, check_selection, design, first_completed, pair_rows


def compare_inputs(rows, control):
    for r, b in zip(rows, control, strict=True):
        assert r["id"] == b["id"] and r["arm"] == b["arm"]
        assert r["projection"] == b["projection"] == "last"
    diff = differences(rows, control)
    assert not any(diff[k] for k in ("input_hash","visual_hash","position_hash","selected_sha"))
    return diff


def switches(images, meta, hits, comparisons):
    raw = assemble(images, meta, hits)
    totals = bootstrap(images, raw)
    out = []
    for ref, target, question in comparisons:
        delta, lo, hi, n = totals.delta(ref, target, -1)
        all_d, all_lo, all_hi, all_n = totals.delta(ref, target, 0, True)
        out.append(dict(comparison=question, **transitions(hits[:,ref],hits[:,target]),
                        ref_pct=totals.macro[-1,ref], cand_pct=totals.macro[-1,target],
                        delta_pp=delta, lo_pp=lo, hi_pp=hi, draws=n,
                        joint_ref_pct=totals.pooled[0,ref], joint_cand_pct=totals.pooled[0,target],
                        joint_delta=all_d, joint_lo=all_lo, joint_hi=all_hi, joint_draws=all_n))
    return out


def analyze(qa, out):
    explicit, _ = admit(["primary"])
    implicit, health = admit(["implicit"])
    assert set(explicit) == set(implicit) and len(implicit) == 10
    join = read(qa/"timed-join.json")
    linked = {(r["arm"],r["id"]):r for r in join if r["projection"] == "last"}
    assert len(linked) == 736*11
    images, _ = design("public")
    pop = SimpleNamespace(images=images, meta=question_metadata(images))
    assert len(images) == 152 and len(pop.meta["ids"]) == 736
    timings, directions, changes, counts, by_task = [], [], [], [], []
    first_timing, selection = first_completed(health), []
    for key, jobs in implicit.items():
        assert key.mode == "wall" and key.dataset == "public" and key.projection == "last"
        timing, detail = aggregate(key, jobs, by_task)
        selection.append(check_selection(key,jobs,first_timing,timing[0]))
        timings.extend(timing)
        directions.extend(detail)
        f0, c0, *_ = pair_rows(key, explicit[key])
        f1, c1, *_ = pair_rows(key, jobs)
        entries = (f0, c0, f1, c1)
        hits = np.column_stack([local_values(pop,r[::2])[0] for r in entries])
        check = switches(images, pop.meta, hits, [(0,1,"explicit"), (2,3,"implicit"),
                            (0,2,"full_mask_change"), (1,3,"candidate_mask_change")])
        for k, row in enumerate(entries):
            arm = "full" if k % 2 == 0 else key.candidate
            path = "implicit" if k >= 2 else "explicit"
            a, b = row[::2], row[1::2]
            assert [r["id"] for r in a] == pop.meta["ids"]
            first = [linked[arm,r["id"]] for r in a]
            for ref, kind in [(b,"reverse"), (first,"whole_eval")]:
                changes.append(dict(pair=key.candidate, side=arm, path=path, reference=kind,
                                    n=len(a), **compare_inputs(a,ref)))
            if k >= 2:
                ref = entries[k-2][::2]
                changes.append(dict(pair=key.candidate, side=arm, path=path, reference="explicit",
                                    n=len(a), **compare_inputs(a,ref),
                                    vocab_changed=sum(r["first_hash"]!=s["first_hash"]
                                                      for r,s in zip(a,ref,strict=True))))
        for row in check:
            counts.append(dict(pair=key.candidate, **row))
    csv_write(out/"health.csv",health)
    csv_write(out/"health-sensitivity.csv",selection)
    csv_write(out/"timing.csv",timings)
    csv_write(out/"timing-by-task.csv",by_task)
    csv_write(out/"directions.csv",directions)
    csv_write(out/"switches.csv",counts)
    csv_write(out/"differences.csv",changes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("qa", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    analyze(args.qa, args.out)
