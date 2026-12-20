"""Join independently repeated two-image timing answers to the full evaluation by exact ID."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from mmad import SOURCES
from mmad.score import parse_fixed, scores
from .downstream import Outcomes, fingerprint
from . import cutoff_check
from .endpoints import assemble, bootstrap, transitions
from .estimates import csv_write
from .quality import ARMS, COLUMNS
from .spec import put, read
from .tables import admit, design, pair_rows


def differences(rows, reference):
    assert len(rows) == len(reference)
    keys = sorted(fingerprint(rows[0]))
    return {k:sum(a[k] != b[k] for a,b in zip(rows,reference,strict=True)) for k in keys}


def local_values(pop, rows):
    assert [r["id"] for r in rows] == pop.meta["ids"]
    answers = [parse_fixed(row["raw_response"], q["options"]) == q["answer"]
               for row,q in zip(rows, pop.meta["questions"], strict=True)]
    hits = np.asarray(answers)
    grouped = assemble(pop.images, pop.meta, hits[:,None])
    src = [im["source"] for im in pop.images]
    macro = np.mean([scores(grouped[np.array(src)==s].sum(axis=0))[:7,0] for s in SOURCES])
    assert np.isfinite(macro)
    return hits, macro


def own_full_intervals(pop, first, target, fmean, cmean, repeats=2000):
    """Pair the actual neighbouring Full, even when another process repeated that image."""
    raw = assemble(pop.images, pop.meta, np.column_stack((first, target)))
    draws = bootstrap(pop.images, raw, repeats)
    delta, lo, hi, n = draws.delta(0, 1, -1)
    np.testing.assert_allclose(draws.macro[-1], [fmean, cmean], atol=1e-10, rtol=0)
    assert np.isclose(delta, cmean-fmean, atol=1e-10, rtol=0)
    joint, jlo, jhi, jn = draws.delta(0, 1, 0, joint=True)
    return dict(lo_pp=lo, hi_pp=hi, draws=n, joint_full=draws.pooled[0, 0],
                joint_cand=draws.pooled[0, 1], joint_delta=joint, joint_lo=jlo,
                joint_hi=jhi, joint_draws=jn)


def checked_join(qa, images):
    """Require every expected (projection, arm, question) key exactly once."""
    expected = {(c, a.name, q["id"]) for c in COLUMNS for a in ARMS
                for image in images for q in image["questions"]}
    rows = read(qa / "timed-join.json")
    link = {(r["projection"], r["arm"], r["id"]):r for r in rows}
    assert len(link) == len(rows) and link.keys() == expected
    return link


def analyze(qa, out, extended=True):
    families = ["primary","historical"]
    if extended:
        families += ["soft","aspect"]
    groups, _ = admit(families)
    images, _ = design("public")
    replay = cutoff_check.load_replay(images) if extended else None
    tested = defaultdict(set)
    link = checked_join(qa, images)
    assert len(link) == 736*22
    methods = [a.name for a in ARMS] + sorted({key.candidate for key in groups} - {a.name for a in ARMS})
    names = [(col, name) for col in COLUMNS for name in methods]
    results = Outcomes(names, images)
    rows, checks, paired = {}, [], []
    for key, jobs in groups.items():
        assert key.mode == "wall" and key.dataset == "public" and not key.fixed
        full, candidate, _, _, _ = pair_rows(key, jobs)
        col, name = key.projection, key.candidate
        if extended and name.startswith(("vs-","vs_fast-","vs_mean-")):
            cutoff_check.crosscheck(replay, name, candidate)
            tested[name].add(col)
        for side, obs in (("full",full),(name,candidate)):
            a, b = obs[::2], obs[1::2]
            assert [r["id"] for r in a] == [r["id"] for r in b] == results.meta["ids"]
            checks.append(dict(projection=col, pair=name, side=side, check="reverse", n=len(a),
                               **differences(a,b)))
            if side in {a.name for a in ARMS}:
                expected = [link[col,side,r["id"]] for r in a]
                checks.append(dict(projection=col, pair=name, side=side, check="independent", n=len(a),
                                   **differences(a,expected)))
            if side != "full" or name == "uniform-3":
                assert (col,side) not in rows
                rows[col,side] = a
                for row in a:
                    results.add((col,side),row)
        first, fmean = local_values(results, full[::2])
        target, cmean = local_values(results, candidate[::2])
        repeated, fback = local_values(results, full[1::2])
        second, cback = local_values(results, candidate[1::2])
        paired.append(dict(projection=col, arm=name, f_mean=fmean, c_mean=cmean, delta_pp=cmean-fmean,
                           f_repeat=fback, c_repeat=cback, f_changes=int((repeated!=first).sum()),
                           c_changes=int((second!=target).sum()), **transitions(first,target),
                           **own_full_intervals(results, first, target, fmean, cmean)))
    assert set(names) == set(rows)
    for col in COLUMNS:
        for name in methods:
            if not name.startswith(("vs_fast-","vs_mean-")):
                continue
            left = rows[col,"vs-" + name.rsplit("-",1)[-1]]
            right = rows[col,name]
            one = {r["image_id"]:set(r["selected"]) for r in left}
            two = {r["image_id"]:set(r["selected"]) for r in right}
            assert one.keys() == two.keys() and len(one) == len(images)
            jac = [len(one[k] & two[k])/len(one[k] | two[k]) for k in one]
            per = [one[k] == two[k] for k in one]
            checks.append(dict(projection=col, pair=name, side=name, check="vs", n=len(left),
                               changed_images=len(images)-sum(per), iou_mean=np.mean(jac),
                               iou_min=min(jac), **differences(left,right)))
    reports = results.score(out)
    for col,r in reports.items():
        put(out / ("evaluator-" + col + ".json"), r)
    csv_write(out / "paired-quality.csv", paired)
    csv_write(out / "agreement.csv", checks)
    if extended:
        cutoff_check.report(out, replay, tested)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("qa", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--primary-only", action="store_true")
    args = p.parse_args()
    analyze(args.qa, args.out, not args.primary_only)
