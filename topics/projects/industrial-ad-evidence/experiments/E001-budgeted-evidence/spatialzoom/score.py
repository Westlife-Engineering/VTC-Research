"""DINO13. Audit gathered sequences, separate restriction from re-encoding and reference support."""

import csv
import numpy as np
from common import OUT, expired, parent_file, save, sha
from contrast.score import P
from evidence.verify import mask_cells
from peakspace.peaks import get, select
from scorecard import parents, read, table
from spatialzoom.diagnose import data, outcomes, summarize_all
from spatialzoom.regions import specs, READS
from spatialzoom.short import BANKS, SETS, CONTEXT, input_indices


def drift(p, arm, ident, g, tiny, mask, control, x, called, rows):
    a = get(mask, control.positions[tiny]).any(1)
    b = get(mask, x.positions[tiny]).any(1)
    groups = dict(trainfit=np.arange(16), neg=g["neg"], tiny=tiny, open_tiny=tiny[called])
    for key, ix in groups.items():
        s = x.score[ix] - control.score[ix]
        ok = x.positions[ix] == control.positions[ix]
        yield dict(
            product=p,
            arm=arm,
            comparison=ident,
            group=key,
            n=len(s),
            sum_shift=s.sum(),
            abs_sum_shift=np.abs(s).sum(),
            peak_kept=ok[:, 0].sum(),
            pair_kept=ok.all(1).sum(),
            lost_hit=(a & ~b & np.isin(tiny, ix)).sum(),
            gain_hit=(b & ~a & np.isin(tiny, ix)).sum(),
        )


def main():
    geom, *jobs = parents()
    base = read(geom)
    assert len(jobs) == 2
    paths = CONTEXT if read(jobs[0]).get("context") else SETS
    audit = []
    for i, job in enumerate(jobs):
        cfg = read(job)
        assert cfg["geometry"] == geom and cfg["arms"] == list(paths[i]) and not cfg["pilot"]
        assert cfg["banks"] == list(BANKS) and cfg["queries"] == 774 and cfg["full_count"] == [774, 6][i]
        checks = {
            (r["product"], r["arm"], r["id"]): r["sha"]
            for r in csv.DictReader(parent_file(job, "checks.csv").open())
        }
        assert len(checks) == len(paths[i]) * 774
        audit.append(checks)
    report = []
    shifts = []
    for p in P:
        expired()
        rows, h, g, tiny, bank, (low, high) = data(base["curve"], base["read9"], p)
        mask = mask_cells([rows[i] for i in tiny], 56) > 0
        best = {arm: select(high, 56, arm) for arm in READS}
        storage = {}
        for i, job in enumerate(jobs):
            order = input_indices(geom, p, rows, h, paths[i], low)
            with np.load(parent_file(job, p + ".npz"), allow_pickle=False) as z:
                for key in paths[i]:
                    policy, n, extra = specs()[key]
                    ix = order[key]
                    np.testing.assert_array_equal(ix, z[key + ".ix"])
                    ref = z[key + ".ref"]
                    assert (
                        ref.shape == (8, 4 * n)
                        and np.diff(ref, axis=1).min() > 0
                        and ref.min() >= 0
                        and ref.max() < 3136
                    )
                    if policy == "mixdonor":
                        np.testing.assert_array_equal(ref, z[key.replace("mixdonor", "mix") + ".ref"])
                    all_scores = z[key + ".scores"]
                    assert all_scores.shape == (len(ix), 3, n * 4)
                    for r, values in zip(rows + h, all_scores, strict=True):
                        assert sha(values.tobytes()) == audit[i].pop((p, key, r["id"]))
                    kept = np.zeros_like(high, bool)
                    np.put_along_axis(kept, ix, True, axis=1)
                    post = {arm: select(np.where(kept, high, -np.inf), 56, arm) for arm in READS}
                    for j, variant in enumerate(BANKS):
                        sparse = np.full_like(high, -np.inf)
                        np.put_along_axis(sparse, ix, all_scores[:, j], axis=1)
                        for arm in READS:
                            x = select(sparse, 56, arm)
                            label = arm + "." + key + "." + variant
                            metrics, own, fixed = outcomes(
                                rows, g, tiny, bank[280, "g2"], bank[784, arm], high, kept, best[arm], mask, x
                            )
                            report.append(
                                dict(product=p, arm=label, readout=arm, policy=policy, budget=n, **metrics)
                            )
                            shifts.extend(
                                drift(
                                    p,
                                    label,
                                    ("query", "support", "reference")[j],
                                    g,
                                    tiny,
                                    mask,
                                    post[arm],
                                    x,
                                    fixed["call"][tiny],
                                    rows,
                                )
                            )
                            post[arm] = x
                            for suffix, array in dict(
                                score=x.score,
                                coords=x.positions.astype(np.int16),
                                call=own["call"],
                                alert=own["alert"],
                                fixed=fixed["alert"],
                                fixedcall=fixed["call"],
                                z=own["z"],
                            ).items():
                                storage[label + "." + suffix] = array
        save(p + ".json", dict(ids=[r["id"] for r in rows + h]))
        np.savez_compressed(OUT / (p + ".npz"), **storage)
    assert not any(audit)
    table("drift.csv", shifts)
    table("macro.csv", summarize_all(report))
    table("product.csv", report)
    save(
        "summary.json",
        dict(
            geometry=geom,
            jobs=jobs,
            readouts=READS,
            banks=BANKS,
            products=P,
            drift="Compare to preceding arm on the same support. Restricted dense -> short query/complete gallery -> short query/subset dense -> short query/short gallery. open_tiny always fixed to dense r15 gate.",
            n=506,
        ),
    )


if __name__ == "__main__":
    main()
