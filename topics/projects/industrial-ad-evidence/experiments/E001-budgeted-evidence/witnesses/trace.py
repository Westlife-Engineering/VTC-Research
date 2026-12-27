"""Fixed normal-row diagnostics and all-normal controls, no masks or new references."""

import csv
import numpy as np
from common import expired, parent_file, save, sha
from contrast.score import P
from evidence.verify import groups
from peakspace.peaks import select
from scorecard import read, parents, table
from witnesses.subsets import SIDES, FULL
from witnesses.transitions import probability

FOCUS = {"bottle_cap": (54, 4), "usb_adaptor": (19, 7)}


def analyze(side, p, job, rowsout, peaks, aggregate):
    rows, h, g, refs = groups(p)
    old = read(job)
    rule = old["rule"]
    source = old["source"]
    a = read(source, p + ".json")
    assert a["ids"] == [r["id"] for r in rows + h]
    assert a["refs"] == [r["id"] for r in refs]
    neg = g["neg"]
    tiny = g["pos"][g["tiny"][g["pos"]]]
    idx = np.r_[np.arange(16), neg]
    with np.load(parent_file(source, p + ".npz")) as f:
        assert all(sha(f[k].tobytes()) == a["digest"][k] for k in ("dist", "where"))
        d = f["dist"][idx]
        where = f["where"][idx]
    n = side // 14
    with np.load(parent_file(job, p + ".npz")) as f:
        raw = f["raw"]
        ix = f["ix"]
        worst = f["drop"]
    nearest = d.argmin(2)
    first = d.min(2)
    z = np.partition(d, 1, axis=2)[:, :, 1]
    np.testing.assert_array_equal(select(z, n, rule).score, raw[FULL, idx])
    pk = ix[FULL, idx]
    unique = first < z

    # Each cell's second nearest is replaced only where one reference is decisive.
    def score(field):
        return select(field, n, rule).score

    rescue = []
    patches = []
    damage = []
    for j in range(8):
        match = nearest == j
        patches.append((match & unique).mean(1))
        rescue.append(score(np.where(match, first, z)))
        damaged = score(np.where(match, z, first))
        np.testing.assert_array_equal(damaged, raw[FULL - 1 - (1 << j), idx])
        damage.append(damaged)
    only = np.stack(rescue, 1)
    harmed = np.stack(damage, 1)
    patches = np.stack(patches, 1)
    loc = np.arange(len(idx))[:, None]
    top = z.copy()
    top[loc, pk] = first[loc, pk]
    restored = score(top)
    target, reference = FOCUS.get(p, (-1, -1))
    for i, r in enumerate(idx):
        focus = r == target
        which = reference if p in FOCUS else int(worst[r])
        u = nearest[i, pk[i]]
        head = dict(side=side, product=p, row=r, role="trainfit" if r < 16 else "normal", focus=int(focus))
        rowsout.append(
            dict(
                **head,
                first=raw[FULL - 1, r],
                second=raw[FULL, r],
                two_positions=restored[i],
                drop_max=worst[r],
                drop_max_score=harmed[i].max(),
                drop_design=which,
                drop_design_score=harmed[i, which],
                recover_design=only[i, which],
                recover_mean=only[i].mean(),
                recover_best=only[i].min(),
                support_rate=patches[i, which],
                two_same=int(u[0] == u[1]),
                two_design=int((u == which).sum()),
                both_unique=int(unique[i, pk[i]].all())
            )
        )
        for rank, v in enumerate(pk[i]):
            j = nearest[i, v]
            w = int(where[i, v, j])
            y, x = divmod(int(v), n)
            wy, wx = divmod(w, n)
            peaks.append(
                dict(
                    **head,
                    rank=rank + 1,
                    y=y,
                    x=x,
                    nearest=j,
                    reference_y=wy,
                    reference_x=wx,
                    spacing=np.hypot(wy - y, wx - x) * 1024 / n,
                    dist=first[i, v],
                    next_dist=z[i, v],
                    margin=z[i, v] - first[i, v],
                    second_ref=np.argsort(d[i, v], kind="stable")[1]
                )
            )

    def compare(v, m):
        a = raw[v, tiny, None] > raw[v, neg]
        m0 = probability(a.sum(1), len(neg), m).mean()
        if m > len(neg) - 1:
            return m0, None
        loo = probability(a.sum(1)[:, None] - a, len(neg) - 1, m).mean(0)
        return m0, loo

    for m in (1, 4, 8, 14):
        base, x = compare(FULL - 1, m)
        old, y = compare(FULL, m)
        c = x - y
        aggregate.append(
            dict(
                side=side,
                product=p,
                m=m,
                full=base,
                second=old,
                delta=base - old,
                omit_focus=c[neg == target][0] if p in FOCUS else base - old,
                min_omit=c.min(),
                max_omit=c.max(),
                omit_focus_full=x[neg == target][0] if p in FOCUS else base,
                omit_focus_second=y[neg == target][0] if p in FOCUS else old,
            )
        )


def main():
    prior = parents()[0]
    jobs = read(prior)["jobs"]
    row = []
    peaks = []
    out = []
    macro = []
    for side in SIDES:
        for p in P:
            expired()
            analyze(side, p, jobs[str(side)], row, peaks, out)
        for m in (1, 4, 8, 14):
            rs = [v for v in out if v["side"] == side and v["m"] == m]
            assert len(rs) == 6
            macro.append(
                dict(
                    side=side,
                    m=m,
                    **{k: np.mean([v[k] for v in rs]) for k in rs[0] if k not in ("m", "side", "product")}
                )
            )
    table("rows.csv", row)
    table("peaks.csv", peaks)
    table("omit.csv", out)
    table("macro.csv", macro)
    save("summary.json", dict(prior=prior, jobs=jobs, focus=FOCUS, checked=True))


if __name__ == "__main__":
    main()
