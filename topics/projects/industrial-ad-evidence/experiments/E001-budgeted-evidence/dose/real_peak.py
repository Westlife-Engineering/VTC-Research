"""DOSE5. Top-k mismatch, post-hoc and pre-timing float-reduction reproducer."""

import numpy as np
import torch
from common import parent_file, save, sha
from contrast.score import P
from dose.real_effect import load, k_for, READS
from evidence.verify import groups
from scale.score import alerts
from scorecard import read, parents, table
from vision.analyze import reduce


def checks(maps, rows):
    ids = sorted(range(16, len(rows)), key=lambda i: sha(("DOSE5/18/" + rows[i]["id"]).encode()))[:10]
    kset = [k_for(672, mode) for mode in READS]
    rows = []
    for j in ids:
        x = maps["natural"][j]
        q = torch.from_numpy(x).cuda().topk(max(kset)).values.double()
        for k in kset:
            cpu = float(reduce(x, k))
            after = float(q[:k].cpu().numpy().mean())
            before = float(q[:k].mean())
            assert cpu == after
            rows.append(
                dict(
                    index=j, k=k, host=after, gpu=before, abs_error=abs(before - after), equal=(cpu == before)
                )
            )
    return rows


def mean_of_tops(x, y, k):
    u = reduce(x, k)
    v = reduce(y, k)
    scalar = (u + v) * 0.5
    fused = reduce((x + y) * 0.5, k)
    discount = scalar - fused
    assert discount.min() > -1e-7
    top = lambda a: np.argsort(-a, kind="stable")[:, :k]
    i = top(x)
    j = top(y)
    overlap = (i[:, :, None] == j[:, None, :]).any(2).sum(1)
    return dict(natural=u, other=v, scalar=scalar, fused=fused, discount=discount, common=overlap)


def main():
    source = parents()[0]
    jobs = read(source)["jobs"]
    group = []
    focus = []
    scores = []
    for p in P:
        rows, h, g, refs = groups(p)
        maps = load(jobs, p, rows + h, refs)
        if p == P[0]:
            test = checks(maps, rows)
            table("precision.csv", test)
        neg = g["neg"]
        tiny = g["pos"][g["tiny"][g["pos"]]]
        for mode in ("two", "pct"):
            k = k_for(672, mode)
            obs = mean_of_tops(maps["natural"], maps["bothP"], k)
            for role, sel in (("stats", np.arange(16)), ("normal", neg), ("tiny", tiny)):
                vals = {key: x[sel] for key, x in obs.items()}
                high = vals["natural"].argmax()
                group.append(
                    dict(
                        product=p,
                        policy=mode,
                        role=role,
                        n=len(sel),
                        **{key: values.mean() for key, values in vals.items()},
                        n_none=(vals["common"] == 0).sum()
                    )
                )
                focus.append(
                    dict(
                        product=p,
                        policy=mode,
                        role=role,
                        index=sel[high],
                        **{key: v[high] for key, v in vals.items()},
                        fused_rank=1 + int((vals["fused"] > vals["fused"][high]).sum()),
                        other_rank=1 + int((vals["other"] > vals["other"][high]).sum())
                    )
                )
            for key in ("natural", "other", "scalar", "fused"):
                z = obs[key]
                t = z[:16].max()
                scores.append(
                    dict(
                        product=p,
                        policy=mode,
                        arm=key,
                        m14=alerts(z[tiny, None] > z[neg], 14).mean(),
                        cut=t,
                        micro=(z[tiny] > t).sum(),
                        fp=(z[neg] > t).sum(),
                        win=(z[g["ix"]] > z[len(rows) :]).sum(),
                    )
                )
    totals = []
    for mode, key in dict.fromkeys((v["policy"], v["arm"]) for v in scores):
        q = [v for v in scores if (v["policy"], v["arm"]) == (mode, key)]
        assert len(q) == 6
        totals.append(
            dict(
                policy=mode,
                arm=key,
                m14=np.mean([v["m14"] for v in q]),
                **{k: sum(v[k] for v in q) for k in ("micro", "fp", "win")}
            )
        )
    for name, values in (("groups", group), ("highest", focus), ("scores", scores), ("mismatch", totals)):
        table(name + ".csv", values)
    save("summary.json", dict(source=source, precision_max=max(x["abs_error"] for x in test), verified=True))


if __name__ == "__main__":
    main()
