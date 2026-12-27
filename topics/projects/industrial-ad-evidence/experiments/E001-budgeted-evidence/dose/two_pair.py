"""Fixed-dose matched contrasts. Resample the physical works within products."""

import csv
import numpy as np
from common import parent_file, save
from scorecard import read, parents, table
from contrast.score import P
from peakspace.peaks import select


def observations(job):
    cfg = read(job)
    with np.load(parent_file(job, "heat.npz")) as f:
        x = (f["fields"].astype(float) - cfg["mu"]) / cfg["sd"]
        pix = f["pix"]
    obs = list(csv.DictReader(parent_file(job, "observed.csv").open()))
    ix = lambda r: (int(r["base"]), int(r["shape"]), int(r["area"]), int(r["a"]), int(r["b"]))
    bank = {ix(r): v for r, v in zip(obs, x, strict=True)}
    detail = []
    for r in obs:
        i, k, area, a, b = ix(r)
        if not (a == b and a > 0):
            continue
        actual = bank[ix(r)]
        left = bank[i, k, 320, a, 0]
        right = bank[i, k, 320, 0, b]
        clean = bank[i, k, 320, 0, 0]
        additive = left + right - clean
        z = select(np.stack([actual, additive]), 20, "g2")
        pos = z.positions
        np.testing.assert_array_equal(pos[0], [int(r["first"]), int(r["second"])])
        site = pix[2 * i + k, :, :320]
        y, x = np.divmod(site, 1024)
        gid = (2 * y + 1) * 20 // 2048 * 20 + (2 * x + 1) * 20 // 2048
        c = (gid[None, None] == pos[:, :, None, None]).any(3)
        unique = (c[:, 0, 0] & c[:, 1, 1]) | (c[:, 0, 1] & c[:, 1, 0])
        sep = np.linalg.norm(np.diff(np.stack(np.divmod(pos, 20), axis=2), axis=1)[:, 0], axis=1) * 51.2
        raw = np.take_along_axis(np.stack([actual, additive]), pos, axis=1)
        gap = np.ptp(raw, axis=1)
        screen = (z.score > cfg["threshold"]) & (sep > 100)
        rec = dict(
            product=cfg["product"],
            id=r["id"],
            shape=k,
            dose=a,
            screen=screen[0],
            small=gap[0] <= 1,
            direct=unique[0],
            linear_direct=unique[1],
            linear_screen=screen[1],
            linear_small=gap[1] <= 1,
            switched=np.any(pos[0] != pos[1]),
            set_changed=set(pos[0]) != set(pos[1]),
            delta=z.score[0] - z.score[1],
            fixed=(actual - additive)[pos[0]].mean(),
        )
        if unique[0]:
            # Assign a peak to each site by its actual direct overlap.
            u, v = pos[0] if c[0, 0, 0] else pos[0, ::-1]
            own = np.array([actual[u] - right[u], actual[v] - left[v]])
            far = np.array([actual[u] - left[u], actual[v] - right[v]])
            foreign = np.array([right[u] - clean[u], left[v] - clean[v]])
            rec.update(
                local=own.mean(),
                foreign=foreign.mean(),
                foreign_with_local=far.mean(),
                own_stronger=int((own > far).sum()),
                local_nonpositive=int((own <= 0).sum()),
                foreign_gt1=int((foreign > 1).sum()),
                foreign_with_local_gt1=int((far > 1).sum()),
            )
        detail.append(rec)
    return detail


def main():
    score = parents()[0]
    jobs = read(score)["jobs"]
    data = [r for j in jobs for r in observations(j)]
    details = list(csv.DictReader(parent_file(score, "observations.csv").open()))
    table("counterfactual.csv", data)
    result = []
    for group, subset in [("all", data), ("early_far", [r for r in data if r["screen"]])]:
        for choice, items in [("all", subset), ("direct", [r for r in subset if r["direct"]])]:
            row = dict(group=group, which=choice, n=len(items))
            for k in (
                "screen",
                "linear_screen",
                "direct",
                "linear_direct",
                "switched",
                "set_changed",
                "small",
                "linear_small",
            ):
                row[k] = sum(int(r[k]) for r in items)
            for k in ["delta", "fixed"]:
                row[k] = np.mean([v[k] for v in items])
            if choice == "direct":
                for k in ("local", "foreign", "foreign_with_local"):
                    row[k] = np.mean([v[k] for v in items])
                for k in ("local_nonpositive", "own_stronger", "foreign_gt1", "foreign_with_local_gt1"):
                    row[k] = sum(v[k] for v in items)
            result.append(row)
    table("mechanism.csv", result)
    rng = np.random.default_rng(27672)
    sample = np.concatenate([16 * i + rng.integers(16, size=(4096, 16)) for i in range(6)], axis=1)
    summary = []
    bases = [v for p in P for v in sorted({r["id"] for r in data if r["product"] == p})]
    assert len(set(bases)) == 96
    for policy in ("always", "if_large"):
        for dose in [0, 24, 64, 112]:
            block = {}
            for kind, n in [("equal", 1), ("wide", 2)]:
                records = [
                    r for r in details if r["kind"] == kind and (dose == 0 or int(r["strength"]) == dose)
                ]
                assert len(records) == 96 * 2 * n * (3 if dose == 0 else 1)
                key = lambda r: (r["id"], r["shape"], r["strength"], r["energy"])
                if kind == "equal":
                    paired = set(map(key, records))
                else:
                    assert set(map(key, records)) == paired
                per = []
                for uid in bases:
                    sub = [r for r in records if r["id"] == uid]
                    t = lambda k: np.array([r[k] == "True" for r in sub])
                    gate = t("early") & t("far")
                    take = gate if policy == "always" else gate & ~t("small")
                    difference = lambda k: np.array(
                        [float(r["ray_" + k]) - float(r["vh_" + k]) for r in sub]
                    )
                    values = dict(
                        eligible=gate,
                        take=take,
                        loss=take & t("half_lost"),
                        gain=take & t("half_saved"),
                        change=take * (t("half_saved").astype(int) - t("half_lost")),
                        coverage=take * difference("cover"),
                        all_hit_loss=take & t("hit_lost"),
                        each_loss=take & t("each_lost"),
                    )
                    per.append([v.mean() for v in values.values()])
                block[kind] = np.array(per)
            for k, v in enumerate(values):
                a, b = block["equal"][:, k], block["wide"][:, k]
                d = a - b
                lo, hi = np.quantile(d[sample].mean(1), [0.025, 0.975])
                summary.append(
                    dict(
                        policy=policy,
                        dose=dose,
                        metric=v,
                        equal=a.mean(),
                        wide=b.mean(),
                        delta=d.mean(),
                        up=(d > 0).sum(),
                        down=(d < 0).sum(),
                        lo=lo,
                        hi=hi,
                    )
                )
    table("matched.csv", summary)
    save(
        "summary.json",
        dict(
            score=score,
            observations=len(data),
            seed=27672,
            n=96,
            replicates=4096,
            diagnostic="only for intervention contrasts, both 640-pixel single-site locations weighted equally",
        ),
    )


if __name__ == "__main__":
    main()
