"""DOSE5. Test shifted windows and numerical controls on held-apart dev predictions."""

from itertools import product
import numpy as np
from common import OUT, expired, parent_file, save, sha
from contrast.score import P
from dose.real import SIDES, canonical
from evidence.verify import groups, mask_cells
from scale.audit import record, effect, macro, pooled
from scorecard import read, parents, table
from vision.analyze import reduce

PRIMARY = "avgP"
READS = ("two", "pct", "same")


def k_for(side, policy):
    return {"two": 2, "pct": round((side // 28) ** 2 / 100), "same": int(0.5 + 2 * (side / 672) ** 2)}[policy]


def load(jobs, p, items, ref):
    maps = {}
    source = read(jobs["repeat"])["source"]
    for key, job in jobs.items():
        cfg = read(job, "design.json")[p]
        assert cfg["ids"] == [r["id"] for r in items] and cfg["ref"] == [r["id"] for r in ref]
        assert read(job)["source"] == source and read(job)["side"] == SIDES[key]
        z = np.load(parent_file(job, f"{p}.npy"))
        assert cfg["hashes"] == [sha(v.tobytes()) for v in z]
        maps[key] = z
    x = canonical(source, p, items, ref)
    np.testing.assert_array_equal(maps["repeat"], x)
    maps["natural"] = x
    for suffix, other in (("P", "bothP"), ("M", "bothM"), ("repeat", "repeat"), ("order", "order")):
        maps["avg" + suffix] = (x + maps[other]) * 0.5
        maps["max" + suffix] = np.maximum(x, maps[other])
    maps["avgPM"] = (maps["bothP"] + maps["bothM"]) * 0.5
    np.testing.assert_array_equal(x, maps["avgrepeat"])
    return maps


def labels(z, t, g, loc):
    pos = g["pos"]
    tiny = pos[g["tiny"][pos]]
    alarm = z > t
    return dict(
        tp=alarm[pos],
        micro=alarm[tiny],
        fp=alarm[g["neg"]],
        joint=alarm[tiny] & loc["hit"],
        stats=alarm[:16],
        visible=alarm[g["ix"]],
        hidden=alarm[len(g["tiny"]) :],
    )


def differences(a, b):
    out = {}
    for k, x in a.items():
        y = b[k]
        out.update({k: int(y.sum()), k + "_add": int((~x & y).sum()), k + "_lose": int((x & ~y).sum())})
    return out


def resample(stats, products, left, right):
    """Paired stratified workpiece bootstrap of the rank U-statistic. Fixed products."""
    rng = np.random.default_rng(9512)
    draws = 4096
    values = []
    for p in products:
        a = stats[p, left][1]
        b = stats[p, right][1]
        nt, nn = a["beats"].shape
        tc = rng.multinomial(nt, np.full(nt, 1.0 / nt), size=draws)
        nc = rng.multinomial(nn, np.full(nn, 1.0 / nn), size=draws)
        from math import comb

        weights = np.array([comb(k, 14) / comb(nn, 14) for k in range(nn + 1)])

        def sample(o):
            w = weights[nc @ o["beats"].astype(np.int32).T]
            return np.stack(((tc * w).sum(1) / nt, (tc * w * o["hit"]).sum(1) / nt))

        values.append(sample(b) - sample(a))
    x = np.mean(values, axis=0)
    q = np.quantile(x, [0.025, 0.975], axis=1)
    return dict(m14_lower=q[0, 0], m14_upper=q[1, 0], joint_lower=q[0, 1], joint_upper=q[1, 1])


def main():
    jobs = {read(j)["arm"]: j for j in parents()}
    assert set(jobs) == set(SIDES)
    entries = []
    changes = []
    cuts = []
    drift = []
    unions = []
    stats = {}
    allz = {}
    for p in P:
        expired()
        rows, h, g, ref = groups(p)
        x = load(jobs, p, rows + h, ref)
        counts = {s: mask_cells([rows[i] for i in g["pos"]], s // 28) for s in set(SIDES.values())}
        for mode in READS:
            k0 = k_for(672, mode)
            a = reduce(x["natural"], k0)
            t = a[:16].max()
            base = record(p, 672, rows, g, counts[672], x["natural"], "natural", k0)
            first = labels(a, t, g, base[1])
            for arm, mat in x.items():
                side = SIDES.get(arm, 672)
                k = k_for(side, mode)
                current = record(p, side, rows, g, counts[side], mat, arm, k, policy=mode)
                r, ev = current
                entries.append(r)
                stats[p, mode, arm] = current
                b = reduce(mat, k)
                assert len(b) == len(rows) + len(h)
                allz[f"{p}.{mode}.{arm}"] = b
                changes.append(dict(product=p, policy=mode, arm=arm, **effect(base, current)))
                tiny = g["pos"][g["tiny"][g["pos"]]]
                normal = g["neg"]
                drift.append(
                    dict(
                        product=p,
                        policy=mode,
                        arm=arm,
                        before=t,
                        after=r["cut"],
                        dcut=r["cut"] - t,
                        top_before=a[:16].argmax(),
                        top_after=b[:16].argmax(),
                        mean_stats=(b[:16] - a[:16]).mean(),
                        mae_stats=np.abs(b[:16] - a[:16]).mean(),
                        mean_normal=(b[normal] - a[normal]).mean(),
                        mae_normal=np.abs(b[normal] - a[normal]).mean(),
                        mean_tiny=(b[tiny] - a[tiny]).mean(),
                        mae_tiny=np.abs(b[tiny] - a[tiny]).mean(),
                        min_normal=(b[normal] - a[normal]).min(),
                        max_normal=(b[normal] - a[normal]).max(),
                    )
                )
                for rule, cut in (("original", t), ("refit", r["cut"])):
                    new = labels(b, cut, g, ev)
                    if arm in ("bothP", "bothM", "order", "repeat", "large", "larger"):
                        unions.append(
                            dict(
                                product=p,
                                policy=mode,
                                second=arm,
                                rule=rule,
                                **{
                                    k + "_" + key: value
                                    for k in first
                                    for key, value in (
                                        ("initial", first[k].sum()),
                                        ("extra", (new[k] & ~first[k]).sum()),
                                        ("first_only", (first[k] & ~new[k]).sum()),
                                        ("union", (first[k] | new[k]).sum()),
                                    )
                                },
                            )
                        )
                    if rule == "refit":
                        for k1 in ("micro", "tp", "fp"):
                            assert new[k1].sum() == r[k1]
                        assert new["joint"].sum() == r["tiny_hit_alert"]
                    cuts.append(
                        dict(
                            product=p,
                            policy=mode,
                            arm=arm,
                            rule=rule,
                            threshold=cut,
                            **differences(first, new),
                        )
                    )
    np.savez_compressed(OUT / "scores.npz", **allz)
    totals = []
    paired = []
    transitions = []

    def part(arr):
        return [r for r in arr if r["arm"] == arm and r["policy"] == mode]

    for mode, arm in product(READS, x):
        keys = ["policy", "arm"]
        rows = part(entries)
        d = macro(rows, keys + ["side", "k"])
        for key in ("v_only", "h_only", "v_alert", "h_alert"):
            d[key] = sum(v[key] for v in rows)
        totals.append(d)
        paired.append(pooled(part(changes), keys))
        for rule in ("original", "refit"):
            q = [r for r in part(cuts) if r["rule"] == rule]
            assert len(q) == 6
            transitions.append(
                dict(policy=mode, arm=arm, rule=rule, **{k: sum(r[k] for r in q) for k in list(q[0])[5:]})
            )
    unions_all = []
    for mode, arm, rule in dict.fromkeys((v["policy"], v["second"], v["rule"]) for v in unions):
        q = [v for v in unions if (v["policy"], v["second"], v["rule"]) == (mode, arm, rule)]
        assert len(q) == 6
        unions_all.append(
            dict(policy=mode, second=arm, rule=rule, **{k: sum(v[k] for v in q) for k in list(q[0])[4:]})
        )
    table("union.csv", unions_all)
    table("union_items.csv", unions)
    estimates = []
    comparisons = []
    for mode in READS:
        view = {(p, arm): stats[p, mode, arm] for p in P for arm in x}
        for control in ("natural", "bothP", "avgorder", "avgrepeat", "large", "larger", "avgM", "avgPM"):
            rows = [
                dict(
                    policy=mode,
                    left=control,
                    right=PRIMARY,
                    product=p,
                    **effect(view[p, control], view[p, PRIMARY]),
                )
                for p in P
            ]
            comparisons.extend(rows)
            estimates.append(
                dict(**pooled(rows, ["policy", "left", "right"]), **resample(view, P, control, PRIMARY))
            )
    for name, records in (
        ("product", entries),
        ("macro", totals),
        ("changes", changes),
        ("paired", paired),
        ("cuts", cuts),
        ("transitions", transitions),
        ("drift", drift),
        ("estimates", estimates),
        ("comparisons", comparisons),
    ):
        table(name + ".csv", records)
    save(
        "summary.json",
        dict(jobs=jobs, products=P, primary=PRIMARY, arms=list(x), policies=READS, verified=True, draws=4096),
    )


if __name__ == "__main__":
    main()
