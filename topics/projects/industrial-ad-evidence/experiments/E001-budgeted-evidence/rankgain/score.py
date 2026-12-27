"""RANK1. Score the frozen priorities and compare exact quota-preserving assignments."""

import numpy as np
from common import OUT, expired, parent_file, save
from contrast.score import P
from evidence.verify import groups, mask_cells
from rankgain.collect import TASKS, rank14
from rankgain.exact import stratified
from rankgain.fit import estimate
from scorecard import parents, read, table
from smalltower.pairs import cutoff_law, summarize
from thresholdless.random_rank import shuffled

RATES = set(
    "m14 all14 joint auc_all roc05 shuffle shuffle_all band band_all lift lift_all excess excess_all".split()
)


def bands(s):
    ranks = np.argsort(np.argsort(s, kind="stable"), kind="stable")
    b = ranks // 8
    if (b == b.max()).sum() < 4:
        b[b == b.max()] -= 1
    return b


def evaluate(task, p, job, fit):
    key = task + "." + p
    rows, h, g, _ = groups(p)
    old = read(job, key + ".json")
    assert old["ids"] == [r["id"] for r in rows + h]
    model = read(fit, key + ".json")
    assert model["train"] == [q for q in P if q != p] and len(model["train"]) == 5
    n = old["n"]
    end = n + 16
    dev = slice(16, end)
    pos, neg = g["pos"], g["neg"]
    micro = pos[g["tiny"][pos]]
    tiny = g["tiny"][pos]
    with np.load(parent_file(job, key + ".npz")) as src:
        s = src["score"]
        location = src["locations"]
        y = src["y"]
        np.testing.assert_array_equal(np.flatnonzero(y), pos - 16)
    x, b = s.T
    width = TASKS[task]
    baseline = x > x[:16].max()
    rate = b > b[:16].max()
    grid = (14, 14) if task == "qwen" else (20, 56)
    hit = np.stack(
        [
            np.take_along_axis(mask_cells([rows[i] for i in micro], r), location[micro, j], axis=1).sum(1) > 0
            for j, r in enumerate(grid)
        ]
    )
    cluster = bands(x[dev])
    with np.load(parent_file(fit, key + ".npz")) as src:
        arms = {name + "." + k: src[name + "." + k] for name in model["arms"] for k in ("batch", "online")}
        for name in model["arms"]:
            assert np.array_equal(src[name + ".pred"] > model["cuts"][name], arms[name + ".online"])
    arms["stop"] = np.zeros(len(s), bool)
    arms["always"] = np.ones(len(s), bool)
    arms["exact"] = (x - width <= b[:16].max()) & (x + width > b[:16].max())
    # Completely segregated resubstitution-only diagnostic.
    diag, _ = estimate(job, task, p, [p])
    for name in ("gain", "risk", "utility"):
        arms["same_" + name + ".batch"] = diag[name + ".batch"]
    out = []
    log = {}
    for name, a in arms.items():
        expired()
        z = b if name == "exact" else np.where(a, b, x)
        t = z[:16].max()
        stats, flag, _, m = summarize(z, g, rows)
        np.testing.assert_array_equal(flag, np.where(a, b, x) > t)
        joint = hit[a[micro].astype(int), np.arange(len(micro))]
        terminal = joint.copy()
        if name == "exact":
            cuts, mass = cutoff_law(z[neg])
            requested = (x[micro] - width <= cuts[:, None]) & (x[micro] + width > cuts[:, None])
            jointprob = (mass @ ((z[micro] > cuts[:, None]) & np.where(requested, hit[1], hit[0]))).mean()
        else:
            jointprob = (m * joint).mean()
        all14 = rank14(z[dev], y)
        if name != "exact":
            chance = shuffled(s[dev], n, neg - 16, pos - 16, int(a[dev].sum())).sum(1)
            local = stratified(s[dev], neg - 16, pos - 16, a[dev], cluster).sum(1)
            assert np.all(local <= 1 + 1.0e-12)
            if name in ("stop", "always"):
                np.testing.assert_allclose(local[tiny], m, atol=1e-12)
        else:
            # The complete score is not a fixed assignment function.
            chance = local = None
        record = dict(
            task=task,
            product=p,
            arm=name,
            n=n,
            m14=m.mean(),
            all14=all14,
            joint=jointprob,
            auc_all=stats["auc_all"],
            roc05=stats["roc05"],
            win=stats["win"],
            micro=stats["micro"],
            fp=stats["fp"],
            tp=stats["tp"],
            calls=a[dev].sum(),
            active_normal=a[neg].sum(),
            active_tiny=a[micro].sum(),
            active_fit=a[:16].sum(),
            hit=terminal.sum(),
            alert_hit=(flag[micro] & terminal).sum(),
            changed=((flag != rate)[dev]).sum(),
        )
        if chance is not None:
            record.update(
                shuffle=chance[tiny].mean(),
                shuffle_all=chance.mean(),
                band=local[tiny].mean(),
                band_all=local.mean(),
                lift=m.mean() - chance[tiny].mean(),
                lift_all=all14 - chance.mean(),
                excess=m.mean() - local[tiny].mean(),
                excess_all=all14 - local.mean(),
            )
        for lab, base in (("head", baseline), ("tail", rate)):
            for typ, idx in (("micro", micro), ("fp", neg)):
                record[lab + "_" + typ + "_added"] = (flag & ~base)[idx].sum()
                record[lab + "_" + typ + "_lost"] = (base & ~flag)[idx].sum()
        out.append(record)
        log.update({name + ".score": z, name + ".call": a, name + ".alert": flag})
    log["bands"] = cluster
    np.savez_compressed(OUT / (key + ".npz"), **log)
    return out


def macro(rows):
    full = {}
    out = []
    for r in rows:
        full.setdefault((r["task"], r["arm"]), []).append(r)
    for (task, arm), entries in full.items():
        assert [r["product"] for r in entries] == list(P)
        d = dict(task=task, arm=arm)
        for key in entries[0]:
            if key not in ("task", "product", "arm"):
                v = np.array([q[key] for q in entries])
                d[key] = v.mean() if key in RATES else v.sum()
        for k in ("m14", "all14", "excess", "excess_all"):
            if k not in d:
                continue
            v = np.array([r[k] for r in entries])
            vals = (v.sum() - v) / 5
            d[k + "_low"] = vals.min()
            d[k + "_high"] = vals.max()
            d[k + "_positive"] = (v > 1.0e-10).sum()
        out.append(d)
    return out


def paired(rows):
    d = {(r["task"], r["arm"], r["product"]): r for r in rows}
    out = []
    for task in TASKS:
        for mode in ("batch", "online"):
            primary = "gain." + mode
            controls = [r["arm"] for r in rows if r["product"] == P[0] and r["task"] == task]
            for control in controls:
                if control == primary or ("." in control and not control.endswith("." + mode)):
                    continue
                for field in ("m14", "all14", "joint"):
                    delta = np.array([d[task, primary, p][field] - d[task, control, p][field] for p in P])
                    loo = (delta.sum() - delta) / 5
                    out.append(
                        dict(
                            task=task,
                            arm=primary,
                            control=control,
                            field=field,
                            diff=delta.mean(),
                            low=loo.min(),
                            high=loo.max(),
                            wins=(delta > 1.0e-10).sum(),
                            losses=(delta < -1.0e-10).sum(),
                            **dict(zip(P, delta))
                        )
                    )
    return out


def main():
    fit = parents()[0]
    source = read(fit)["source"]
    records = []
    for task in TASKS:
        for p in P:
            records.extend(evaluate(task, p, source, fit))
            print(task, p, flush=True)
    table("macro.csv", macro(records))
    table("product.csv", records)
    table("paired.csv", paired(records))
    save(
        "summary.json",
        dict(
            fit=fit,
            source=source,
            n=506,
            arms=len(records) // 12,
            labels="Image labels only.",
            analysis="Exact assignment shuffle under total and adjacent score strata. same_* means resubstitution, never deploy.",
            position="Two 28px cells on Qwen or two 14px winners on DINO. Hidden visibility controls not used in training.",
        ),
    )


if __name__ == "__main__":
    main()
