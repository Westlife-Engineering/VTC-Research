"""K34. Paired delete-one diagnostics. Same omitted workpiece in each arm."""

import numpy as np
from common import save, expired
from earlywin.reversal import RULE, POLICIES, PAIRS, LEVELS, stop, by_level
from earlywin.taper import load
from earlywin.width import load as base_load
from earlywin.score import top2, readpos
from evidence.verify import mask_cells
from decision.sequence import decisions, reference
from scorecard import table, read, parents
from vision.analyze import reduce


def stats(raw, fit, tiny, neg, hit):
    z = {k: (x - x[fit].mean()) / x[fit].std() for k, x in raw.items()}
    score = reference(z, *RULE)
    report, depth, _ = decisions(z, score[fit].max(), *RULE)
    alarm = report[tiny]
    pred, at, _, mass = stop(z, None, tiny, neg)
    loc = by_level(hit, at)
    return dict(
        m14=float((pred @ mass).mean()),
        joint=float(((pred & loc) @ mass).mean()),
        micro=int(alarm.sum()),
        fp=int(report[neg].sum()),
        localized=int((by_level(hit, depth[tiny]) & alarm).sum()),
    )


def main():
    root = read(parents()[0])
    base = read(root["source"])["index"]
    details = []
    for p, job in root["index"].items():
        expired()
        _, rows, h, g, ref, maps = load(job)
        maps.update(base_load(base[p])[-1])
        t = g["pos"][g["tiny"][g["pos"]]]
        n = g["neg"]
        mask = mask_cells([rows[i] for i in t], 14) > 0
        inputs = {}
        for arm in POLICIES:
            raw = {k: reduce(maps[arm, k], 2) for k in LEVELS}
            hit = {k: readpos(mask, top2(maps[arm, k][t])).any(1) for k in LEVELS}
            inputs[arm] = raw, hit
        train = np.arange(16)
        compare = (*PAIRS, ("peak256_at8", "single256_at8"))
        for role, ids in (("base", [-1]), ("fit", train), ("normal", n)):
            for i in ids:
                values = {}
                for arm, (raw, hit) in inputs.items():
                    values[arm] = stats(raw, train[train != i], t, n[n != i], hit)
                for arm, ctrl in compare:
                    details.append(
                        dict(
                            product=p,
                            id=rows[i]["id"] if i >= 0 else "",
                            arm=arm,
                            control=ctrl,
                            omit=role,
                            **{k: x - values[ctrl][k] for k, x in values[arm].items()}
                        )
                    )
    table("deletions.csv", details)
    summary = []
    for arm, ctrl in compare:
        for metric in ("m14", "joint", "micro", "fp", "localized"):
            macro = metric in ("m14", "joint")
            agg = np.mean if macro else np.sum
            subset = [r for r in details if r["arm"] == arm and r["control"] == ctrl]
            orig = {r["product"]: r[metric] for r in subset if r["omit"] == "base"}
            assert len(orig) == 6
            base = agg(list(orig.values()))
            loo = [agg([v for q, v in orig.items() if q != p]) for p in orig]
            result = dict(
                arm=arm,
                control=ctrl,
                metric=metric,
                delta=base,
                no_product_min=min(loo),
                no_product_max=max(loo),
            )
            for role in ("fit", "normal"):
                if role == "normal" and not macro:
                    continue
                # Vary one product's omitted workpiece at a time.
                diffs = [
                    base + (r[metric] - orig[r["product"]]) / (6 if macro else 1)
                    for r in subset
                    if r["omit"] == role
                ]
                result[role + "_min"] = min(diffs)
                result[role + "_max"] = max(diffs)
                result[role + "_n"] = len(diffs)
                result[role + "_positive"] = int(np.sum(np.array(diffs) > 1.0e-10))
            summary.append(result)
    table("summary.csv", summary)
    save(
        "summary.json",
        dict(arms=POLICIES, rows=len(details), m=14, fit="16 and one omitted; shared across arms"),
    )


if __name__ == "__main__":
    main()
