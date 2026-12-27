"""K33. Decode normal-score and normalization effects after an identical full B12."""

import numpy as np
from common import save
from earlywin.stage_space import STEPS, order_matrix
from earlywin.score import top2, readpos
from earlywin.width import load as base_load, FILL
from earlywin.taper import load
from earlywin.reversal import RULE, aggregate
from decision.sequence import reference, decisions
from evidence.policy import standard
from scale.score import alerts
from scorecard import parents, read, table
from vision.analyze import reduce

ARMS = ("mean256_at12", "peak256_at12", "fixed256_at12", "single256_at12")
TERMS = ("tiny_mask", "tiny_context", "normal_mask", "normal_context", "fit_mask", "fit_context")
COLS = ("m14", "micro", "fp", "all14", "tp")


def profile(early, source, rows, g):
    pos, neg = g["pos"], g["neg"]
    tiny = pos[g["tiny"][pos]]
    results = []
    for q, r, s in STEPS:
        raw = source[s].copy()
        raw[pos] = source[q][pos]
        raw[neg] = source[r][neg]
        z = {**early, 20: standard(raw)}
        score = reference(z, *RULE)
        t = score[:16].max()
        alert = score > t
        p = alerts(score[tiny, None] > score[neg], 14)
        results.append(
            [
                p.mean(),
                alert[tiny].sum(),
                alert[neg].sum(),
                alerts(score[pos, None] > score[neg], 14).mean(),
                alert[pos].sum(),
            ]
        )
    return np.array(results)


def main():
    k29, k32 = parents()[:2]
    root = read(k29)
    index = read(root["source"])["index"]
    assert read(k32)["rule"] == "tri12"
    matrix = order_matrix()
    records = []
    audit = []
    for p, job in root["index"].items():
        _, rows, h, g, ref, maps = load(job)
        full = base_load(index[p])[-1]
        early = {d: standard(reduce(full["full", d], 2)) for d in (8, 12)}
        pos, neg = g["pos"], g["neg"]
        suffix = full["full", 20]
        for arm in ARMS:
            for k in (8, 12):
                np.testing.assert_array_equal(maps[arm, k], full["full", k])
            current = maps[arm, 20]
            selected = current != FILL
            masked = np.where(selected, suffix, FILL)
            raw = [reduce(x, 2) for x in (suffix, masked, current)]
            v = profile(early, raw, rows, g)
            effects = matrix @ v
            np.testing.assert_allclose(effects.sum(0), v[-1] - v[0], atol=1.0e-11)
            for j, col in enumerate(COLS):
                records.append(
                    dict(
                        product=p,
                        arm=arm,
                        metric=col,
                        base=v[0, j],
                        masked=v[13, j],
                        target=v[-1, j],
                        **{field: effects[i, j] for i, field in enumerate(TERMS)}
                    )
                )
            baseline = reference({**early, 20: standard(raw[0])}, *RULE)
            altered = reference({**early, 20: standard(raw[-1])}, *RULE)
            top = readpos(selected, top2(suffix))
            for kind, ids in (("dev", neg), ("fit", np.arange(16))):
                maxima = ids[np.argsort(-baseline[ids], kind="stable")[:3]]
                for rank, i in enumerate(maxima):
                    audit.append(
                        dict(
                            product=p,
                            arm=arm,
                            role=kind,
                            rank=rank + 1,
                            id=rows[i]["id"],
                            original_peak_kept=int(top[i, 0]),
                            both_kept=int(top[i].all()),
                            raw20=raw[0][i],
                            masked20=raw[1][i],
                            actual20=raw[2][i],
                            score=baseline[i],
                            new_score=altered[i],
                            normal_max=baseline[ids].max(),
                            new_normal_max=altered[ids].max(),
                        )
                    )
    total = []
    for arm in ARMS:
        for col in COLS:
            parts = [r for r in records if r["arm"] == arm and r["metric"] == col]
            assert len(parts) == 6
            agg = np.mean if col in ("m14", "all14") else np.sum
            q = {k: float(agg([r[k] for r in parts])) for k in ("base", "masked", "target", *TERMS)}
            total.append(dict(arm=arm, metric=col, **q))
    table("summary.csv", total)
    table("products.csv", records)
    table("normal.csv", audit)
    save(
        "summary.json",
        dict(
            arms=ARMS,
            comparisons=27,
            orders=90,
            factors="Ordered full score, full restricted to support, real suffix. Separately for visible anomalies, normal dev and trainfit.",
        ),
    )


if __name__ == "__main__":
    main()
