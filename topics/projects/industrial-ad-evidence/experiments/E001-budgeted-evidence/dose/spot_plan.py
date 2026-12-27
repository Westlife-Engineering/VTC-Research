"""DOSE8. Rebuild all displays using frozen classifiers before examining any masks."""

import numpy as np
from common import OUT, parent_file, save, read_jsonl
from scorecard import parents, read
from evidence.verify import groups
from contrast.score import P
from mapfusion.area import pixel_set

BASES = {
    "VH": "need.old.early",
    "mix": "need.mix.early",
    "wide": "wide.old.early",
    "588f": "588b12f.old.all",
    "784f": "784b12f.old.all",
}
LIVE = {"VH": "shape50.need", "mix": "mix", "wide": "shape50.wide", "588f": "588b12f"}
ARMS = (*BASES, "guardVH", "guardWide")


def main():
    coords, run, audit, fixed, rise = parents()[:5]
    assert (
        read(audit)["source"] == run
        and read(coords)["prior"] == audit
        and read(read(coords)["job"])["fixed"] == fixed
    )
    oracle = {
        (r["id"], r["arm"]): r
        for r in read_jsonl(parent_file(run, "latency.jsonl"))
        if r["phase"] == "forward"
    }
    with np.load(parent_file(rise, "plans.npz")) as f:
        cache = {k: f[k] for k in ("ids", "raw", "early", "sep")}
    lookup = {v: i for i, v in enumerate(cache["ids"])}
    summary = []
    for p in P:
        rows, h, g, refs = groups(p)
        dev = rows[16:]
        n = len(dev)
        ids = np.array([r["id"] for r in dev])
        ix = [lookup[v] for v in ids]
        with np.load(parent_file(coords, p + ".npz")) as f:
            loc = {k: f[k] for k in f}
        np.testing.assert_array_equal(loc["ids"], ids)
        with np.load(parent_file(fixed, p + ".npz")) as f:
            s = {k: f[k + ".score"][: len(rows)] for k in ("mean", "280b12", "588b12f", "784b12f")}
        np.testing.assert_allclose(s["280b12"][16:], cache["raw"][ix].mean(1), atol=1.0e-10, rtol=0)
        far = cache["sep"][ix] > 100
        early = cache["early"][ix]
        gap = np.ptp(cache["raw"][ix], axis=1)
        guard = far & early & (gap <= 1)
        np.testing.assert_array_equal(loc["280b12.far"], far)
        supports = np.full((n, len(ARMS), 2048), -1, np.int32)
        alerts = np.zeros((n, len(ARMS)), bool)
        calls = alerts.copy()
        for j, r in enumerate(dev):
            for k, name in enumerate(ARMS):
                arm = name
                if name in ("guardVH", "guardWide"):
                    arm = ("VH" if name == "guardVH" else "wide") if guard[j] else "mix"
                fixed_arm = arm in ("588f", "784f")
                score = s[arm[:3] + "b12f" if fixed_arm else "mean"]
                ok = score[16 + j] > score[:16].max()
                high = False
                if fixed_arm:
                    tag = arm[:3] + "b12f"
                    grid = int(tag[:3]) // 14 * 15
                else:
                    margin = s["280b12"][16 + j] - score[:16].max()
                    high = (-1.5 < margin <= 1.5) or (arm == "wide" and early[j] and far[j])
                    tag = "shape50" if high else "280b12"
                    grid = 840 if high else 300
                method = "mix" if tag == "280b12" and arm == "mix" else "old"
                pair = loc[tag + "." + method][j]
                if arm in LIVE:
                    prior = oracle[r["id"], LIVE[arm]]
                    assert prior["flag"] == ok and prior["called"] == high
                    assert prior["center"] == (pair.tolist() if ok else None)
                if ok:
                    supports[j, k] = pixel_set(pair, grid, 2048)
                alerts[j, k] = ok
                calls[j, k] = high
        np.savez_compressed(
            OUT / (p + ".npz"),
            ids=ids,
            supports=supports,
            alerts=alerts,
            calls=calls,
            far=far,
            early=early,
            guard=guard,
            gap=gap,
        )
        summary.append(
            dict(
                product=p,
                n=n,
                far=int(far.sum()),
                early=int(early.sum()),
                guard=int(guard.sum()),
                calls=calls.sum(0).tolist(),
                alerts=alerts.sum(0).tolist(),
            )
        )
    assert sum(z["n"] for z in summary) == 506
    save(
        "summary.json",
        dict(
            coords=coords,
            audit=audit,
            run=run,
            fixed=fixed,
            rise=rise,
            modes=ARMS,
            summary=summary,
            area=2048,
        ),
    )


if __name__ == "__main__":
    main()
