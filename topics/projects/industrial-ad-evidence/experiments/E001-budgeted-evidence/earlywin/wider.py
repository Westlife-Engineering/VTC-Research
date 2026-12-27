"""K23. Separate contextual changes from admitting additional candidates as maxima."""

import numpy as np
from common import expired, save
from earlywin.width import load, DEPTHS, FILL
from earlywin.width_score import measure, standard
from evidence.verify import mask_cells
from scale.audit import effect, pooled
from scorecard import read, parents, table
from vision.analyze import reduce

PAIRS = ((256, 384), (384, 512), (512, 784), (256, 784))
STEPS = ("context", "peaks", "net")


def analyze(p, rows, g, counts, base, expanded, key, k):
    old = base != FILL
    extra = (expanded != FILL) & ~old
    assert np.all((expanded != FILL) >= old)
    middle = np.where(old, expanded, FILL)
    assert np.all(middle[old] == expanded[old])
    xs = (base, middle, expanded)
    stages = [measure(p, rows, g, counts, x, key, k) for x in xs]
    z = [reduce(x, 2) for x in xs]
    assert np.all(z[2] >= z[1])
    n = len(rows)
    pos, neg = g["pos"], g["neg"]
    tiny = pos[g["tiny"][pos]]
    visible = (old[pos] * counts).sum(1) > 0
    added = (extra[pos] * counts).sum(1) > 0
    category = np.select([visible & added, visible, added], ["both", "old", "new"], default="neither")
    # Common peak indices are compared against each map only after predictions freeze.
    vis = np.stack([standard(q, tiny, neg) for q in z])
    hit = np.stack([v[1]["hit"] for v in stages])
    delta = np.abs(base - middle)
    effects = []
    bins = []
    for step, (i, j) in zip(STEPS, ((0, 1), (1, 2), (0, 2)), strict=True):
        row = effect(stages[i], stages[j])
        cut = stages[0][0]["cut"]
        ctx = extra[np.arange(len(expanded)), expanded.argmax(1)]
        row.update(
            step=step,
            old_mae=float(delta[old].mean()),
            old_max=float(delta.max()),
            extra_tiny=int(ctx[tiny].sum()),
            extra_neg=int(ctx[neg].sum()),
            extra_hidden=int(ctx[n:].sum()),
            extra_positive=int(ctx[pos].sum()),
            fixed_tiny=int((z[j][tiny] > cut).sum() - (z[i][tiny] > cut).sum()),
            fixed_fp=int((z[j][neg] > cut).sum() - (z[i][neg] > cut).sum()),
            n_neg=len(neg),
            n_old_visible=int(visible.sum()),
            n_new_visible=int(added.sum()),
        )
        effects.append(row)
    for label in ("both", "old", "new", "neither"):
        use = category[g["tiny"][pos]] == label
        if not use.any():
            continue
        rec = dict(group=label, n=int(use.sum()))
        for j in range(3):
            rec["hit" + str(j)] = int(hit[j, use].sum())
            rec["m14_sum" + str(j)] = float(vis[j, use].sum())
            rec["joint" + str(j)] = float((hit[j, use] * vis[j, use]).sum())
        bins.append(rec)
    return effects, bins


def main():
    index = read(parents()[0])["index"]
    effects = {}
    bins = {}
    for p, job in index.items():
        expired()
        name, rows, h, g, ref, maps = load(job)
        assert p == name
        counts = mask_cells([rows[i] for i in g["pos"]], 14)
        for arm in ("mean", "fixed"):
            for lo, hi in PAIRS:
                a = arm + str(lo)
                b = arm + str(hi) if hi < 784 else "full"
                for k in DEPTHS:
                    key = dict(product=p, policy=arm, lo=lo, hi=hi, depth=k)
                    e, c = analyze(p, rows, g, counts, maps[a, k], maps[b, k], a, k)
                    for r in e:
                        effects.setdefault((arm, lo, hi, k, r["step"]), []).append({**key, **r})
                    for r in c:
                        bins.setdefault((arm, lo, hi, k, r["group"]), []).append({**key, **r})
    cols = ("policy", "lo", "hi", "depth")
    changes = []
    grouped = []
    for part in effects.values():
        out = pooled(part, cols + ("step",))
        for field in ("extra_tiny", "extra_neg", "extra_hidden", "extra_positive", "fixed_tiny", "fixed_fp"):
            out[field] = sum(r[field] for r in part)
        out["old_mae"] = float(np.mean([r["old_mae"] for r in part]))
        out["old_max"] = float(max(r["old_max"] for r in part))
        changes.append(out)
    for part in bins.values():
        rec = {k: part[0][k] for k in cols + ("group",)}
        for k in part[0]:
            if k not in rec and k != "product":
                rec[k] = sum(r[k] for r in part)
        grouped.append(rec)
    table("summary.csv", changes)
    table("bins.csv", grouped)
    table("products.csv", [r for part in effects.values() for r in part])
    table("per-group.csv", [r for part in bins.values() for r in part])
    save("summary.json", dict(pairs=PAIRS, steps=STEPS, transitions=len(changes), bins=len(grouped)))


if __name__ == "__main__":
    main()
