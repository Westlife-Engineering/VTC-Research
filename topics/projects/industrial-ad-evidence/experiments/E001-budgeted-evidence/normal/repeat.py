"""NORMAL2b. Crossed translation consistency and score-conditioned controls."""

from math import comb
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import OUT, expired, save, parent_file, sha
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups, mask_cells, mask_pixels
from normal.geometry import MOVES
from peakspace.peaks import select, get
from phasegrid.score import split
from rankgain.score import bands
from scorecard import parents, read, table
from smalltower.pairs import summarize
from smalltower.score import TAPS, load

REPS = 4096


def weight(dx):
    # Project moved screen scores onto source cells. Normalize surviving support at borders.
    a = 14 * np.arange(20)
    left = np.maximum(a[:, None] + dx, a)
    right = np.minimum(a[:, None] + dx + 14, a + 14)
    span = (right - left).clip(0)
    assert span.sum() == 280 - abs(dx)
    return span / span.sum(1, keepdims=True)


def moved_mask(rows, dx, dy):
    result = []
    lost = 0
    for row in rows:
        y, x = mask_pixels(row["mask_path"], row["mask_sha256"])
        x = ((2 * x + 1) * 280 + dx * 2048) // (2048 * 14)
        y = ((2 * y + 1) * 280 + dy * 2048) // (2048 * 14)
        inside = (y >= 0) & (x >= 0) & (x < 20) & (y < 20)
        result.append(np.bincount(y[inside] * 20 + x[inside], minlength=400))
        lost += int((~inside).sum())
    return np.stack(result) > 0, lost


def paired(raw, micro, neg):
    z = standard(raw)
    cost = np.abs(z[micro, None] - z[neg])
    a, b = linear_sum_assignment(np.where(cost <= 0.25, cost, 1.0e4))
    keep = cost[a, b] <= 0.25
    return micro[a[keep]], neg[b[keep]]


def permutations(raw, g, n, p):
    # One order per product, shared across all arms.
    base = raw[16:n]
    segment = bands(base)
    rng = np.random.default_rng(int(sha(("NORMAL2/" + p).encode())[:12], 16))
    index = np.empty((REPS, len(base)), np.int32)
    for k in np.unique(segment):
        ids = np.flatnonzero(segment == k)
        index[:, ids] = ids[np.argsort(rng.random((REPS, len(ids))), axis=1)]
    tiny = g["pos"][g["tiny"][g["pos"]]] - 16
    neg = g["neg"] - 16
    count = len(neg)
    lut = np.array([comb(i, 14) / comb(count, 14) for i in range(count + 1)])

    def reward(y):
        return lut[(y[:, tiny, None] > y[:, None, neg]).sum(2)].mean(1)

    def evaluate(s):
        diff = s[16:n] - base
        totals = np.bincount(segment, weights=diff)[segment]
        denom = np.bincount(segment)[segment]
        loo = (totals - diff) / (denom - 1)
        return reward(base + diff[index]), reward((base + loo)[None])[0]

    return evaluate


def process(job, cfg, p):
    rows, h, g, ref = groups(p)
    info = read(cfg["base"], p + ".json")
    assert info["ids"] == [r["id"] for r in rows + h]
    a = np.load(parent_file(job, p + ".npy"))
    assert a.shape == (len(rows + h), 4, 5, 400)
    raw = split(a[:, 0, 0].reshape(-1, 100, 4), 280)
    original = select(raw, 20, "g2")
    maskrows = [rows[i] for i in g["pos"] if g["tiny"][i]]
    micro = g["pos"][g["tiny"][g["pos"]]]
    neg = g["neg"]
    mask = mask_cells(maskrows, 20) > 0
    np.testing.assert_array_equal(mask, moved_mask(maskrows, 0, 0)[0])
    true = get(mask, original.positions[micro]).any(1)
    base = original.score
    head = base > base[:16].max()
    y, n = paired(base, micro, neg)
    common = standard(base)
    audit = permutations(base, g, len(rows), p)
    report = []
    pairs = []
    motion = []
    output = {}
    permutations_store = {}

    def compare(name, mode, s, found):
        stats, flag, _, m = summarize(s, g, rows)
        vals = dict(product=p, arm=name, mode=mode, **stats)
        near = ((s[g["ix"]] - s[len(rows) :])[g["close"]] > 0).sum()
        vals.update(
            near=near,
            added=(flag[micro] & ~head[micro]).sum(),
            lost=(~flag[micro] & head[micro]).sum(),
            fp_on=(flag[neg] & ~head[neg]).sum(),
            fp_off=(~flag[neg] & head[neg]).sum(),
        )
        if found is not None:
            vals.update(hit=found.sum(), alert_hit=(found & flag[micro]).sum(), joint=(m * found).mean())
        key = f"{name}.{mode}"
        if mode in ("fixed", "fused", "each", "screen"):
            shuffled, loo = audit(s)
            vals.update(shuffle=shuffled.mean(), loo=loo)
            permutations_store[key] = shuffled
        report.append(vals)
        output[key] = s

    compare("original", "single", base, true)
    run = read(cfg["curves"])["index"][p]["588"]
    assert read(run, "design.json")["ids"] == info["ids"]
    fixed = select(split(load(run, "half", 588)[:, TAPS.index(12), 2], 588), 42, "g2")
    compare("588", "single", fixed.score, get(mask_cells(maskrows, 42), fixed.positions[micro]).any(1))
    for k, name in enumerate(cfg["keys"]):
        expired()
        vectors = []
        scores = []
        tracked = []
        coverage = []
        same = []
        screens = []
        captures = []
        for j, (dx, dy) in enumerate(MOVES):
            if name == "reference":
                dx = dy = 0
            z = split(a[:, k, j + 1].reshape(-1, 100, 4), 280)
            new = select(z, 20, "g2")
            yy = weight(dy)
            xx = weight(dx)
            v = (yy @ z.reshape(-1, 20, 20) @ xx.T).reshape(len(base), -1)
            hit, lost = moved_mask(maskrows, dx, dy)
            actual = get(hit, new.positions[micro]).any(1)
            old = original.positions
            both = (
                yy[old[:, :, None] // 20, new.positions[:, None, :] // 20]
                * xx[old[:, :, None] % 20, new.positions[:, None, :] % 20]
            )
            cover = both.sum(2).mean(1)
            assert cover.max() <= 1 + 1e-12
            vectors.append(v)
            screens.append(z)
            scores.append(new.score)
            tracked.append(get(v, old).mean(1))
            coverage.append(cover)
            same.append((old[:, :, None] == new.positions[:, None, :]).any(2).mean(1))
            captures.append(actual)
            motion.append(
                dict(
                    product=p,
                    arm=name,
                    direction=j,
                    n=len(micro),
                    hit=actual.sum(),
                    lost_pixels=lost,
                    miss_to_hit=(actual & ~true).sum(),
                    hit_to_miss=(~actual & true).sum(),
                )
            )
        data = np.mean([raw, *vectors], 0)
        screen = np.mean(np.array([raw, *screens], dtype=float), 0)
        fused = select(data, 20, "g2")
        view = select(screen, 20, "g2")
        observed = np.stack(scores).mean(0)
        fixed = np.stack(tracked).mean(0)
        cover = np.stack(coverage).mean(0)
        stable = np.stack(same).mean(0)
        compare(name, "fixed", (base + 4 * fixed) / 5, true)
        compare(name, "fused", fused.score, get(mask, fused.positions[micro]).any(1))
        # Screen-fixed score deliberately keeps grid indices; its location is not a physical consensus.
        compare(name, "screen", view.score, None)
        compare(name, "each", (base + 4 * observed) / 5, None)
        output[name + ".moved"] = np.stack(scores)
        output[name + ".coverage"] = np.stack(coverage)
        output[name + ".captures"] = np.stack(captures)
        output[name + ".fused_positions"] = fused.positions
        for field, arr in (
            ("physical_retained", fixed / base),
            ("reselected", observed / base),
            ("overlap", cover),
            ("screen_overlap", stable),
        ):
            use = arr[y] - arr[n]
            pairs.append(
                dict(
                    product=p,
                    arm=name,
                    field=field,
                    count=len(y),
                    gap=np.abs(common[y] - common[n]).sum(),
                    signed=(common[y] - common[n]).sum(),
                    pos=arr[y].sum(),
                    neg=arr[n].sum(),
                    win=(use > 1e-12).sum(),
                    tie=(np.abs(use) <= 1e-12).sum(),
                    total_pos=arr[micro].sum(),
                    total_neg=arr[neg].sum(),
                    n_pos=len(micro),
                    n_neg=len(neg),
                )
            )
    np.savez_compressed(OUT / (p + ".npz"), **output, tiny=y, normal=n)
    return report, pairs, motion, permutations_store


def main():
    job = parents()[0]
    cfg = read(job)
    assert cfg["moves"] == [list(m) for m in MOVES]
    results = []
    matches = []
    motions = []
    perm = []
    for p in P:
        a, b, c, d = process(job, cfg, p)
        results.extend(a)
        matches.extend(b)
        motions.extend(c)
        perm.append(d)
        print(p, flush=True)
    table("products.csv", results)
    table("pairs.csv", matches)
    table("motion.csv", motions)
    macro = []
    for r in results:
        if r["product"] != P[0]:
            continue
        key = r["arm"] + "." + r["mode"]
        v = [x for x in results if x["arm"] == r["arm"] and x["mode"] == r["mode"]]
        assert len(v) == 6
        w = dict(arm=r["arm"], mode=r["mode"])
        for k in r:
            if k not in w and k not in ("product", "cut"):
                w[k] = (
                    np.mean
                    if k in ("joint", "m14", "roc05", "roc05_all", "auc_all", "shuffle", "loo")
                    else np.sum
                )([x[k] for x in v])
        if key in perm[0]:
            vals = np.stack([x[key] for x in perm]).mean(0)
            w.update(
                lower=np.quantile(vals, 0.025),
                upper=np.quantile(vals, 0.975),
                ge=(1 + (vals >= w["m14"] - 1.0e-12).sum()) / (1 + len(vals)),
            )
        macro.append(w)
    table("macro.csv", macro)
    out = []
    for r in matches:
        if r["product"] != P[0]:
            continue
        v = [x for x in matches if x["arm"] == r["arm"] and x["field"] == r["field"]]
        w = dict(arm=r["arm"], field=r["field"])
        for k in r:
            if k not in w and k != "product":
                w[k] = sum(x[k] for x in v)
        for k in ("gap", "signed", "pos", "neg"):
            w[k] /= w["count"]
        for k in ("pos", "neg"):
            w["total_" + k] /= w["n_" + k]
        out.append(w)
    table("matched.csv", out)
    np.savez_compressed(OUT / "perms.npz", **{key: np.stack([v[key] for v in perm]) for key in perm[0]})
    save(
        "summary.json",
        dict(
            source=job,
            replicates=REPS,
            products=P,
            matching="Maximum cardinality then minimum absolute score gap, <=0.25 normal-fit SD, no reuse.",
            budget="5x280 positions 2000 vs 1x588 positions 1764; costs are not matched in wall time.",
        ),
    )


if __name__ == "__main__":
    main()
