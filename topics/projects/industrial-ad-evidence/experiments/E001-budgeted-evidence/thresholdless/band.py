"""DINO16. A threshold-independent real score from a selectively opened tower.

A score that spans a new threshold after calibration must work without
access to the calibration cut at routing time. We consider strict lower
and inclusive upper boundaries. For a compressed interior, also measure
the cost of preserving the order of all 3 bands relative to one another.
No calibration data is read. The provisional threshold is a diagnostic.
"""
import numpy as np
from common import OUT, expired, save
from contrast.score import P
from decision.counterfactual import distribution, exact
from peakspace.pair import load
from scale.score import alerts
from scorecard import parents, read, table, metric, dump_metrics
from smalltower.pairs import formula, gate, summarize
from smalltower.view_quality import BASE
from thresholdless.random_rank import shuffled

LEVELS = {"x0": 0., "x05": .5, "x1": 1., "q75": .75, "q875": .875}
MEAN = "auc_all m14 roc05 roc05_all m14_hit m14_perm m14_perm_hit delta gain_perm".split()


def bands(x):
    """Return (name, lower, upper). Boundaries fixed before the next item."""
    train = x[:16]
    for name, v in LEVELS.items():
        q = name.startswith("q")
        lo = float(np.quantile(train, v)) if q else v
        hi = float(max(train)) + 1.5 if q else lo + 3.
        yield name + ".band", lo, hi
        yield name + ".risk", lo, None


def readout(x, y, mode, lo=None, hi=None):
    if mode == "head":
        return x
    if mode == "tail":
        return y
    if mode == "bounded":
        return formula(x, y, "r15")
    z = .5 * (x+y)
    if mode == "mean":
        return z
    assert lo is not None
    if mode == "order":
        if hi is None:
            return lo + np.logaddexp(0., z-lo)
        center, radius = (hi+lo)/2, (hi-lo)/2
        return center + radius * (2/np.pi) * np.arctan(.5*np.pi*(z-center)/radius)
    if mode == "smooth":
        # At a boundary the read has zero effect. Outside the band
        # the weight is 0 even if an assigned second look was made.
        w = np.minimum(1., np.maximum(0., x-lo))
        if hi is not None:
            w = np.minimum(w, np.maximum(0., hi-x))
        return x + w * (z-x)
    raise KeyError(mode)


def proposed(x, y):
    for name, lo, hi in bands(x):
        use = (x > lo)
        if hi is not None:
            use &= (x <= hi)
        for mode in ("mean", "bounded", "order", "smooth"):
            s = readout(x, y, mode, lo, hi)
            online = x.copy()
            online[use] = readout(x[use], y[use], mode, lo, hi)
            assert np.array_equal(online, np.where(use, s, x))
            if mode == "order":
                assert np.all(s[use] > lo)
                if hi is not None:
                    assert np.all(s[use] < hi)
                mean = (x[use]+y[use])/2
                assert np.array_equal(s[use].argsort(), mean.argsort())
            yield name+"."+mode, use, s, lo, hi


def record(x, tail, use, loc, rows, g, base, lo, hi):
    n = len(rows)
    pos, neg = g["pos"], g["neg"]
    micro = pos[g["tiny"][pos]]
    s = np.where(use, tail, x)
    info, flag, beats, pm = summarize(s, g, rows)
    threshold = info["cut"]
    points = np.where(use[micro], loc[1], loc[0])
    other, old, oldbeats, oldpm = base
    both = alerts(beats & oldbeats, 14)
    mat = np.stack([x, tail], axis=-1)
    hist = lambda sl: np.bincount(use[sl].astype(int), minlength=2)
    count = hist(slice(16,n))
    fit = hist(slice(16))
    cuts, ways = distribution(mat[:16], fit)
    fixed = exact(mat, count, np.array([threshold]), np.ones(1))
    changed = exact(mat, count, cuts, ways)
    shuffle = shuffled(mat[16:n], n-16, neg-16, micro-16, count[1])
    info.update(lo=lo, hi=hi, calls=count[1], fit_calls=fit[1],
                normal_calls=use[neg].sum(), tiny_calls=use[micro].sum(),
                hit=points.sum(), alert_hit=(points & flag[micro]).sum(),
                m14_hit=(pm*points).mean(), m14_perm=shuffle.sum(1).mean(),
                m14_perm_hit=(shuffle*np.stack(loc, axis=1)).sum(1).mean(),
                gain_perm=pm.mean()-shuffle.sum(1).mean(), delta=pm.mean()-oldpm.mean(),
                rank_up=(pm-both).sum(), rank_down=(oldpm-both).sum(),
                micro_up=(flag[micro] & ~old[micro]).sum(), micro_down=(old[micro] & ~flag[micro]).sum(),
                fp_up=(flag[neg] & ~old[neg]).sum(), fp_down=(old[neg] & ~flag[neg]).sum(),
                jump_low=((s[16:n] <= lo) & use[16:n]).sum() if lo is not None else 0,
                jump_high=((s[16:n] > hi) & use[16:n]).sum() if hi is not None else 0)
    for k, ix in (("micro",micro), ("fp",neg), ("tp",pos)):
        info[k+"_fixed"] = fixed[ix].sum()
        info[k+"_refit"] = changed[ix].sum()
    return info, s, pm, shuffle


def study(job, quality, p):
    rows, h, g, micro, bank = load(job, p)
    a, b = bank[280, "g2"], bank[784, "far32"]
    x, y = a["z"], b["z"]
    loc = a["hit"], b["hit"]
    z = formula(x, y, "r15")
    base = summarize(z, g, rows)
    q = read(quality, p+".json")
    assert q["ids"] == [r["id"] for r in rows+h]
    np.testing.assert_allclose(z, q["records"][BASE]["scores"], atol=1.e-12, rtol=0)
    old = gate(x, max(z[:16]), "r15")
    assert np.flatnonzero(old).tolist() == q["records"][BASE]["call"]
    # Fixed controls include genuine all-read ranking; the old short-cut is
    # checked for its decision only. A fixed band at trainfit t is allowed
    # as long as band choice is frozen before the independent cut.
    yes = np.ones_like(old)
    t = max(z[:16])
    designs = [
        ("head", ~yes, x, None, None), ("tail", yes, y, None, None),
        ("full.mean", yes, (x+y)/2, None, None), ("full.bounded", yes, z, None, None),
        ("train.band.bounded", old, z, t-1.5, t+1.5),
        ("train.closed.bounded", old | (x+1.5 == t), z, t-1.5, t+1.5),
        ("train.band.mean", old, (x+y)/2, t-1.5, t+1.5),
        ("train.band.order", old, readout(x,y,"order",t-1.5,t+1.5), t-1.5,t+1.5),
        *proposed(x,y)]
    data = []
    raw = {}
    for name, use, tail, lo, hi in designs:
        expired()
        d, s, pm, shuffle = record(x, tail, use, loc, rows, g, base, lo, hi)
        if not use.any() or use.all():
            assert abs(d["gain_perm"]) < 1.e-12
        # An unrequested fit item can attain the maximum exactly at its
        # upper bound x+1.5 == t. Replacing it by x preserves the binary
        # decision at t but may reduce the fitted maximum. Track both.
        d["cut_changed"] = int(d["cut"] != t)
        d["vs_original_cut"] = ((s[16:len(rows)]>t) != (s[16:len(rows)]>d["cut"])).sum()
        d["fit_ceiling_ties"] = ((x[:16]+1.5==t) & (z[:16]==t) & ~use[:16]).sum()
        if name in ("train.band.bounded", "train.closed.bounded"):
            assert d["cut"] <= t and np.array_equal(s>t, z>t)
            if d["cut"] < t:
                assert d["fit_ceiling_ties"] > 0 and name == "train.band.bounded"
        for item, value in (("score",s),("call",use),("prob",pm),("shuffled",shuffle)):
            raw[name+"."+item] = value
        data.append(dict(arm=name, product=p, **d))
    save(p+".json", dict(ids=q["ids"],tiny=micro.tolist(), old=t))
    np.savez_compressed(OUT/(p+".npz"), **raw)
    return data


def aggregate(data):
    out = []
    for name in dict.fromkeys(d["arm"] for d in data):
        part = [r for r in data if r["arm"] == name]
        assert [r["product"] for r in part] == list(P)
        item = dict(arm=name)
        for k in part[0]:
            if k in ("arm","product","cut","lo","hi"):
                continue
            x = np.array([r[k] for r in part])
            item[k] = x.mean() if k in MEAN else x.sum()
            if k in ("delta","gain_perm"):
                loo = (x.sum()-x)/(len(P)-1)
                item[k+"_min"] = loo.min()
                item[k+"_max"] = loo.max()
        out.append(item)
    return out


def main():
    d9, quality = parents()[:2]
    by = [r for p in P for r in study(d9,quality,p)]
    macro = aggregate(by)
    table("by.csv", by)
    table("macro.csv", macro)
    dump_metrics([metric("DINO16","six-dev",r["arm"],"m14",r["m14"],"ratio","macro.csv") for r in macro])
    save("summary.json",dict(d9=d9,quality=quality,products=P,arms=len(macro),
        provisional="max 16 trainfit. Neither future calibration nor its cut is used.",
        perm="Exact E over fixed product-wise call counts assigned uniformly without replacement.",
        ranking="m=14 drawn uniformly within product jointly with exact permutation, empirical dev only.",
        shuffled="For order/smooth, range constraints also apply to counterfactual second reads.",
        costs="Calls count development requests only. Controls are observations, not timings.",
        base="All-read r15 ranking, with the same binary decision as the original early exit."))


if __name__ == "__main__":
    main()
