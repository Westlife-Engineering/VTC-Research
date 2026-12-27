"""S05. Fixed-mass, matched weight controls on saved S01 distance maps.

For area 1%, a maximizing square can place one horizontal and one vertical
edge on grid lines. In fifths of a cell its width is 7 or 12. Use integer
weights and one denominator for all four scores at each input scale.
"""
import csv
from itertools import product
import numpy as np
from common import expired, paired, parent_file, read_jsonl, save, sha
from contrast.lm_score import analyze
from contrast.score import P
from evidence.verify import groups
from scale.area import compact, top
from scale.score import alerts, D, S
from scorecard import dump_metrics, metric, parents, read, table

METHODS = ("free", "sorted", "local", "square")
STEPS = ("weights", "neighborhood", "geometry")
STAGES = ("small", "interp", "large")
ROUTES = {"scale": (0, 2), "upscale": (0, 1), "direct": (1, 2)}
MEANS = ("m14", "tiny_roc05", "auc_all", "all_roc05")
COUNTS = ("n_pos", "n_neg", "n_tiny", "tp", "micro", "fp", "n", "win", "tie")
FLIPS = ("tiny_up", "tiny_down", "neg_up", "neg_down", "win_up", "win_down")


def heatmaps(run, p, size, side, refs, order):
    cfg = read(run, "design.json")
    assert (cfg["product"], cfg["model"], cfg["side"]) == (p, size, side)
    assert cfg["sources"] == list(S) and cfg["taps"] == list(D) and cfg["radii"] == [0, 1, 2]
    assert cfg["refs"] == [r["id"] for r in refs]
    records = read_jsonl(parent_file(run, "predictions.jsonl"))
    paired(records, order)
    x = np.load(parent_file(run, "maps.npy"), allow_pickle=False)
    assert x.shape == (len(order), 2, 2, len(D), 3, (side//28)**2)
    assert np.isfinite(x).all() and x.dtype == np.float32
    assert all(r["sha"] == sha(y.tobytes()) for r, y in zip(records, x, strict=True))
    return x


def readouts(x, grid):
    assert grid in (14, 24) and x.shape[1] == grid**2
    a = np.array([5]*(grid//10) + [2])
    n = len(a)
    denom = int(a.sum())**2
    assert denom == grid**2//4
    w = np.sort(np.outer(a, a).ravel())[::-1].copy()
    wt = np.zeros(n*n)
    wt[:denom//25] = 25
    wt[denom//25] = denom % 25
    assert np.all(np.cumsum(wt) >= np.cumsum(w)) and w.sum() == wt.sum() == denom
    y = x.astype(float)
    peaks = np.sort(y, axis=-1)[:, ::-1][:, :n*n]
    free = (peaks @ wt)/denom
    glob = (peaks @ w)/denom
    regions = np.lib.stride_tricks.sliding_window_view(y.reshape(-1, grid, grid), (n, n), axis=(1, 2))
    r = regions.reshape(len(y), -1, n*n)
    local = (np.sort(r, axis=-1)[..., ::-1] @ w).max(1)/denom
    masks = np.stack([np.outer(i, j).ravel() for i, j in product((a, a[::-1]), repeat=2)])
    assert np.all(np.sort(masks, axis=1)[:, ::-1] == w)
    square = (r @ masks.T).max((1, 2))/denom
    stacked = np.stack([free, glob, local, square])
    assert np.isfinite(stacked).all() and np.max(np.diff(stacked, axis=0)) <= 1e-12
    prev = [top(x, grid**2*.01)[0], compact(x, grid, .01)[0]]
    errors = [float(abs(a-b).max()) for a, b in zip((free, square), prev, strict=True)]
    assert max(errors) < 1e-11
    return stacked, errors


def evaluate(z, g, n):
    pos, neg = g["pos"], g["neg"]
    tiny = pos[g["tiny"][pos]]
    d = analyze(z, g, n)
    d["m14"] = alerts(z[tiny, None] > z[neg], 14).mean()
    out = {k: d[k] for k in MEANS+COUNTS}
    out.update(cut=d["cut"], normal_ties=len(neg)-len(np.unique(z[neg])))
    decisions = (z[tiny] > d["cut"], z[neg] > d["cut"], z[g["ix"]] > z[n:])
    assert [int(i.sum()) for i in decisions] == [d[k] for k in ("micro", "fp", "win")]
    return out, decisions


def diff(a, b):
    delta = {k: b[0][k]-a[0][k] for k in MEANS+("micro", "fp", "tp", "win")}
    for key, q, r in zip(("tiny", "neg", "win"), a[1], b[1], strict=True):
        delta[key+"_up"] = int((~q & r).sum())
        delta[key+"_down"] = int((q & ~r).sum())
    return delta


def summary(arms, by, fields, sensitivity=False):
    groups = {}
    for d in arms:
        groups.setdefault(tuple(d[k] for k in by), []).append(d)
    out = []
    for label, q in groups.items():
        assert len(q) == len(P) and {v["product"] for v in q} == set(P)
        row = dict(zip(by, label, strict=True))
        for k in fields:
            v = np.array([r[k] for r in q])
            row[k] = v.mean() if k in MEANS else int(v.sum())
            if sensitivity and k in ("m14", "tiny_roc05"):
                drop = (v.sum()-v)/5
                row[k+"_min"] = drop.min()
                row[k+"_max"] = drop.max()
                row[k+"_positive"] = int(sum(v > 1e-12))
                row[k+"_zero"] = int(sum(abs(v) <= 1e-12))
        out.append(row)
    return out


def main():
    root, old, initial = parents()
    idx = read(root)["index"]
    assert read(old)["root"] == root
    with parent_file(old, "product.csv").open() as f:
        prior = {(r["product"], r["arm"]): r for r in csv.DictReader(f)}
    output, changes, interactions = [], [], []
    checked, count, maxerr = 0, 0, np.zeros(2)
    for model, p in product(("3B", "7B"), P):
        rows, h, g, refs = groups(p)
        assert len(rows) == 16+len(g["pos"])+len(g["neg"])
        order = rows+h
        data, scores = {}, {}
        for side in S:
            expired()
            x = heatmaps(idx[p][model][str(side)], p, model, side, refs, order)
            for j, depth in enumerate(D):
                for source in (S if side == 672 else [392]):
                    i = S.index(source)
                    stage = "small" if side == 392 else ("interp" if source == 392 else "large")
                    y, err = readouts(x[:, i, i, j, 1], side//28)
                    maxerr = np.maximum(maxerr, err)
                    count += len(y.T)
                    for k, method in enumerate(METHODS):
                        v, flags = evaluate(y[k], g, len(rows))
                        if method in ("free", "square"):
                            name = f"{model}.b{depth}.g{side}.src{source}.{method}100"
                            target = prior[p, name]
                            for col in COUNTS+MEANS+("cut",):
                                assert abs(v[col]-float(target[col])) < 1e-11, (p, name, col)
                            checked += 1
                        scores[f"{stage}.b{depth}.{method}"] = y[k].tolist()
                        data[depth, stage, method] = (v, flags)
                        output.append(dict(model=model, depth=depth, product=p, stage=stage, method=method, **v))
            del x
        save(f"{model}-{p}.json", dict(ids=[r["id"] for r in order], scores=scores))
        for d in D:
            meta = dict(product=p, model=model, depth=d)
            for path, (l, r) in ROUTES.items():
                delta = []
                for method in METHODS:
                    z = diff(data[d, STAGES[l], method], data[d, STAGES[r], method])
                    changes.append(dict(**meta, path=path, method=method, **z))
                    delta.append(z)
                for k, step in enumerate(STEPS):
                    terms = {a: delta[k+1][a]-delta[k][a] for a in MEANS+("micro", "fp", "tp", "win")}
                    interactions.append(dict(**meta, path=path, step=step, **terms))
                for m in MEANS:
                    assert abs(sum(q[m] for q in interactions[-3:]) - (delta[-1][m]-delta[0][m])) < 1e-11
            for stage in STAGES:
                for k, step in enumerate(STEPS):
                    z = diff(data[d, stage, METHODS[k]], data[d, stage, METHODS[k+1]])
                    changes.append(dict(**meta, path=stage, method=step, **z))
        print(model, p, checked, maxerr, flush=True)
    assert (checked, count) == (216, 774*18)
    macro = summary(output, ("model","depth","stage","method"), MEANS+COUNTS)
    for r in macro:
        assert (r["n_pos"], r["n_neg"], r["n_tiny"], r["n"]) == (275, 231, 213, 172)
    fields = MEANS+("micro", "fp", "tp", "win")
    effects = summary(changes, ("model","depth","path","method"), fields+FLIPS, True)
    splits = summary(interactions, ("model","depth","path","step"), fields, True)
    for name, rows in [("product",output),("macro",macro),("changes",changes),("effects",effects),
                       ("parts",interactions),("shifts",splits)]:
        with parent_file(initial, "matched-"+name+".csv").open() as f:
            before = list(csv.DictReader(f))
        for prev, curr in zip(before, rows, strict=True):
            for k, v in prev.items():
                if not k.endswith("_positive"):
                    assert v == str(curr[k]), (name, k, v, curr[k])
        table("matched-"+name+".csv", rows)
    items = []
    for d in splits:
        if d["depth"] == 20 and d["path"] == "scale":
            arm = d["model"]+"."+d["step"]
            print(arm, d["m14"], d["m14_min"], d["m14_max"])
            items.append(metric("S05","six-dev",arm,"m14_interaction",d["m14"],"fraction","matched-shifts.csv"))
    dump_metrics(items)
    save("summary.json", dict(root=root, old=old, initial=initial, tolerance=1e-12, endpoint_rows=checked, maps=count, errors=maxerr.tolist(),
         models=["3B","7B"], layers=D, products=P, methods=METHODS, stages=STAGES,
         area=.01, weights={"392":[5,2], "672":[5,5,2]}, keys=STEPS, paths=ROUTES,
         interpretation="Each step measures the change in the path difference, later method minus earlier.",
         units="Means by product, counts summed. Conditional leave-one-product-out. No new calibration."))


if __name__ == "__main__":
    main()
