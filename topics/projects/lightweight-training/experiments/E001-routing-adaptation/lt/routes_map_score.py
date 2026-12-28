"""Four blocked folds on training workpieces. No thresholds fitted on held-out products."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .routes_map_extract import panel


def folds(rows):
    def key(c):
        return hashlib.sha256(("map-fold-v1/42/" + c).encode()).hexdigest()
    products = sorted({r["category"] for r in rows}, key=key)
    assert len(products) == 24
    block = {p: i % 4 for i, p in enumerate(products)}
    owner = {}
    for r in rows:
        for g in (r["group_id"], r["support_group_ids"][0]):
            assert owner.setdefault(g, block[r["category"]]) == block[r["category"]]
    return np.array([block[r["category"]] for r in rows])


def auc(pos, neg):
    if not (len(pos) and len(neg)):
        return None
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + .5*(d == 0).sum()) / d.size)


def fields(values):
    # A localization prediction is the quadrant containing the strongest cell.
    pos = values.argmax(1)
    loc = (pos//16 >= 8)*2 + (pos%16 >= 8)
    ranked = np.sort(values, axis=1)
    top = ranked[:, -2:].mean(1)
    background = ranked[:, 230]
    return loc, {"top": top, "contrast": top-background, "ratio": top/(background+1e-6)}


def evaluate(rows, maps):
    vis = np.array([r["visibility"] for r in rows])
    codes = np.array([r["code"] for r in rows])
    loc = {"upper-left": 0, "upper-right": 1, "lower-left": 2, "lower-right": 3,
           "no-visible-defect": -1}
    truths = np.array([loc[r["loc"]] for r in rows])
    category = np.array([r["category"] for r in rows])
    camera = np.array([r["camera"] for r in rows])
    pos = vis == "visible"
    small = np.array([0 < r["mask_pixels"] <= 1048 for r in rows])
    assert np.array_equal(pos, truths >= 0)
    fold = folds(rows)
    groups = [category == p for p in sorted(set(category))]
    pairs = [g & (camera == c) for g in groups for c in sorted(set(camera))]

    def score(y, x, idx):
        p, n = pos & idx, ~pos & idx
        within = [auc(x[p & g], x[n & g]) for g in groups if (g & idx).any()]
        pair_auc = [auc(x[p & g], x[n & g]) for g in pairs if (p & g).any() and (n & g).any()]
        return dict(auc=auc(x[p], x[n]), normal=auc(x[p], x[n & (vis == "normal")]),
                    invisible=auc(x[p], x[n & (vis == "invisible")]), product=float(np.mean(within)),
                    camera=float(np.mean(pair_auc)), camera_groups=len(pair_auc),
                    positives=int(p.sum()), negatives=int(n.sum()), loc=int((y[p] == truths[p]).sum()))

    def detail(y, x, base):
        all_true = np.ones(len(rows), bool)
        out = score(y, x, all_true)
        out["folds"] = []
        alerts = np.zeros(len(rows), bool)
        for f in range(4):
            test = fold == f
            train_neg = x[~test & ~pos]
            cutoff = np.quantile(train_neg, .90, method="higher")
            alerts[test] = x[test] > cutoff
            out["folds"].append(dict(score(y, x, test), cut=float(cutoff)))
        out.update(tp=int((alerts & pos).sum()), fp_normal=int((alerts & (vis == "normal")).sum()),
                   fp_invisible=int((alerts & (vis == "invisible")).sum()), slices={})
        for code in [*sorted(set(codes[pos])), "tiny", "all"]:
            sel = pos & (small if code == "tiny" else True if code == "all" else codes == code)
            hit = y == truths
            base_hit = base == truths
            out["slices"][code] = dict(n=int(sel.sum()), loc=int((sel & hit).sum()),
                rescued=int((sel & hit & ~base_hit).sum()), lost=int((sel & ~hit & base_hit).sum()),
                auc=auc(x[sel], x[~pos]), tp=int((sel & alerts).sum()))
        return out

    names = list(maps[0])
    assert all(list(m) == names for m in maps)
    results, methods = {}, {}
    for name in names:
        arr = np.array([m[name] for m in maps], dtype=np.float32)
        assert arr.shape == (len(rows), 256) and np.isfinite(arr).all()
        y, conf = fields(arr)
        for agg, x in conf.items():
            methods[name + "." + agg] = (y, x)
    base = methods["global.top" if "global.top" in methods else "wide.top"][0]
    for arm, (y, x) in methods.items():
        results[arm] = detail(y, x, base)
    # Choose a method on three products folds, report agreement only on the fourth.
    for f in range(4):
        def utility(name):
            m = score(*methods[name], fold != f)
            return (m["product"] + m["loc"]/m["positives"] + m["auc"])/3
        best = max(methods, key=utility)
        results[best]["folds"][f]["selected"] = True
    return dict(products={r["category"]: int(fold[i]) for i, r in enumerate(rows)}, methods=results)


def main(source, out):
    rows = panel()
    maps = []
    with source.open() as stream:
        for row, line in zip(rows, stream, strict=True):
            item = json.loads(line)
            assert (item["view"], item["group"]) == (row["view_id"], row["group_id"])
            maps.append(item["maps"])
    result = evaluate(rows, maps)
    result["maps_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for name, m in result["methods"].items():
        print(f'{name:25} {m["auc"]:.4f} {m["product"]:.4f} {m["camera"]:.4f} {m["loc"]} '
              f'{m["tp"]} {m["fp_normal"]}+{m["fp_invisible"]} '
              f'{[i for i, v in enumerate(m["folds"]) if v.get("selected")]}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.source, args.out)
