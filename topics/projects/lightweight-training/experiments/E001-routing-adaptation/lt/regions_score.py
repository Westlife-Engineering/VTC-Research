"""Score out-of-product predictions only after fitting, without masks or auxiliary labels."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path

import numpy as np

from .routes_map_extract import panel
from .routes_map_score import folds, auc
from .regions_probe import labels, TYPES


def _products(product, block):
    rng = np.random.default_rng(42)
    order = np.unique(product)
    sample = []
    for f in range(4):
        ids = np.flatnonzero([np.all(block[product==p]==f) for p in order])
        assert len(ids)==6
        sample.append(rng.choice(ids,(10000,len(ids))))
    return order, np.column_stack(sample)


def _paired(first, second, mask, product, setup):
    names, draws = setup
    diff = first.astype(float)-second
    sizes = np.array([(mask & (product==p)).sum() for p in names])
    sums = np.array([diff[mask & (product==p)].sum() for p in names])
    sampled = sums[draws].sum(1)/sizes[draws].sum(1)
    return dict(n=int(mask.sum()), up=int(((diff>0)&mask).sum()), down=int(((diff<0)&mask).sum()),
                product_wins=int((sums>0).sum()), product_losses=int((sums<0).sum()),
                delta=float(diff[mask].mean()), ci=np.percentile(sampled, [2.5,97.5]).tolist())


def _within(pred, y, strata, mask):
    """Per-case expected accuracy after permuting predictions within the evaluation stratum."""
    expected = np.zeros(len(pred))
    for s in np.unique(strata):
        ids = (s==strata) & mask
        if ids.any():
            expected[ids] = (pred[ids,None] == y[None,ids]).mean(0)
    return expected


def _summarize(scores, y, masks, product, camera, block, setup):
    v,n,h = masks
    typ, loc, yes = scores[:,1:9].argmax(1), scores[:,9:].argmax(1), scores[:,0]>.5
    tp,lp = typ == y[:,1], loc == y[:,2]
    by_class = {}
    for i,code in enumerate(TYPES):
        m = y[:,1]==i
        by_class[code] = dict(n=int(m.sum()), type=int(tp[m].sum()), loc=int(lp[m].sum()),
            pred=int((v & (typ==i)).sum()), products=len(np.unique(product[m])),
            folds=[int((m&(block==f)).sum()) for f in range(4)])
    sets = dict(type=(tp,v),loc=(lp,v),joint=(tp & lp,v),all_three=(tp & lp & yes,v),
                seen=(yes,v),false_normal=(yes,n),false_invisible=(yes,h))
    metrics = {k:int(hit[sel].sum()) for k,(hit,sel) in sets.items()}
    by_fold = []
    for f in range(4):
        ff = block == f
        group = {k:int(hit[sel & ff].sum()) for k,(hit,sel) in sets.items()}
        for k,neg in (("normal",n),("invisible",h),("all",~v)):
            group[k] = auc(scores[v&ff,0], scores[neg&ff,0])
        by_fold.append(group)
    metrics["auc"] = {k:float(np.mean([r[k] for r in by_fold])) for k in ("normal","invisible","all")}
    metrics["macro"] = float(np.mean([t["type"]/t["n"] for t in by_class.values()]))
    chance = {}
    strata = np.array([f"{p}/{c}" for p,c in zip(product,camera,strict=True)])
    for k, estimate, truth in (("type",typ,y[:,1]), ("loc",loc,y[:,2]), ("joint",4*typ+loc,4*y[:,1]+y[:,2])):
        expected = _within(estimate, truth, strata, v)
        comp = _paired(estimate==truth, expected, v, product, setup)
        chance[k] = dict(expected=float(expected.sum()),delta=comp["delta"],ci=comp["ci"])
    return dict(metrics=metrics, by_fold=by_fold, by_class=by_class, stratum_null=chance), sets


def score(out):
    rows = panel()
    y = labels(rows).numpy()
    block = folds(rows)
    product = np.array([r["category"] for r in rows])
    camera = np.array([r["camera"] for r in rows])
    setup = _products(product, block)
    v,n,h = [np.array([r["visibility"] == kind for r in rows]) for kind in ("visible","normal","invisible")]
    assert (v.sum(),n.sum(),h.sum())==(384,192,192) and np.array_equal(v,y[:,0]==1)
    assert all((v[block==f].sum(), n[block==f].sum(), h[block==f].sum())==(96,48,48) for f in range(4))
    methods, events = {}, {}
    for file in ("pred-1", "compact-1", "compact-0.1", "compact-10"):
        source = json.loads((out/(file+".json")).read_text())
        assert source["ids"] == [row["group_id"] for row in rows]
        for name,score in source["pred"].items():
            s = np.asarray(score)
            assert s.shape == (768,13) and np.isfinite(s).all()
            if source["alpha"] != 1.:
                name += f"@{source['alpha']:g}"
            met, ev = _summarize(s, y, (v,n,h), product,camera,block,setup)
            if name in methods:
                assert met == methods[name]
            methods[name], events[name] = met, ev
            print(name, *(round(x,3) for x in met["metrics"].values() if not isinstance(x,dict)))
    comparisons = {}
    for a,refs in [("compact", ("camera","support","shape","peak","mean","query","h_peak","merger_peak",
                                  "difference_peak","shifted_quad","pooled","scoreless","uniform","single","background")),
                   ("dual", ("compact","merger_peak"))]:
        comparisons[a] = {}
        for b in refs:
            comparisons[a][b] = {k:_paired(hit,events[b][k][0],sel,product,setup)
                                 for k,(hit,sel) in events[a].items()}
    strata = np.array([f"{p}/{c}" for p,c in zip(product,camera,strict=True)])
    counts = Counter(strata[v])
    with (out/"summary.json").open("x") as stream:
        json.dump(dict(methods=methods,pairs=comparisons,groups=len(counts),singletons=sum(n==1 for n in counts.values()),
                       folds=[sorted(set(product[block==i])) for i in range(4)]),stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    import sys
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0))<=4
    score(Path(sys.argv[1]))
