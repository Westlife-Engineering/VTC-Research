"""Count questions, flips, crossed edits and complete workpieces separately."""
import sys
from collections import defaultdict
from itertools import product

import numpy as np

from binding.panel import CS, base, centers, edit, questions, rows, target
from common import expired, parent_file, read_jsonl, save, sha
from scorecard import dump_metrics, metric, parents, read, table

TASKS = ("color", "shape", "bound")
BASIS = np.array([[c,s,c*s] for c,s in CS])
assert np.array_equal(BASIS.T @ BASIS, 4*np.eye(3))
SIGNS = np.array([[target(q,c,s) for q in questions()] for c,s in CS]).reshape(4,3,2,2)
assert np.array_equal(SIGNS, BASIS[:,:,None,None] * np.array([1,-1])[None,None,:,None] * np.ones((1,1,1,2)))


def checked(run):
    h = read(run)
    assert h["qs"] == questions()
    model = h["model"]
    rr = list(rows(h["names"], h["start"], h["stop"]))
    obs = read_jsonl(parent_file(run, "predictions.jsonl"))
    assert h["count"] == len(obs) == len(rr)*len(h["sizes"])*len(CS)
    assert h["calls"] == sum(len(x["arms"]) for x in obs)
    counter = iter(obs)
    for r in rr:
        expired()
        rgb = base(r)
        xy = centers(r)
        for size in h["sizes"]:
            group = []
            for c, s in CS:
                a = next(counter)
                assert (a["c"],a["s"],a["size"]) == (c,s,size)
                assert (a["id"],a["group"],a["product"]) == (r["id"],r["group"],r["product"])
                assert a["rgb"] == sha(edit(rgb,xy,size,c,s).tobytes())
                assert np.array_equal(xy, a["xy"])
                assert all(np.isfinite(z["pair"]).all() and np.isfinite(z["mass"]).all()
                           for z in a["arms"].values())
                z = a["arms"]
                if "swap_xy" in z:
                    assert z["both"]["content"] == z["swap_xy"]["content"]
                    assert z["swap_content"]["content"] == z["swap_order"]["content"]
                    assert z["both"]["coords"] == z["swap_content"]["coords"]
                    assert z["swap_xy"]["coords"] == z["swap_order"]["coords"]
                group.append(a)
            assert len({a["clean"] for a in group}) == 1
            assert len({a["rgb"] for a in group}) == 4
            assert all(set(a["arms"]) == set(group[0]["arms"]) for a in group)
            yield model, r, size, group, np.array(h["tokens"])


def micro(group, tok, arm):
    z = [a["arms"][arm] for a in group]
    pairs = np.array([u["pair"] for u in z]).reshape(4, 3, 2, 2, 2)
    a = pairs[...,0] - pairs[...,1]
    margin = a*SIGNS
    b = (margin > 0)
    top = np.array([u["top"] for u in z]).reshape(b.shape)
    mass = np.array([u["mass"] for u in z]).reshape(b.shape)
    t = tok.reshape(1, 3, 2, 2, 2)
    ok = (top == np.where(SIGNS==1, t[...,0], t[...,1]))
    # Each response is signed by its target word, then averaged over both orders.
    signed = ((a[:,:,0]-a[:,:,1])/2).mean(-1)
    coeff = BASIS.T @ signed/4
    assert np.allclose(coeff.diagonal(), margin.mean((0,2,3)))
    return b, ok, mass, a, margin, signed, coeff


def brief(group, tok, arm, ref):
    b, ok, mass, a, m, signed, coef = micro(group,tok,arm)
    out = {}
    allcorrect = b.all((2,3))
    for j, task in enumerate(TASKS):
        c, f = b[:,j], ref[:,j]
        opp = m[:,j]
        out[task] = dict(acc=c.mean(), top=ok[:,j].mean(), pairmass=mass[:,j].mean(),
                         tie=(opp==0).mean(), narrow=(np.abs(opp)<=.10).mean(),
                         safe=(opp>.10).mean(), gain=(c & ~f).mean(), loss=(~c & f).mean(),
                         order_both=c.all(-1).mean(), swap_both=c.all(1).mean(),
                         order_flip=((a[:,j,:,0]*a[:,j,:,1])<0).mean(),
                         all4=allcorrect[:,j].mean(), all16=float(c.all()),
                         first=c[:,:,0].mean(), reverse=c[:,:,1].mean(),
                         contrast=((signed[:,j]*BASIS[:,j])>0).mean(),
                         margin=opp.mean(), color_coef=coef[0,j], shape_coef=coef[1,j], binding_coef=coef[2,j],
                         abs_off=float(np.abs(np.delete(coef[:,j],j)).max()),
                         positive=float(coef[j,j]>0))
    joint = dict(all12=allcorrect.all(1).mean(), located=allcorrect[:,:2].all(1).mean(),
                 located_no_bind=(allcorrect[:,:2].all(1) & ~allcorrect[:,2]).mean(),
                 bound_no_locate=(~allcorrect[:,:2].all(1) & allcorrect[:,2]).mean(),
                 all48=float(allcorrect.all()), total=b.mean(), top=ok.mean())
    return out,joint


def mean(group):
    return {k:float(np.mean([r[k] for r in group])) for k in group[0]}


def contrasts(items, meta, samples, refs):
    for ref in refs:
        if ref not in items:
            continue
        for arm in items:
            if arm == ref:
                continue
            for j,task in enumerate(TASKS):
                for key in ("acc","all4","contrast","margin","safe"):
                    d = np.array([a[0][task][key]-r[0][task][key]
                                  for a,r in zip(items[arm],items[ref],strict=True)])
                    lo,hi = np.percentile(d[samples].mean(1),[2.5,97.5])
                    yield dict(**meta, arm=arm, ref=ref, task=task, measure=key, diff=d.mean(),
                               lo=lo, hi=hi, win=sum(d>0), lose=sum(d<0))


def main():
    inputs = parents()[:int(sys.argv[1])]
    data = defaultdict(dict)
    check = {}
    for rid in inputs:
        h = read(rid)
        check[rid] = h["checks"]
        for model,r,size,group,tok in checked(rid):
            key = (model,size)
            assert r["group"] not in data[key]
            data[key][r["group"]] = (r["product"],group,tok)
    tasks, joint, paired, metrics = [], [], [], []
    for (model,size), rows_ in sorted(data.items()):
        expired()
        arms = list(next(iter(rows_.values()))[1][0]["arms"])
        items = {a:[] for a in arms}
        products = []
        for p,g,t in rows_.values():
            assert set(g[0]["arms"]) == set(arms)
            f = micro(g,t,"full")[0]
            for arm in arms:
                items[arm].append(brief(g,t,arm,f))
            products.append(p)
        names = sorted(set(products))
        ix = {p:np.flatnonzero(np.array(products)==p) for p in names}
        for product_, ids in [("all",range(len(products))),*ix.items()]:
            for arm in arms:
                meta = dict(model=model, size=size, product=product_, arm=arm, n=len(ids))
                for task in TASKS:
                    result = dict(**meta, task=task, **mean([items[arm][i][0][task] for i in ids]))
                    tasks.append(result)
                    if product_=="all" and arm in ("full","grid","both","mean"):
                        name = ".".join((model,size,arm,task))
                        metrics.append(metric("marked.attribute","trainfit",name,"strict",result["acc"],
                                              "fraction","tasks.csv"))
                joint.append(dict(**meta, **mean([items[arm][i][1] for i in ids])))
        if min(map(len,ix.values())) >= 2:
            rng = np.random.default_rng(73461)
            samples = np.concatenate([rng.choice(ids,size=(4096,len(ids))) for ids in ix.values()],1)
            paired.extend(contrasts(items,dict(model=model,size=size,n=len(products)),samples,["full","both"]))
    table("tasks.csv", tasks)
    table("joint.csv", joint)
    if paired:
        table("paired.csv", paired)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=inputs, groups=[dict(model=m,size=s,n=len(rr)) for (m,s),rr in data.items()],
                             checks=check, pairs=len(paired)))


if __name__ == "__main__":
    main()
