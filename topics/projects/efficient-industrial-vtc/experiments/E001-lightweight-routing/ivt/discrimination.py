"""Post-score rank diagnostic on binary MMAD anomaly questions. Never fits a threshold."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .estimates import csv_write
from .explore import bands, contrasts, joined
from .spec import SEED

STEM = "Question: Is there any defect in the object?"
FIELDS = ("auroc_pct", "tie_pairs_pct", "normal_mean", "abnormal_mean",
          "normal_yes_pct", "abnormal_yes_pct", "normal_tied_pct", "abnormal_tied_pct")


def subset(result):
    """One eligible question per image. Decode each menu before assigning a score sign."""
    meta = result.meta
    rows, ids = [], set()
    for i in np.flatnonzero(meta["slot"] < 2):
        q = meta["questions"][i]
        options = [s.strip().casefold().rstrip(".") for s in q["options"]]
        image = result.images[meta["owner"][i]]
        assert image["id"] not in ids and bool(meta["slot"][i]) == (image["status"]=="abnormal")
        ids.add(image["id"])
        if len(options)!=2:
            assert sorted(options) == ["maybe","no","unknown","yes"] and meta["slot"][i] == 0
            continue
        assert sorted(options) == ["no","yes"]
        yes = options.index("yes")
        gold = int(meta["y"][i] == yes)
        stem = q["prompt"].splitlines()[0].strip()
        assert stem.startswith("Question: Is there any defect ")
        # For two options the signed correct-vs-other logit margin is exactly Yes minus No.
        s = (2*gold-1) * result.margin[i]
        assert np.isfinite(s).all() and np.isin(result.pred[i],[0,1]).all()
        rows.append((image["source"],image["category"],"AB"[yes],int(meta["slot"][i]),gold,
                     stem==STEM,s,result.pred[i]==yes))
    return rows


def group_weights(keys):
    count = Counter(source for source,_,_ in keys)
    labels = {(src,cat) for src,cat,_ in keys}
    assert len(keys)==len(set(keys)) and set(keys)=={(s,c,o) for s,c in labels for o in "AB"}
    return {key:1/(len(count)*count[key[0]]) for key in keys}


def indicators(negative, positive):
    """Matrix indexed by positive, negative; the method dimension is last."""
    tied = positive[:,None,:] == negative[None,:,:]
    win = positive[:,None,:] > negative[None,:,:]
    return win + 0.5*tied, tied


def draw_auc(comparisons, negative, positive):
    """Weighted fraction of winning pairs. Each draw uses identical indices for every method."""
    p,n,m = comparisons.shape
    assert positive.shape[0]==negative.shape[0] and positive.shape[1]==p and negative.shape[1]==n
    assert (positive.sum(axis=1)==p).all() and (negative.sum(axis=1)==n).all()
    flat = comparisons.reshape(p,n*m)
    # Multiply the two empirical count measures without sampling image pairs independently.
    result = np.empty((len(positive),m))
    for i in range(0,len(positive),128):
        partial = (positive[i:i+128] @ flat).reshape(-1,n,m)
        result[i:i+128] = np.einsum("qnm,qn->qm",partial,negative[i:i+128])*100/(n*p)
    return result


def aggregate(records, names, mode, repeats=2000):
    assert mode in ("path","gold","template")
    cells = defaultdict(lambda:[[],[]])
    for src,cat,letter,status,gold,typical,score,yes in records:
        if mode == "template" and not typical:
            continue
        target = gold if mode=="gold" else status
        cells[src,cat,letter][target].append((score,yes))
    assert len(cells)==76
    weights = group_weights(list(cells))
    assert np.isclose(sum(weights.values()),1.)
    values = np.zeros((len(names),len(FIELDS)))
    draws = np.zeros((repeats,len(names))) if mode=="path" else None
    details = []
    rng = np.random.RandomState(SEED)
    counts = np.zeros(2,dtype=int)
    for key in sorted(cells):
        neg,pos = cells[key]
        n,p = len(neg),len(pos)
        assert min(n,p)>=4
        counts += [n,p]
        a,x = map(np.stack,zip(*neg))
        b,y = map(np.stack,zip(*pos))
        compare,tied = indicators(a,b)
        data = np.column_stack((compare.mean((0,1))*100,tied.mean((0,1))*100,
                                a.mean(0),b.mean(0),x.mean(0)*100,y.mean(0)*100,
                                (a==0).mean(0)*100,(b==0).mean(0)*100))
        values += weights[key]*data
        if draws is not None:
            cn,cp = [rng.multinomial(k,np.full(k,1/k),size=repeats).astype(float) for k in (n,p)]
            draws += weights[key]*draw_auc(compare,cn,cp)
        for i,name in enumerate(names):
            details.append(dict(mode=mode,source=key[0],category=key[1],yes_letter=key[2],
                                weight=weights[key],negative=n,positive=p,arm=name,
                                **dict(zip(FIELDS,data[i],strict=True))))
    assert tuple(counts)=={"path":(3223,5047),"gold":(3227,5043),"template":(3191,5034)}[mode]
    summary = [dict(mode=mode,arm=name,negative=counts[0],positive=counts[1],groups=len(cells),
                    **dict(zip(FIELDS,row,strict=True))) for name,row in zip(names,values,strict=True)]
    return summary,details,draws


def paired(names, stats, draws):
    pairs = [(names.index(a),names.index(b)) for a,b in contrasts()]
    point = np.array([r["auroc_pct"] for r in stats])
    delta = np.array([point[j]-point[i] for i,j in pairs])
    sample = np.column_stack([draws[:,j]-draws[:,i] for i,j in pairs])
    (lo,hi),se,critical = bands(delta,sample)
    return [dict(ref=names[i],arm=names[j],ref_auc=point[i],auc=point[j],delta_pp=delta[t],
                 lo_pp=lo[t],hi_pp=hi[t],se_pp=se[t],critical=critical,
                 simultaneous_lo=delta[t]-critical*se[t],simultaneous_hi=delta[t]+critical*se[t],
                 family=len(pairs),draws=len(draws)) for t,(i,j) in enumerate(pairs)]


def summarize(primary,out):
    result = joined(primary)
    data = subset(result)
    names = [name for col,name in result.names if col=="last"]
    assert len(data)==8270 and len(names)==11
    assert sum(row[3]!=row[4] for row in data)==4
    summary,details,pairs = [],[],[]
    for mode in ("path","gold","template"):
        table,groups,draws = aggregate(data,names,mode)
        summary.extend(table)
        details.extend(groups)
        if draws is not None:
            pairs = paired(names,table,draws)
    assert len(summary)==33 and len(details)==2508 and len(pairs)==35
    print("Binary items",len(data),"summaries",len(summary),"groups",len(details),"contrasts",len(pairs))
    csv_write(out/"ranking.csv",summary)
    csv_write(out/"within-category.csv",details)
    csv_write(out/"auc-pairs.csv",pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("primary",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    summarize(args.primary,args.out)
