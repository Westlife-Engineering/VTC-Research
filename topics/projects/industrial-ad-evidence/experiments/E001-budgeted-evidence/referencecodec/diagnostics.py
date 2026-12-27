"""Paired product-block diagnostics conditional on the fitted reference libraries."""
from collections import Counter

import numpy as np

from common import save
from multitask.release import SOURCES
from referencecodec.score import collect
from scorecard import parents, read, table

SEED = 20261227
REPS = 4096


def blocks(data):
    rng = np.random.default_rng(SEED)
    keys = sorted({p["product"] for _,p,_ in data})
    weights = np.zeros((REPS,len(keys)),dtype=np.int64)
    for src in SOURCES:
        ids = [i for i,k in enumerate(keys) if k.startswith(src+"/")]
        n = len(ids)
        weights[:,ids] = rng.multinomial(n,[1/n]*n,size=REPS)
    assert np.all(weights.sum(1)==len(keys))
    return weights[:,[keys.index(p["product"]) for _,p,_ in data]]


def compare(data, a, b, weights):
    counts = []
    for _,p,o in data:
        x,y = p["arms"][a],p["arms"][b]
        win = sum(v[a]["hit"]>v[b]["hit"] for _,v in o)
        loss = sum(v[a]["hit"]<v[b]["hit"] for _,v in o)
        saved = sum(v[a]["resp"]==v["full"]["resp"] for _,v in o)
        ref = sum(v[b]["resp"]==v["full"]["resp"] for _,v in o)
        counts.append([len(o),win,loss,saved-ref,int(x["error"]<y["error"])])
    n,up,down,agree,better = np.asarray(counts).T
    out = dict(a=a,b=b,images=len(n),better=better.sum(),n=n.sum(),gain=up.sum(),loss=down.sum(),
        better_questions=better@n,better_gain=better@up,better_loss=better@down)
    for k, z in (("correct",up-down),("agreement",agree)):
        lo,hi = np.percentile((weights@z)/(weights@n),[2.5,97.5])
        out.update({k:z.sum()/n.sum(),k+"_lo":lo,k+"_hi":hi})
    return out


def main():
    score = parents()[0]
    ids = read(score)["inputs"]
    data = collect(ids,"rest")
    weights = blocks(data)
    comparisons = [compare(data,"basis",a,weights) for a in ("solo","add","wrong_basis","global_basis","solo19")]
    comparisons += [compare(data,"global_basis","solo",weights),compare(data,"add","solo",weights)]
    table("contrasts.csv",comparisons)
    catalog = [read(uid)["catalog"] for uid in ids]
    assert catalog[0] == catalog[1]
    by = Counter(p["product"] for _,p,_ in data)
    checks = [r for uid in ids for r in read(uid)["checks"]]
    sizes = []
    for a,z in data[0][1]["arms"].items():
        k = len(by) if z["shared"] else 0
        if a == "global_basis":
            k = 1
        sizes.append(dict(arm=a,n=len(data),products=len(by),copies=k,shared=z["shared"],packet=z["bytes"],
            total=k*z["shared"]+len(data)*z["bytes"], amortized=k*z["shared"]/len(data)+z["bytes"]))
    table("ledger.csv", sizes)
    save("summary.json", dict(inputs=parents(),counts=by, seed=SEED, reps=REPS, n=len(data),
        top_match=sum(c["top_match"] for c in checks), checks=len(checks), diff=max(c["diff"] for c in checks),
        repaired_ref=sum(bool(v["repair"]) for k,v in catalog[0].items() if k!="global_basis"),
        repaired_query=sum(bool(p["repair"]) for _,p,_ in data)))


if __name__ == "__main__":
    main()
