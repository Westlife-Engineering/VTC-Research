"""DINO37c. Same-depth allocation controls before actually compressing.

Use full high embeddings for a *diagnostic* masked read, estimate how often
the selected cells cover tiny masks or contain both unconstrained maxima.
"""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups,mask_cells
from evidence.policy import standard
from peakspace.peaks import select
from reservoir.screen import panel
from reexpand.propose import NAMES
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import summarize
from spatialzoom.regions import proposals,donor,distributed

COUNTS=(98,196,392)
CHANGES=("free","anchor")
ALTS=("negativeEnergy","saliency")


def priorities(a):
    out={name:a[:,i] for i,name in enumerate(NAMES)}
    out["negativeEnergy"]=-out["energy"]
    out["saliency"]=-out["class"]
    return out


def ranked(x,change):
    if change=="anchor":
        x=x.copy()
        x[:,distributed()[:49]]=np.inf
    return np.argsort(-x,kind="stable",axis=1)


def cell(i):
    return i//112*28+i%56//2


def inputs(job,low,p):
    rows,h,g,refs=groups(p)
    info=read(job)
    meta=read(job,p+".json")
    assert not info["probe"] and info["names"]==list(NAMES)
    assert meta["ids"]==[r["id"] for r in refs+rows+h]
    x=np.load(parent_file(job,p+".npy"))
    assert list(x.shape)==meta["shape"] and np.isfinite(x).all()
    high=panel(info["high"],p)[-1][64:,:8].min(1)
    source=panel(low,p)[-1][64:,:8].min(1)
    assert high.shape==(len(rows+h),3136) and source.shape==(len(rows+h),400)
    return rows,h,g,x[8:],high,source


def study(job,low,p):
    rows,h,g,x,high,source=inputs(job,low,p)
    depth=read(job)["depth"]
    dev=np.arange(16,len(rows))
    peak=select(high,56,"far32")
    tiny=g["pos"][g["tiny"][g["pos"]]]
    masks=mask_cells([rows[i] for i in tiny],28)
    sizes=masks.sum(1)
    other=donor(rows+h)
    loworder=proposals(source,rows+h)
    pred={"source."+k:v for k,v in loworder.items() if k in ("area","mix","center","spread")}
    for name,b in priorities(x).items():
        for action in CHANGES:
            perm=ranked(b,action)
            pred[name+"."+action]=perm
            if action=="free":
                pred[name+".donor"]=perm[other]
    gold,flags,_,_=summarize(standard(peak.score),g,rows)
    stats=[]
    raw=dict(high=peak.positions,score=peak.score,tiny=tiny,sizes=sizes)
    for name,rank in pred.items():
        expired()
        method,action=name.split(".")
        for k in COUNTS:
            fine=np.zeros((len(x),784),bool)
            np.put_along_axis(fine,rank[:,:k],True,axis=1)
            kept=fine[:,cell(np.arange(3136))]
            cover=np.take_along_axis(kept,peak.positions,axis=1)
            included=cover.all(1)
            mass=(fine[tiny]*masks).sum(1)
            nextpeak=select(np.where(kept,high,-np.inf),56,"far32")
            np.testing.assert_array_equal(included,(peak.positions==nextpeak.positions).all(1))
            perf,alert,_,_=summarize(standard(nextpeak.score),g,rows)
            a=f"{depth}.{name}.{k}"
            raw[a+".s"]=nextpeak.score
            raw[a+".pos"]=nextpeak.positions
            raw[a+".mass"]=mass
            t=dict(arm=a,depth=depth,method=method,action=action,k=k,product=p,
                 n_tiny=len(tiny),normal=len(g["neg"]),first=cover[dev,0].sum(),both=included[dev].sum(),
                 first_tiny=cover[tiny,0].sum(),both_tiny=included[tiny].sum(),both_neg=included[g["neg"]].sum(),
                 mask_any=(mass>0).sum(),mask_half=(2*mass>=sizes).sum(),mask_full=(mass==sizes).sum(),
                 mask_avg=(mass/sizes).mean(),m14_delta=perf["m14"]-gold["m14"],
                 gain=(alert[tiny]&~flags[tiny]).sum(),loss=(~alert[tiny]&flags[tiny]).sum(),**perf)
            stats.append(t)
    np.savez_compressed(OUT/(p+".npz"),**raw)
    print(p,len(stats),flush=True)
    return stats


def aggregate(rows):
    out=[]
    for arm in dict.fromkeys(r["arm"] for r in rows):
        sub=[r for r in rows if r["arm"]==arm]
        assert [r["product"] for r in sub]==list(P)
        d={k:sub[0][k] for k in ("arm","depth","method","action","k")}
        for k in sub[0]:
            if k in d or k in ("product","cut"):
                continue
            v=np.array([r[k] for r in sub])
            d[k]=v.mean() if k.startswith(("mask_avg","m14","auc","roc")) else v.sum()
        out.append(d)
    return out


def main():
    job,low=parents()[:2]
    rows=[r for p in P for r in study(job,low,p)]
    macro=aggregate(rows)
    table("by.csv",rows)
    table("macro.csv",macro)
    dump_metrics([metric("DINO37c","six-dev",r["arm"],"both_tiny",r["both_tiny"],"count","macro.csv")
                  for r in macro if r["k"]==196])
    save("summary.json",dict(job=job,low=low,arms=len(macro),depth=read(job)["depth"],
        costs="Allocation diagnostic with native high embeddings, retrained cut. Not an inference measurement.",
        masks="Original-pixel centers mapped to 28 x 28 cells. Macro averages equally weight six products.",
        changes="49 anchor before current-image ranking. Donor cyclic swap within each product and phase."))


if __name__=="__main__":
    main()
