"""DINO11. Strong fixed rivals, same-layer reads and linked scale reads.

Each view is normalized on its own 16 trainfit scores. Fusion is uniform.
Capture complete raw observations of held-out workpieces only after freeze.
"""
from itertools import combinations
import numpy as np
from common import expired,save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups
from scale.score import alerts
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import summarize,aggregate,SIZES

VIEWS=((280,336),(280,392),(280,504),(280,588),(336,392),(336,504),(392,504),(280,784),
       (280,896),(336,784),(336,896),(784,896))
TAPS=((12,),(11,),(11,12),(9,11,12))
BASE="D280.D784.r15"


def options():
    arms={}
    for sizes in [(s,) for s in SIZES]+list(VIEWS):
        for taps in TAPS:
            k="s"+"_".join(map(str,sizes))+".b"+"_".join(map(str,taps))
            arms[k]=[(s,j) for s in sizes for j in taps]
    return arms


def scale_split(raw):
    """Rebuild all normalization and cuts on each size-14 training subset."""
    sets=np.asarray(list(combinations(range(16),14)))
    # Input size: k taps by n cases. Output: 120 subsets by n cases.
    train=raw[:,sets]
    mu=train.mean(-1,keepdims=True)
    sd=train.std(-1,keepdims=True)
    assert sd.min()>1.e-8
    return ((raw[:,None,:]-mu)/sd).mean(0)


def subset_scores(x,tiny,neg):
    sets=np.asarray(list(combinations(range(16),14)))
    decisions=x>np.take_along_axis(x,sets,axis=1).max(-1,keepdims=True)
    return decisions[:,tiny].sum(-1),decisions[:,neg].sum(-1)


def main():
    d4=parents()[0]
    curves=read(d4)["curves"]
    arms=options()
    q=[];parts=[];stress=[]
    for p in P:
        expired()
        rows,h,g,refs=groups(p)
        old=read(d4,p+".json")
        d=read(curves,p+".json")
        assert [r["id"] for r in rows+h]==old["ids"]==d["ids"]
        raw={(s,t):np.asarray(d["scores"][f"{s}.half.b{t}.global.cell2"])
             for s in SIZES for t in (9,11,12)}
        base=np.asarray(old["plans"][BASE]["score"])
        ref,a,u,ma=summarize(base,g,rows)
        splitx,splity=(scale_split(np.stack([raw[s,12]])) for s in (280,784))
        split=np.clip(.5*(splitx+splity),splitx-1.5,splitx+1.5)
        neg=g["neg"];tiny=g["pos"][g["tiny"][g["pos"]]]
        oldm,oldf=subset_scores(split,tiny,neg)
        out={}
        for k,reads in arms.items():
            sizes=sorted({s for s,t in reads})
            depths={s:max(t for j,t in reads if j==s) for s in sizes}
            m=np.stack([raw[j] for j in reads])
            z=np.stack([standard(x) for x in m])
            y=z.mean(0)
            if k in ("s280.b12","s336.b12","s784.b12"):
                assert y.tolist()==old["z"]["D"+str(sizes[0])]
            if k=="s280_784.b12":
                assert y.tolist()==old["plans"]["D280.D784.mean"]["score"]
            fields,b,v,mb=summarize(y,g,rows)
            common=alerts(u&v,14)
            extra=dict(views=len(sizes),reads=len(reads),patches=sum((s//14)**2 for s in sizes),
                       token_layers=sum(((s//14)**2+1)*depths[s] for s in sizes))
            item=dict(product=p,arm=k,**fields,**extra,delta=(mb-ma).mean(),
                rescue=(~a[tiny]&b[tiny]).sum(),loss=(a[tiny]&~b[tiny]).sum(),add=(~a[neg]&b[neg]).sum(),
                clear=(a[neg]&~b[neg]).sum(),m14_up=(mb-common).sum(),m14_down=(ma-common).sum(),
                fit_sd=np.std(y[:16]),top_identity=np.argmax(y[:16]))
            q.append(item)
            am,af=subset_scores(scale_split(m),tiny,neg)
            stress.append(dict(product=p,arm=k,sets=len(am),micro=am.mean(),fp=af.mean(),delta=(am-oldm).mean(),
                   fp_delta=(af-oldf).mean(),micro_min=am.min(),micro_max=am.max(),
                   fp_min=af.min(),fp_max=af.max(),lower=np.mean(am<oldm),higher=np.mean(am>oldm)))
            out[k]=y.tolist()
        save(p+".json",dict(ids=d["ids"],scores=out))
    metrics=[]
    for k in arms:
        v=[r for r in q if r["arm"]==k]
        assert len(v)==6
        agg={c:v[0][c] for c in "arm views reads patches token_layers".split()}
        for field in ("n","tp","fp","micro","win","tie","rescue","loss","add","clear","m14_up","m14_down"):
            agg[field]=sum(r[field] for r in v)
        for field in ("m14","roc05","roc05_all","auc_all","delta","fit_sd"):
            a=np.array([r[field] for r in v])
            agg[field]=a.mean()
            if field=="delta":
                agg["delta_min"]=((a.sum()-a)/5).min()
                agg["delta_max"]=((a.sum()-a)/5).max()
        vv=[r for r in stress if r["arm"]==k]
        for field in ("micro","fp","delta","fp_delta"):
            agg["fit14_"+field]=sum(r[field] for r in vv)
        parts.append(agg)
        metrics.append(metric("DINO11","six-dev",k,"m14",agg["m14"],"fraction","macro.csv"))
    table("macro.csv",parts)
    table("product.csv",q)
    table("stress.csv",stress)
    dump_metrics(metrics)
    save("summary.json",dict(source=d4,curves=curves,n=506,products=P,arms=arms,
       paired="Fixed minus D280.D784.r15. 120 subsets per product for fit14 with both z normalizations recomputed.",
       exposure="Off-the-shelf tower. Same 8 references and 16 normal fit per product. No cal or confirmation cohort.",
       cost="Reference-free token-layer count on query side includes class token, views independent and shared taps. No time estimate."))


if __name__=="__main__":
    main()
