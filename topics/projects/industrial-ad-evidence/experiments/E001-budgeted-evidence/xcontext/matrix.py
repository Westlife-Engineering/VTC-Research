"""X02. Score the query-by-bank matrix and report the path agreement interaction."""
import csv
from itertools import product
import numpy as np
from common import expired,save,sha,parent_file
from contrast.score import P
from evidence.verify import mask_cells
from scale.audit import record,effect,macro,pooled
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce
from xcontext.matched import MODES,BANKS,DEPTHS
from xcontext.score import load as x01
from xcontext.change import TAPS,ARMS


def load(run):
    cfg=read(run,"design.json")
    p,rows,h,g,old,b,ctrl=x01(cfg["x01"])
    assert p==cfg["product"] and [r["id"] for r in rows+h]==cfg["ids"]
    assert cfg["modes"]==list(MODES) and cfg["banks"]==list(BANKS) and cfg["taps"]==list(DEPTHS)
    a=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    assert a.shape==(len(rows+h),len(MODES),len(BANKS),len(DEPTHS),196) and np.isfinite(a).all()
    checks=list(csv.DictReader(parent_file(run,"checks.csv").open()))
    assert np.all(a[:,:,0]<=a[:,:,1])
    assert np.all((a==-10000.)==(a[:,:1,:1,:1]==-10000.))
    for item,v,c in zip(rows+h,a,checks,strict=True):
        assert c["id"]==item["id"] and c["sha"]==sha(v.tobytes())
    for i,m in enumerate(MODES):
        for j,k in enumerate(DEPTHS):
            assert np.array_equal(a[:,i,0,j],old[:,ARMS.index(m),TAPS.index(k)])
    return p,rows,h,g,a


def decomp(parts,mode,fields):
    ref="aligned"
    # First index varies the current image's updates. The second
    # changes the updates of all eight references on those same windows.
    ll=parts[mode,mode][0];lr=parts[mode,ref][0]
    rl=parts[ref,mode][0];rr=parts[ref,ref][0]
    d=dict(mode=mode,**fields)
    for k in ("m14","m14_hit","tiny_roc05","auc_all","tiny_pixel","win","micro","fp","normal","tiny_score"):
        a,b,c,e=[v[k] for v in (ll,lr,rl,rr)]
        d[k+"_switch_query"]=.5*(c-a+e-b)
        d[k+"_switch_bank"]=.5*(b-a+e-c)
        d[k+"_matched"]=e-a
        d[k+"_interaction"]=e-b-c+a
        d[k+"_always_full"]=parts[ref,"full"][0][k]-parts[mode,"full"][0][k]
        d[k+"_full_selected"]=parts[ref,"full_selected"][0][k]-parts[mode,"full_selected"][0][k]
        assert abs(d[k+"_switch_query"]+d[k+"_switch_bank"]-d[k+"_matched"])<1.e-10
    return d


def main():
    index={read(r)["product"]:r for r in parents()[:6]}
    assert len(index)==6
    q=[];pairs=[];effects=[];metrics=[]
    for p in P:
        expired()
        name,rows,h,g,a=load(index[p])
        assert name==p
        counts=mask_cells([rows[k] for k in g["pos"]],14)
        pos,neg=g["pos"],g["neg"]
        tiny=pos[g["tiny"][pos]]
        out=dict(ids=[r["id"] for r in rows+h],scores={})
        for i,j in enumerate(DEPTHS):
            parts={}
            for m,b in product(MODES,BANKS):
                key=f"{m}.{b}.b{j}"
                mat=a[:,MODES.index(m),BANKS.index(b),i]
                s=reduce(mat,2)
                out["scores"][key]=s.tolist()
                d,v=record(p,392,rows,g,counts,mat,key,2,mode=m,bank=b,depth=j)
                d.update(normal=s[neg].mean(),tiny_score=s[tiny].mean(),peak=s[:16].max())
                parts[m,b]=d,v;q.append(d)
            for m in MODES:
                if m!="aligned":
                    effects.append(decomp(parts,m,dict(product=p,depth=j)))
                for left,right in (("full","full_selected"),("full_selected",m),("full",m)):
                    pairs.append(dict(product=p,mode=m,source=left,bank=right,depth=j,**effect(parts[m,left],parts[m,right])))
                if m!="aligned":
                    for b in ("full","full_selected","matched"):
                        first=m if b=="matched" else b
                        second="aligned" if b=="matched" else b
                        pairs.append(dict(product=p,mode=m,source="vs_aligned",bank=b,depth=j,
                                          **effect(parts[m,first],parts["aligned",second])))
        save(p+".json",out)
    out=[];diffs=[];factor=[]
    for j,m,b in product(DEPTHS,MODES,BANKS):
        rows=[r for r in q if (r["depth"],r["mode"],r["bank"])==(j,m,b)]
        d=macro(rows,"arm mode bank depth".split())
        for k in ("normal","tiny_score","peak"):
            d[k]=np.mean([r[k] for r in rows])
        out.append(d)
        if j==23:
            print(m,b,*(round(d[k],4) for k in "m14 tiny_roc05 auc_all micro fp win tiny_hit normal tiny_score".split()))
        metrics.append(metric("X02","six-dev",d["arm"],"m14",d["m14"],"fraction","macro.csv"))
    for keys in dict.fromkeys((r["mode"],r["source"],r["bank"],r["depth"]) for r in pairs):
        a=[r for r in pairs if (r["mode"],r["source"],r["bank"],r["depth"])==keys]
        diffs.append(pooled(a,"mode source bank depth".split()))
    for j,m in product(DEPTHS,MODES[1:]):
        a=[r for r in effects if r["mode"]==m and r["depth"]==j]
        assert len(a)==6
        d=dict(mode=m,depth=j)
        for k in a[0]:
            if k=="product" or k in d:
                continue
            v=np.asarray([r[k] for r in a])
            d[k]=v.sum() if k.startswith(("win_","fp_","micro_")) else v.mean()
            if k.startswith("m14_") and "hit" not in k:
                loo=(v.sum()-v)/5
                d[k+"_min"],d[k+"_max"]=loo.min(),loo.max()
        factor.append(d)
    for name,seq in (("macro",out),("effects",diffs),("factor",factor),("product",q),("paired",pairs),("product-factor",effects)):
        table(name+".csv",seq)
    dump_metrics(metrics)
    save("summary.json",dict(index=index,products=P,n=506,taps=DEPTHS,modes=MODES,banks=BANKS,
         definition="At every item, select the same 384 query rows and apply that mask to all eight reference images.",
         score="All 196 spatial candidates in full. In full_selected and recomputed banks, only 96 matched locations.",
         contrast="In vs_aligned rows, aligned minus mode for full, full_selected, or each using its own matched bank. Otherwise bank minus source.",
         factorial="Hold 96 candidate locations fixed. Switch both query and bank from mode to aligned, averaging both orders.",
         limits="Uses the current selection to re-encode references, for diagnosis only. All eight references also contribute to the same-product cache."))


if __name__=="__main__":
    main()
