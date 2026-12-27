"""DINO43b. Independent calibration-donor sensitivity for the fixed routes."""
from collections import defaultdict
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from mapfusion.subpixel import SUB
from reexpand.dense import head,centers
from reexpand.folds import data,design
from reservoir.guard import targets,scores,ENDPOINTS
from reviewpath.cpu import Review
from reviewpath.live import style
from scale.score import alerts
from scorecard import read,parents,table,metric,dump_metrics,roc_weights
from validationcost.law import ranklaw

RULES={"T":(16,1),"R16":(16,1),"R30":(30,2),"R30c":(30,1),"R56":(56,3)}


def block(job,p):
    info=read(job)
    assert not info["probe"] and info["fold"] in range(8)
    assert sorted(info["routes"])==sorted(r.name for r in design())
    a,b,c,d=data(info["pool"],p,info["fold"])
    m=read(job,p+".json")
    for key,q in (("ids",a+b),("refs",d),("rest",c)):
        assert m[key]==[r["id"] for r in q]
    return a,b,groups(p)[2],m


def chances(x,pool,n,r):
    v,w=ranklaw(pool,n,r)
    return (x[:,None]>v)@w


def outcomes(rows,quality):
    pos=np.asarray([r["label"] for r in rows],bool)
    tiny=np.asarray([r["tiny"] for r in rows],bool)
    assert len(rows)==len(quality) and not (tiny&~pos).any()
    assert not quality[~tiny,:,:3].any()
    return dict(micro=tiny,fp=~pos,tp=pos,**{name+str(b):quality[:,i,j]
             for i,b in enumerate((512,2048)) for j,name in enumerate(ENDPOINTS)})


def fixed_metrics(rows,h,g,quality,s):
    stop=len(rows)
    last=stop+len(h)
    assert len(s)==last+56
    assert np.isfinite(s).all()
    scores=s[16:stop]
    prec=outcomes(rows[16:],quality)
    tiny=prec["micro"]
    alert=chances(scores,s[:16],16,1)
    np.testing.assert_array_equal(alert,scores>s[:16].max())
    w=alerts(scores[tiny,None]>scores[prec["fp"]],14)
    z=roc_weights(scores,np.flatnonzero(prec["fp"]))[tiny]
    gap=s[g["ix"]]-s[stop:last]
    row=dict(n=len(scores),normal=prec["fp"].sum(),tiny=tiny.sum(),visible=len(gap),
             win=(gap>0).sum(),tie=(gap==0).sum(),pure=quality[:,1,1].sum(),
             pure_coverage=quality[:,1,2].sum(),m14=w.mean(),roc05=z.mean(),
             m14_half=(w*quality[tiny,1,1]).mean(),m14_cover=(w*quality[tiny,1,2]).mean(),
             roc05_half=(z*quality[tiny,1,1]).mean())
    for rule,(n,r) in RULES.items():
        v=alert if rule=="T" else chances(scores,s[last:],n,r)
        for k,a in prec.items():
            row[rule+"_"+k]=v@a
        row[rule+"_ratio"]=v@quality[:,1,1]/tiny.sum()
        row[rule+"_fpr"]=v@prec["fp"]/prec["fp"].sum()
    return row


def quality_at(truth,pt,n,tiny,engine,cache):
    vals=np.zeros((len(tiny),2,len(ENDPOINTS)))
    circ=vals.copy()
    for i,v in truth.items():
        center=pt[i]
        for target,form in ((vals,style(center,n,"inverse")),(circ,"circle")):
            key=i,n,tuple(center),form
            if key not in cache:
                cache[key]=scores(engine(center,n,form),v,tiny[i])
            target[i]=cache[key]
    return vals,circ


def extract(job,p,engine):
    rows,h,g,meta=block(job,p)
    cfg=read(job)
    fold=cfg["fold"]
    model=head(cfg["fit"],p)
    stop=len(rows)
    ids=meta["ids"]
    truth=targets(rows[16:])
    tiny=np.asarray([r["tiny"] for r in rows[16:]],bool)
    saved={};out=[];cache={}
    with np.load(parent_file(job,p+".npz")) as f:
        for r in design():
            expired()
            s,ix,pt,near,third=[f[r.name+"."+a] for a in ("s","ix","point","near","third")]
            assert len(s)==len(ids)+56
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            target=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,third,r.side//14,model)
            np.testing.assert_array_equal(pt,target)
            inv,circle=quality_at(truth,pt[16:stop],r.side//14*SUB,tiny,engine,cache)
            saved[r.name+".q"]=inv
            saved[r.name+".circle"]=circle
            saved[r.name+".s"]=s
            row=fixed_metrics(rows,h,g,inv,s)
            row["T_circle_half"]=circle[:,1,1]@(s[16:stop]>s[:16].max())
            row["R30_circle_half"]=circle[:,1,1]@chances(s[16:stop],s[-56:],30,2)
            out.append(dict(arm=r.name,product=p,fold=fold,positions=r.depth_cost,pairs=r.attention_cost,**row))
        saved["aligned"]=f["aligned"]
    if fold==0:
        with np.load(parent_file(cfg["score"],p+".npz")) as prev:
            for r in design():
                q=prev[r.name+".quality"]
                np.testing.assert_array_equal(saved[r.name+".q"],q[:,1])
                np.testing.assert_array_equal(saved[r.name+".circle"],q[:,0])
    np.savez_compressed(OUT/(p+".npz"),**saved)
    save(p+".json",meta)
    print(fold,p,len(cache),flush=True)
    return out


def reduce(by):
    grouped=defaultdict(list)
    for v in by:
        grouped[v["arm"]].append(v)
    rows=[]
    for k,d in grouped.items():
        assert [r["product"] for r in d]==list(P)
        out={}
        for field in d[0]:
            vals=[v[field] for v in d]
            if field in ("positions","pairs","arm","fold"):
                out[field]=vals[0]
            elif field!="product":
                op=np.mean if field.startswith(("m14","roc")) or field.endswith(("_ratio","_fpr")) else np.sum
                out[field]=op(vals)
        rows.append(out)
    return rows


def main():
    job=parents()[0]
    engine=Review()
    by=[a for p in P for a in extract(job,p,engine)]
    rows=reduce(by)
    table("by.csv",by)
    table("macro.csv",rows)
    if read(job)["fold"]==0:
        for r in rows:
            if r["arm"] in ("s588.b12","s784.b11","s784.b12"):
                expected={"s588.b12":105.50,"s784.b11":122.89,"s784.b12":117.90}
                assert abs(r["R30_half2048"]-expected[r["arm"]])<.01
    dump_metrics([metric("DINO43b","six-dev",r["arm"],"R30_half",r["R30_half2048"],"items","macro.csv")
                  for r in rows])
    save("summary.json",dict(job=job,fold=read(job)["fold"],engine=engine.meta,rules=RULES,arms=len(rows),
          routes=read(job)["routes"],calibration="T uses T16 maximum. R uses strict exceedance of rank r of n from 56.",
          quantity="Sums over items unless m14, roc05, ratio, fpr which are product macro. Visibility controls separate."))


if __name__=="__main__":
    main()
