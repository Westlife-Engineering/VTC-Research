"""DINO37a. Cross the query/support compression and two alarm readouts.

All review positions use the actual dense reconstructed field, including
the restricted-alarm diagnostic. Need-only joint quality integrates the
early path exactly under the same random threshold as the alert.
"""
from dataclasses import asdict
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import mask_pixels
from frontier.quality import median,measure
from mapfusion.pair import resize
from mapfusion.subpixel import SUB
from peakspace.peaks import select
from reexpand.core import Spec,FULL,SETS
from reservoir.screen import panel
from reviewpath.cpu import Review
from scale.score import alerts
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.pairs import formula,gate,summarize
from subpatch.fixed import BUDGET


def field(d,n,mode):
    peak=select(d,n,mode)
    y=peak.score
    z=((d.astype(float)-y[:16].mean())/y[:16].std()).reshape(-1,n,n)
    return standard(y),peak.positions,z


def integrate(x,s,low,high,sizes,g,tiny):
    other=s[g["neg"]]
    limit=x[tiny]-1.5
    m=alerts(s[tiny,None]>other,14)
    base=alerts(limit[:,None]>other,14)
    assert np.all(base<=m)
    on=(x[tiny]-1.5>max(s[:16]))
    path=np.where(on[:,None],low,high)
    mark=s[tiny]>max(s[:16])
    result={}
    for j,area in enumerate(BUDGET):
        result["need_half"+str(area)]=int((mark&(2*path[:,j]>=sizes)).sum())
        result["m14_need_half"+str(area)]=np.mean(
            base*(2*low[:,j]>=sizes)+(m-base)*(2*high[:,j]>=sizes))
    return result


def fixed_path(d):
    for area in BUDGET:
        d["need_half"+str(area)]=d["half"+str(area)]
        d["m14_need_half"+str(area)]=d["m14_half"+str(area)]


def evaluate(job,oracle,engine,info,p,chosen):
    rows,h,g,cfg,cube=panel(info["lo"],p)
    meta=read(job,p+".json")
    base=read(oracle,p+".json")
    assert cfg["ids"]==base["ids"]==meta["ids"] and meta["refs"]==cfg["refs"][:8]==base["refs"][:8]
    tiny=g["pos"][g["tiny"][g["pos"]]]
    masks=[]
    for i in tiny:
        y,col=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks.append(y*1024+col)
    sizes=np.array([len(m) for m in masks])
    cache={}
    def position(z,ix,n):
        loc=median(z,ix,n)
        counts=[]
        for j,ab in enumerate(loc[tiny]):
            key=n,j,*ab
            if key not in cache:
                hits=np.isin(engine(ab,n*SUB),masks[j],assume_unique=True)
                cache[key]=hits.cumsum()[np.asarray(BUDGET)-1]
            counts.append(cache[key])
        return loc,np.stack(counts)
    x,coarse,z=field(cube[64:,:8].min(1),20,"g2")
    first,low_area=position(z,coarse,20)
    upsample=resize(z,56,"near")
    with np.load(parent_file(oracle,p+".npz")) as f:
        baseline={k:f[k] for k in ("lo.8x0.score","lo.8x0.center","hi.8x0.score","hi.8x0.center",
              "8x0_8x0.score","8x0_8x0.center")}
    np.testing.assert_array_equal(x,baseline["lo.8x0.score"])
    np.testing.assert_array_equal(first,baseline["lo.8x0.center"])
    evidence=dict(tiny=tiny,sizes=sizes,low=x,first=first,low_area=low_area)
    stats=[]
    d=np.arange(16,len(rows))
    t=np.arange(len(x))
    with np.load(parent_file(job,p+".npz")) as f:
        native=f[FULL.key+".full"]
        for spec in chosen:
            expired()
            k=spec.key
            ids=f[k+".positions"]
            assert ids.shape==(len(x),4*spec.keep) and np.all(np.diff(ids.astype(int),axis=1)>0)
            chosen_mask=np.zeros_like(native,dtype=bool)
            chosen_mask[t[:,None],ids]=True
            for support in (("full",) if spec==FULL else ("full","matched","reverse")):
                prefix=k+"."+support
                m=f[prefix]
                assert m.shape==native.shape
                y,hi,b=field(m,56,"far32")
                last,ha=position(b,hi,56)
                both=.5*(upsample+b)
                ix=select(both.reshape(len(x),-1),56,"far32").positions
                combined,ca=position(both,ix,56)
                if spec==FULL:
                    for got,name in [(y,"hi.8x0.score"),(last,"hi.8x0.center"),(formula(x,y,"r15"),"8x0_8x0.score"),
                                     (combined,"8x0_8x0.center")]:
                        np.testing.assert_array_equal(got,baseline[name])
                evidence.update({prefix+".hi":last,prefix+".high_area":ha,prefix+".fused":combined,prefix+".fused_area":ca})
                values={"dense":y}
                if 0<spec.keep<784 and support!="reverse":
                    peak=select(np.where(chosen_mask,m,-np.inf),56,"far32")
                    assert np.isfinite(peak.score).all()
                    values["fine"]=standard(peak.score)
                for readout,v in values.items():
                    for policy in ("high","dual"):
                        arm=".".join((prefix,readout,policy))
                        s= v if policy=="high" else formula(x,v,"r15")
                        area=ha if policy=="high" else ca
                        parent=baseline["hi.8x0.score" if policy=="high" else "8x0_8x0.score"]
                        perf=measure(s,g,rows,tiny,sizes,area)
                        if policy=="dual":
                            need=gate(x,perf["cut"],"r15")
                            assert np.array_equal(s>perf["cut"],np.where(need,s,x)>perf["cut"])
                            perf.update(integrate(x,s,low_area,area,sizes,g,tiny))
                        else:
                            need=np.ones(len(s),bool)
                            fixed_path(perf)
                        a=s>perf["cut"]
                        b0=parent>max(parent[:16])
                        n=g["neg"]
                        perf.update(need=need[d].sum(),early=(a[d]&~need[d]).sum(),
                            up=(a[tiny]&~b0[tiny]).sum(),down=(~a[tiny]&b0[tiny]).sum(),
                            fp_up=(a[n]&~b0[n]).sum(),fp_down=(~a[n]&b0[n]).sum(),
                            fine_max=chosen_mask[d,hi[d,0]].sum(),fine_pos=chosen_mask[tiny,hi[tiny,0]].sum(),
                            drift=float(np.mean(np.abs(s[d]-parent[d]))))
                        evidence[arm+".s"]=s
                        stats.append(dict(product=p,arm=arm,spec=k,bank=support,readout=readout,policy=policy,
                              work=FULL.work if support=="reverse" else spec.work,**perf))
    np.savez_compressed(OUT/(p+".npz"),**evidence)
    print(p,len(cache),len(stats),flush=True)
    return stats


def aggregate(rows):
    result=[]
    for name in dict.fromkeys(r["arm"] for r in rows):
        items=[r for r in rows if r["arm"]==name]
        assert [r["product"] for r in items]==list(P)
        d={k:items[0][k] for k in ("arm","spec","bank","readout","policy","work")}
        for k in items[0]:
            if k in (*d,"product","cut"):
                continue
            x=np.array([r[k] for r in items])
            d[k]=x.mean() if k.startswith(("m14","drift","auc","roc","capture")) else x.sum()
        result.append(d)
    refs={r["policy"]:r for r in result if r["spec"]==FULL.key}
    for r in result:
        for k in ("m14","m14_half2048","m14_need_half2048","half2048","need_half2048","micro","fp","roc05"):
            r["delta_"+k]=r[k]-refs[r["policy"]][k]
    return result


def main():
    job,oracle=parents()[:2]
    info=read(job)
    batch=info["batch"]
    chosen=tuple(dict.fromkeys((FULL,*SETS[batch])))
    assert not info["probe"] and info["specs"]=={s.key:asdict(s) for s in chosen}
    engine=Review()
    records=[v for p in P for v in evaluate(job,oracle,engine,info,p,chosen)]
    macro=aggregate(records)
    table("by.csv",records)
    table("macro.csv",macro)
    task="DINO37d" if info.get("proposal") else "DINO37b" if batch.startswith("mass") else "DINO37a"
    dump_metrics([metric(task,"six-dev",r["arm"],"m14",r["m14"],"ratio","macro.csv")
                  for r in macro if r["readout"]=="dense" and r["policy"]=="dual"])
    save("summary.json",dict(batch=batch,source=job,oracle=oracle,arms=len(macro),engine=engine.meta,
        dense="Score all reconstructed patches. High and fused review both use median neighborhood shift.",
        fine="Change only the alarm to score selected patches. Same dense review. Not a deployable timing claim.",
        need="R15 early positives use low localization. m14 averages over maxima of 14 dev normals.",
        work="Query patch layers before any gate. Ignores proposal, lookup, memory and collected support."))


if __name__=="__main__":
    main()
