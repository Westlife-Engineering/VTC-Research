"""D63a. Paired phase-marginal contrasts and fixed global phases, kept separate."""
import numpy as np
from accelerated.tail import bootstrap
from common import expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from nativerange.events import RULES,RAWS
from represent.geometry import SIZES,TEMPLATES,MODES
from represent.score import FIELDS,STRATEGIES
from scorecard import parents,read,table

STATS=RAWS+("visible_win","visible_tie")
CORE=("tp","micro","fp","half","pure","m14","m14_half","cover","macro_half","visible_win")


def load(job,rows):
    cfg=read(job)
    assert cfg["fields"]==list(FIELDS)
    data={(k,b):[] for k in STRATEGIES for b in (MODES if k!="mean" else MODES[:1])}
    for p in P:
        dev=[v for v in rows if v["product"]==p]
        assert read(job,p+".json")["ids"][16:16+len(dev)]==[v["id"] for v in dev]
        with np.load(parent_file(job,p+".npz")) as raw:
            for key,parts in data.items():
                name,method=key
                parts.append(np.stack([raw[f"{name}.{j}.{method}"] for j in range(1 if name=="mean" else 4)]))
    return {k:np.concatenate(v,axis=2) for k,v in data.items()}


def stats(obs):
    return dict(zip(FIELDS,obs.sum(0),strict=True))


def contrast(key,x,y,u,flags):
    delta=x-y
    avg=delta.mean(0)
    totals=delta.sum(1)
    row=dict(**key,**{k:v for k,v in stats(avg).items() if k in STATS})
    sample=u@avg[:,[FIELDS.index(k) for k in CORE]]
    for a,(lo,hi) in zip(CORE,np.percentile(sample,[2.5,97.5],axis=0).T,strict=True):
        row.update({a+"_lo":lo,a+"_hi":hi})
    by=[]
    for p,take in zip(P,flags,strict=True):
        by.append(dict(product=p,**key,**{k:v for k,v in stats(avg[take]).items() if k in STATS}))
    row.update(positive=sum(r["half"]>1.e-9 for r in by),
               negative=sum(r["half"]< -1.e-9 for r in by),worst5=row["half"]-max(r["half"] for r in by),
               min_phase=totals[:,3].min(),max_phase=totals[:,3].max())
    return row,by


def main():
    jobs=parents()[:2]
    assert [read(j)["k"] for j in jobs]==list(SIZES)
    rows=[r for p in P for r in groups(p)[0][16:]]
    u=bootstrap(rows).astype(float)
    flags=np.array([[r["product"]==p for r in rows] for p in P])
    arrays={k:load(j,rows) for k,j in zip(SIZES,jobs,strict=True)}
    controls=[];phases=[];changes=[];products=[]
    for k,panels in arrays.items():
        expired()
        for ri,rule in enumerate(RULES):
            base=panels["parity","paired"][:,ri]
            avg=panels["mean","paired"][:,ri]
            for (t,m),a in panels.items():
                v=a[:,ri]
                tag=dict(k=k,rule=rule,template=t,mode=m)
                total=stats(v.mean(0))
                observed=[stats(obs) for obs in v]
                for j,d in enumerate(observed):
                    phases.append(dict(**tag,phase=j,**d))
                controls.append(dict(**tag,**total,half_min=min(x["half"] for x in observed),
                                   half_max=max(x["half"] for x in observed)))
                paired=panels[t,"paired"][:,ri]
                if t!="mean":
                    ref=base if m=="paired" else paired
                    np.testing.assert_allclose((ref-v)[:,:,3].sum(1).mean(),
                        total["common_half"]+total["left_half"]-total["right_half"],atol=1.e-9,rtol=0)
                if m=="opposite":
                    opts={"paired":(v,paired),"mismatch_interaction":(v-paired,panels["parity",m][:,ri]-base)}
                else:
                    opts={"parity":(v,base),"parity0":(v[:1],base[:1]),"mean":(v,avg)}
                    if t not in ("parity","mean") and k==392:
                        low=arrays[98]
                        opts["quota_interaction"]=(v-base,(low[t,"paired"]-low["parity","paired"])[:,ri])
                for label,(x,y) in opts.items():
                    if x.shape==y.shape and np.array_equal(x,y):
                        continue
                    result,by=contrast(dict(**tag,baseline=label),x,y,u,flags)
                    changes.append(result)
                    products.extend(by)
    for name,data in dict(averages=controls,global_phases=phases,contrasts=changes,products=products).items():
        table(name+".csv",data)
    save("summary.json",dict(jobs=jobs,phase_average="Same XOR for each template. Mean has one variant.",
          bootstrap="4096 resamples paired by item within product, normal/tiny/other, after averaging XOR.",
          note="Contrasts named minus baseline. Event decomposition in averages has reverse direction. Mean uses parity0 as event baseline."))

if __name__=="__main__":
    main()
