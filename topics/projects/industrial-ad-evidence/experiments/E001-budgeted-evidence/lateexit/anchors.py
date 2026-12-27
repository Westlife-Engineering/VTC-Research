"""DINO68e diagnostic. Separate the fixed threshold sample from support effects."""
import numpy as np
from accelerated.tail import bootstrap
from common import expired,parent_file
from contrast.score import P
from lateexit.collect import OPTIONS,FIXED,CORE,RULES
from lateexit.schedules import PLAN
from lateexit.schedule_live import DYN,STATIC
from reexpand.progressive_live import Progress
from scorecard import read,table


def panel(p,items,job,old):
    meta=read(job)
    base=read(old)
    assert meta["baseline"]==old and meta["rules"]==base["rules"]==list(RULES)
    assert read(job,p+".json")==read(old,p+".json")
    assert read(job,p+".json")["ids"]==[r["id"] for r in items if r["product"]==p]
    choices={}
    with np.load(parent_file(job,p+".npz")) as a,np.load(parent_file(old,p+".npz")) as b:
        first=a["controls"][:,:,0]
        paid=a["panel"][:,:,0,:,:4]
        anchor=b["controls"][:,:,0]
        oldpaid=b["panel"][:,:,0,:,:4]
        for key,r in STATIC.items():
            if isinstance(r,Progress):
                choices[key]=first[:,meta["static"].index([r.index,list(r.taps)])]
        for key,arm in (("anchor.b11","b11"),("anchor.map","map.11.12")):
            choices[key]=anchor[:,FIXED.index(arm)]
        for key,(family,mode) in DYN.items():
            if mode not in ("band","neg"):
                continue
            if family=="anchor":
                i=OPTIONS.index((("b11","map.11.12"),"max",1.,mode,"refit"))
                choices[key]=oldpaid[:,i]
            else:
                i=PLAN.index((STATIC[family+".b11"].index,11,mode,"refit"))
                choices[key]=paid[:,i]
    return choices


def compare_quality(logs,items,job,old):
    by=[panel(p,items,job,old) for p in P]
    keys=list(by[0])
    assert len(keys)==15
    pooled={k:np.concatenate([u[k] for u in by],axis=1) for k in keys}
    assert all(x.shape==(8,506,4) for x in pooled.values())
    live={}
    for k in keys:
        rows=[v for v in logs if v["arm"]==k]
        assert [v["id"] for v in rows]==[r["id"] for r in items]
        live[k]=np.array([(v.get("cover2048",0)>=.5,v["alert"] and v["tiny"],
                 v["alert"] and not v["positive"],v["alert"] and v["positive"]) for v in rows],float)
    boot=bootstrap(items).astype(float)
    body=[];contrasts=[]
    for k in keys:
        expired()
        per=pooled[k].sum(1)
        m=per.mean(0)
        r=dict(arm=k)
        for i,name in enumerate(CORE):
            totals=live[k][:,i].sum()
            r[name]=m[i]
            r[name+"_first_bank"]=per[0,i]
            r[name+"_observed"]=totals
            r[name+"_bank_shift"]=per[0,i]-m[i]
            r[name+"_threshold_shift"]=totals-per[0,i]
        body.append(r)
        if k not in DYN:
            continue
        for other in keys:
            if k==other:
                continue
            gap=pooled[k]-pooled[other]
            draws=gap.mean(0)
            folds=gap.sum(axis=1)
            measured=(live[k]-live[other]).sum(0)
            ci=np.percentile(boot@draws,[2.5,97.5],axis=0)
            r=dict(arm=k,ref=other)
            for i,name in enumerate(CORE):
                r[name]=draws[:,i].sum()
                r[name+"_lo"],r[name+"_hi"]=ci[:,i]
                r[name+"_first_bank"]=folds[0,i]
                r[name+"_observed"]=measured[i]
                r[name+"_pos"]=np.sum(folds[:,i]>1.e-9)
            contrasts.append(r)
    table("supports.csv",body)
    table("contrasts.csv",contrasts)
