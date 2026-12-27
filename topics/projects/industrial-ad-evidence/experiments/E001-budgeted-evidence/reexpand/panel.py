"""Conditional inference on a crossed set of fixed banks and common workpieces."""
import numpy as np
from common import OUT,save,expired
from contrast.score import P
from evidence.verify import groups
from mapfusion.subpixel import SUB
from reexpand.allocation import labels
from reexpand.robust import chances,fixed_metrics,quality_at
from reexpand.sensitivity import aggregate,avg,joint_delta
from reexpand.split_cross import BOOT,draw
from reservoir.guard import targets
from scorecard import table,metric,dump_metrics

EVENTS=("half","micro","fp","pure","tp","cover","all_half","half512","strict","T_half")
CHECK=("R30_half2048","R30_micro","R30_fp","pure","R30_tp","R30_cover2048","R30_all_half2048",
       "R30_half512","R30c_half2048","T_half2048")
COLS=("contrast","arm","ref")


def pack(dev,s,q):
    pos,tiny=labels(dev)
    x=s[16:16+len(dev)]
    p=chances(x,s[-56:],30,2)
    strict=chances(x,s[-56:],30,1)
    t=x>s[:16].max()
    u=q[:,1]
    return np.column_stack((p*u[:,1],p*tiny,p*(~pos),u[:,1],p*pos,p*u[:,2],p*u[:,3],
                            p*q[:,0,1],strict*u[:,1],t*u[:,1]))


def summarize(data,mapping,measures):
    rounds=[]
    for index,rows in aggregate(data,mapping).items():
        assert [v["product"] for v in rows]==list(P)
        z=dict(zip(mapping,index,strict=True))
        for k in measures:
            a=np.array([v[k] for v in rows],float)
            assert np.isfinite(a).all()
            op=np.mean if k.startswith(("m14","roc")) or k.endswith(("_ratio","_fpr")) or k in (
                "positions","pairs","lookups","depth") else np.max if k=="max_score" else np.sum
            z[k]=op(a)
        rounds.append(z)
    return rounds


class Panel:
    def __init__(self,p,engine=None):
        self.p=p
        self.rows,self.h,self.g,_=groups(p)
        self.engine=engine
        self.sel=slice(16,len(self.rows))
        self.dev=self.rows[self.sel]
        self.pos,self.tiny=labels(self.dev)
        self.truth=targets(self.dev) if engine else None
        self.ids=[r["id"] for r in self.rows+self.h]
        self.by=[];self.diffs=[];self.units=[]
        self.saved={};self.cache={}

    def start(self,fold):
        assert fold==len(self.units)
        self.fold=fold
        self.raw={}
        self.values={}

    def add(self,arm,s,ix=None,pt=None,q=None,n=56,keep=False,extra=None):
        assert arm not in self.raw
        if q is None:
            q,_=quality_at(self.truth,pt[self.sel],n*SUB,self.tiny,self.engine,self.cache)
        row=fixed_metrics(self.rows,self.h,self.g,q,s)
        if extra:
            row.update(extra)
        v=pack(self.dev,s,q)
        np.testing.assert_allclose(v.sum(0),[row[k] for k in CHECK],atol=1.e-10)
        self.values[arm]=row
        self.raw[arm]=(s,ix,pt,q[:,1],v)
        self.by.append(dict(arm=arm,fold=self.fold,product=self.p,**row))
        if keep:
            self.saved[f"f{self.fold}.{arm}.s"]=s
            self.saved[f"f{self.fold}.{arm}.q"]=q
        return q

    def compare(self,plans):
        expired()
        cols=[]
        for kind,a,b in plans:
            x,i,pt,u,v=self.raw[a]
            y,j,rt,w,z=self.raw[b]
            d=joint_delta(self.pos,self.tiny,(x[self.sel],x[-56:],u),(y[self.sel],y[-56:],w))
            work=v-z
            for k,t in zip(EVENTS,work.sum(0),strict=True):
                assert np.isclose(t,d.setdefault(k,t))
            for k in ("m14","m14_half","m14_cover","roc05_half","win","T_micro","T_fp","R30c_fp","R30c_micro"):
                d[k]=self.values[a][k]-self.values[b][k]
            if i is not None:
                d.update(changed_peaks=(i[self.sel]!=j[self.sel]).any(1).sum(),
                         changed_centers=(pt[self.sel]!=rt[self.sel]).any(1).sum(),
                         changed_score=(x[self.sel]!=y[self.sel]).sum(),max_score=abs(x[self.sel]-y[self.sel]).max())
            self.diffs.append(dict(contrast=kind,arm=a,ref=b,product=self.p,fold=self.fold,**d))
            cols.append(work)
        self.units.append(np.stack(cols,axis=1))

    def finish(self,rng):
        if self.saved:
            np.savez_compressed(OUT/(self.p+".npz"),**self.saved)
            save(self.p+".json",dict(ids=self.ids))
        assert len(self.units)==8
        print(self.p,len(self.by),len(self.diffs),len(self.cache),flush=True)
        return self.by,self.diffs,np.mean(self.units,axis=0),draw(rng,self.dev)


def merge(results,plans,tag,extra=()):
    assert len(plans)==len(set(plans)) and len(results)==len(P)
    raw,delta,work,draws=zip(*results,strict=True)
    data=sum(raw,[])
    changes=sum(delta,[])
    fields=[k for k in data[0] if k not in ("product","fold","arm")]
    effects=[k for k in changes[0] if k not in ("product","fold",*COLS)]
    folds=summarize(data,("arm","fold"),fields)
    macro=avg(folds,fields,extremes=("R30_half2048","R30_fp",*extra))
    whole=[r for r in macro if r["scope"]=="all"]
    by={v["arm"]:v for v in whole}
    totals=summarize(changes,(*COLS,"fold"),effects)
    contrasts=avg(totals,effects,COLS,extremes=("half","micro","fp","pure"))
    products=avg(changes,effects,(*COLS,"product"),extremes=("half",))
    block={tuple(v[q] for q in COLS):v for v in contrasts if v["scope"]=="all"}
    other={tuple(v[q] for q in COLS):v for v in contrasts if v["scope"]=="others"}
    per=np.stack([v.sum(0) for v in work])
    idx=np.concatenate(draws,1)
    joint=np.concatenate(work)
    assert idx.shape==(BOOT,506) and joint.shape==(506,len(plans),len(EVENTS))
    sims=(idx@joint.reshape(506,-1)).reshape(BOOT,len(plans),-1)
    ci=np.quantile(sims,[.025,.975],axis=0)
    paired=[]
    for i,plan in enumerate(plans):
        kind,a,b=plan
        row=block[plan].copy()
        for j,(key,measure) in enumerate(zip(EVENTS,CHECK,strict=True)):
            x=per[:,i,j]
            assert np.isclose(row[key],x.sum()) and np.isclose(x.sum(),by[a][measure]-by[b][measure])
            row[key+"_lo"],row[key+"_hi"]=ci[:,i,j]
            row[key+"_products"]=sum(x>1.e-9)
            row[key+"_other"]=other[plan][key]
            row[key+"_min_loo"]=x.sum()-x.max()
        paired.append(row)
    table("all.csv",whole)
    table("macro.csv",macro)
    table("folds.csv",folds)
    table("paired.csv",paired)
    table("others.csv",list(other.values()))
    table("products.csv",[r for r in products if r["scope"]=="all"])
    table("replication.csv",totals)
    table("by.csv",data)
    dump_metrics([metric(tag,"six-dev",v["arm"],"R30_half",v["R30_half2048"],"items","all.csv") for v in whole])
    return whole,paired
