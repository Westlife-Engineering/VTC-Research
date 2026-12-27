"""DINO63a. Score each phase independently and save phase-zero dense witnesses."""
from dataclasses import asdict,dataclass
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from mapfusion.subpixel import SUB
from nativerange.events import effects,RULES,OUTCOMES,RAWS
from productmix.upper import load_csv
from reexpand.dense import head,centers
from reexpand.robust import quality_at
from reexpand.stage import Route
from represent.geometry import route,TEMPLATES,MODES
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import read,parents,table

FIELDS=OUTCOMES+("visible_win","visible_tie","first_moved","second_moved","same_pair")
STRATEGIES=TEMPLATES+("mean",)


@dataclass(frozen=True)
class PatternRoute(Route):
    template:str="parity"

    @property
    def name(self):
        return f"b11.k{self.k}.{self.template}"


def make(k,t):
    return PatternRoute(784,11,3,11,k,"mean" if t=="mean" else "phase",template=t)


def summarize(current,base,rows,g,y,tiny):
    s,q,ix=current
    orig,orig_q,ix0=base
    end=len(rows)
    def parse(x):
        return x[16:end],x[-56:],x[:16].max()
    a=parse(s)
    b=parse(orig)
    hf=s[g["ix"]]-s[end:-56]
    win=np.zeros(len(y));tie=np.zeros(len(y))
    win[g["ix"]-16]=hf>0
    tie[g["ix"]-16]=hf==0
    changed=ix[16:end]!=ix0[16:end]
    vals=[]
    for rule in RULES:
        result=effects(b,a,orig_q,q,y,tiny,rule)
        vals.append(np.column_stack((result,win,tie,changed[:,0],changed[:,1],~changed.any(1))))
    return np.stack(vals)


def process(job,cfg,p,engine,checks):
    support=cfg["source"]
    k=cfg["k"]
    rows,h,g,refs=groups(p)
    meta=read(job,p+".json")
    ids=[r["id"] for r in rows+h]
    assert meta==read(support,p+".json")
    assert meta["ids"]==ids and meta["refs"]==[v["id"] for v in refs]
    n=len(ids)
    masks=targets(rows[16:])
    tiny=np.array([v["tiny"] for v in rows[16:]],bool)
    y=np.array([v["label"] for v in rows[16:]],bool)
    model=head(cfg["fit"],p)
    with np.load(parent_file(job,p+".npz")) as f:
        series=dict(f)
    cache={};captures={};record=[];panel={}
    with np.load(parent_file(support,p+".npz")) as f:
        for i,name in enumerate(STRATEGIES):
            expired()
            r=route(k,"mean" if name=="mean" else "phase")
            witness=make(k,name).name
            baseline=panel.get(("parity",0,"paired"))
            for j in range(1 if name=="mean" else 4):
                for b,mode in enumerate(MODES[:1] if name=="mean" else MODES):
                    if name=="mean":
                        s,ix,near,t=[f[r.name+"."+a] for a in ("s","ix","near","third")]
                    else:
                        s,ix,near,t=[series[a][i,j,b] for a in ("s","ix","near","third")]
                    assert len(s)==n+56
                    pt=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model)
                    if not j and not b:
                        if name in ("mean","parity"):
                            np.testing.assert_array_equal(pt,f[r.name+".point"])
                        for attr,val in dict(score=s,ix=ix,near=near,third=t,point=pt).items():
                            captures[witness+"."+attr]=val[:n]
                        captures[witness+".refs"]=f[r.name+".support"]
                    q=quality_at(masks,pt[16:len(rows)],56*SUB,tiny,engine,cache)
                    state=(s,q,ix)
                    panel[name,j,mode]=state
                    anchor=panel[name,j,"paired"] if b else (panel["parity",j,"paired"] if name!="mean" else baseline)
                    vals=summarize(state,anchor,rows,g,y,tiny)
                    captures[f"{name}.{j}.{mode}"]=vals
                    for rule,z in zip(RULES,vals,strict=True):
                        summary=dict(zip(FIELDS,z.sum(0),strict=True))
                        if not j and not b and name in ("mean","parity"):
                            ref=checks[r.name,p]
                            pref="T" if rule=="T16" else rule
                            for key,field in (("tp","tp"),("fp","fp"),("micro","micro"),("half","half2048")):
                                assert abs(float(ref[pref+"_"+field])-summary[key])<1.e-9
                        record.append(dict(product=p,k=k,template=name,phase=j,mode=mode,rule=rule,**summary))
    save(p+".json",meta)
    np.savez_compressed(OUT/(p+".npz"),**captures)
    print(p,len(cache),len(record),flush=True)
    return record


def main():
    job=parents()[0]
    cfg=read(job)
    assert cfg["templates"]==list(TEMPLATES) and cfg["modes"]==list(MODES)
    engine=Review()
    checks={(row["arm"],row["product"]):row for row in load_csv(cfg["prior"],"by")}
    by=[v for p in P for v in process(job,cfg,p,engine,checks)]
    table("by.csv",by)
    opts=[make(cfg["k"],v) for v in STRATEGIES]
    save("summary.json",dict(job=job,k=cfg["k"],rules=RULES,fields=FIELDS,templates=STRATEGIES,engine=engine.meta,
           fit=cfg["fit"],asset=cfg["asset"],probe=False,routes={r.name:asdict(r) for r in opts},
           note="Paired compares against parity at same phase, mean against parity 0. Opposite compares against its own paired."))


if __name__=="__main__":
    main()
