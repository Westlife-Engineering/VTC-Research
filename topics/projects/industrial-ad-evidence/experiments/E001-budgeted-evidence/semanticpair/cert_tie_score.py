"""C15e. Expected, per-object tie effects and spatial bias at a fixed alarm."""
import numpy as np
from common import parent_file,read_jsonl,expired,save
from scorecard import read,parents,table
from semanticpair.score_box import P,touch
from evidence.verify import groups,mask_pixels

R=4096


def evaluate(s,q,r,rng):
    boxes=np.asarray(q["ties"])
    xy=mask_pixels(r["mask_path"],r["mask_sha256"])
    cv=touch(xy,boxes)/len(xy[0])
    center=(boxes[:,:2]+boxes[:,2:])/2
    target=np.array([np.mean(z)+.5 for z in xy])
    dy,dx=(center-target).T
    sy,sx=(center-q["peak"]).T
    stat=np.stack([cv,cv>.5,cv>0,cv*q["alert"],(cv>.5)*q["alert"],dy,dx,sy,sx,
                   np.hypot(dx,dy),np.arange(len(cv))!=0],axis=1)
    base={k:stat[j] for k,j in q["choose"].items()}
    pools={"coin":[0,len(cv)-1],"four":[q["choose"][x] for x in ("first","x","y","xy")],
           "uniform":np.arange(len(cv))}
    for k,j in pools.items():
        base[k]=stat[j].mean(0)
    draws={k:stat[rng.choice(a,size=R),:2] for k,a in pools.items()}
    return dict(product=r["product"],tiny=r["tiny"],tied=len(cv)>1,base=base,draws=draws,
                top=cv.max(),low=cv.min(),uid=r["id"])


def main():
    source=parents()[0]
    cfg=read(source)
    assert all(v["sets"]==v["changed"]==0 for a in cfg["sides"].values() for v in a["flips"].values())
    inputs={(r["id"],r["side"]):r for r in read_jsonl(parent_file(source,"candidates.jsonl"))}
    assert len(inputs)==1012
    rng=np.random.default_rng(150501)
    panel=[];rnd=[];per=[];edges=[]
    for s in (336,784):
        items=[]
        for p in P:
            expired()
            for r in groups(p)[0][16:]:
                q=inputs.pop((r["id"],s))
                assert q["product"]==p
                if r["label"]:
                    item=evaluate(s,q,r,rng)
                    items.append(item)
                    for k,v in item["base"].items():
                        per.append(dict(id=r["id"],side=s,tiny=r["tiny"],alert=q["alert"],arm=k,ties=q["count"],cover=v[0],half=v[1]))
        assert len(items)==275
        fields="cover half hit alert_cover alert_half y x y_peak x_peak radial changed".split()
        for condition in ("all","tied"):
            pool=[a for a in items if condition=="all" or a["tied"]]
            for kind in ("all","tiny","other"):
                group=[a for a in pool if kind=="all" or bool(a["tiny"])==(kind=="tiny")]
                if not group:
                    continue
                n=len(group)
                key=dict(side=s,scope=condition,pool=kind,n=n)
                base=np.array([a["base"]["first"] for a in group])
                strata=np.array([a["product"]+str(a["tiny"]) for a in group])
                boot=np.column_stack([rng.choice(np.flatnonzero(strata==t),size=(R,(strata==t).sum())) for t in np.unique(strata)])
                top=np.array([a["top"] for a in group])
                low=np.array([a["low"] for a in group])
                edges.append(dict(**key,low=low.mean(),high=top.mean(),minhalf=(low>.5).sum(),maxhalf=(top>.5).sum(),
                                  sensitive=(top>low).sum()))
                for k in group[0]["base"]:
                    a=np.array([i["base"][k] for i in group])
                    w=a.mean(0)
                    w[[1,2,4,10]]=a[:,[1,2,4,10]].sum(0)
                    d=a[:,0]-base[:,0]
                    l,u=np.quantile(d[boot].mean(1),[.025,.975])
                    h=a[:,1]-base[:,1]
                    panel.append(dict(**key,arm=k,**dict(zip(fields,w,strict=True)),
                         delta=d.mean(),lo=l,hi=u,gain=np.maximum(h,0).sum(),loss=np.maximum(-h,0).sum()))
                for k in group[0]["draws"]:
                    sample=np.array([i["draws"][k] for i in group])
                    v=sample[:,:,0].mean(0)
                    h=sample[:,:,1].sum(0)
                    rnd.append(dict(**key,arm=k,low=np.quantile(v,.025),high=np.quantile(v,.975),
                          n_atleast_first=(v>=base[:,0].mean()-1.e-14).sum(),
                          half_lo=np.quantile(h,.025),half_hi=np.quantile(h,.975),half_atleast_first=(h>=base[:,1].sum()).sum()))
    assert not inputs
    table("tie-panel.csv",panel)
    table("tie-draws.csv",rnd)
    table("tie-limits.csv",edges)
    table("objects.csv",per)
    save("summary.json",dict(source=source,n=275,draws=R,seed=150501,
         note="Mean of each per-image expectation. Tie sets restricted to evaluated anchor candidates."))
if __name__=="__main__":
    main()
