"""DINO63a. Geometry on D43a layouts, no query labels or outcomes in the choice."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from reexpand.folds import data
from reexpand.stage import Route
from scorecard import parents,read,table

SIZES=(98,392)
TEMPLATES=("parity","same","cross","latin","random")
MODES=("paired","opposite")


def route(k,rep="phase"):
    return Route(784,11,3,11,k,rep)


def positions():
    y,x=np.divmod(np.arange(784),28)
    rng=np.random.default_rng(6301)
    pm=np.stack((2*(y%2)+x%2,0*x,2*(x%2)+y%2,(x+y)%4,rng.permutation(np.arange(784)%4)))
    plans=pm[:,None,:]^np.arange(4)[None,:,None]
    assert plans.shape==(5,4,784) and (np.sort(plans,axis=1)==np.arange(4)[None,:,None]).all()
    return plans


def active(keep):
    assert keep.ndim==2
    t=np.zeros((len(keep),3136),bool)
    t[np.arange(len(t))[:,None],keep]=True
    grouped=t.reshape(-1,28,2,28,2).transpose(0,1,3,2,4).reshape(-1,784,4)
    assert (grouped[:,:,0,None]==grouped).all()
    return grouped[:,:,0]


def assess(selected,plan):
    occ=((plan[:,None,:,None]==np.arange(4))|selected[None,:,:,None])
    x=occ.reshape(4,len(selected),28,28,2,2).transpose(0,1,2,4,3,5).reshape(4,len(selected),56,56)
    n=x.sum((2,3))
    assert (n==784+3*selected.sum(1)).all()
    a,b,c,d=x[:,:,:-1,:-1],x[:,:,:-1,1:],x[:,:,1:,:-1],x[:,:,1:,1:]
    empty=(~(a|b|c|d)).sum((2,3))
    v=np.pad(x,((0,0),(0,0),(1,1),(1,1)))
    west=v[:,:,1:-1,:-2];east=v[:,:,1:-1,2:];north=v[:,:,:-2,1:-1];south=v[:,:,2:,1:-1]
    diag=(~(x|west|east|north|south)).sum((2,3))
    touch=((x&east).sum((2,3))+(x&south).sum((2,3)))
    corners=(a&d).sum((2,3))+(b&c).sum((2,3))
    assert ((n+diag)<=3136).all()
    mean_dist=(3136-n-diag+np.sqrt(2)*diag)/3136
    return dict(live=n,empty=empty,diag_only=diag,dist=mean_dist,max_dist=np.where(diag>0,np.sqrt(2),1.),
                touch=touch,corners=corners)


def main():
    _,source,pool,prior=parents()[:4]
    cfg=read(source)
    assert cfg["fold"]==0 and cfg["pool"]==pool and read(prior)["job"]==source
    pm=positions()
    np.save(OUT/"plans.npy",pm)
    details=[]
    for p in P:
        expired()
        rows,h,rest,refs=data(pool,p,0)
        meta=read(source,p+".json")
        assert [v["id"] for v in rows+h]==meta["ids"]
        assert [v["id"] for v in refs]==meta["refs"] and [v["id"] for v in rest]==meta["rest"]
        with np.load(parent_file(source,p+".npz")) as f:
            rank=np.argsort(-f["aligned"],axis=1,kind="stable")
            for k in SIZES:
                sel=rank.argsort(1)<k
                support=active(f[route(k).name+".support"])
                np.testing.assert_array_equal(support,active(f[route(k,"mean").name+".support"]))
                assert (sel.sum(1)==k).all() and (support.sum(1)==k).all()
                for name,plan in zip(TEMPLATES,pm,strict=True):
                    for group,on in (("dev",sel[16:len(rows)]),("refs",support)):
                        values=assess(on,plan)
                        for j in range(4):
                            details.append(dict(product=p,k=k,template=name,phase=j,group=group,n=len(on),
                                   **{a:v[j].mean() for a,v in values.items()}))
    out=[]
    for k in SIZES:
        for t in TEMPLATES:
            for group in ("dev","refs"):
                subset=[r for r in details if (r["k"],r["template"],r["group"])==(k,t,group)]
                assert len(subset)==24
                n=sum(r["n"] for r in subset)
                out.append(dict(k=k,template=t,group=group,n=n//4,**{name:sum(r[name]*r["n"] for r in subset)/n for name in values}))
    table("geometry.csv",out)
    table("geometry_detail.csv",details)
    save("summary.json",dict(source=source,pool=pool,prior=prior,templates=TEMPLATES,seed=6301,
         note="All retained cells have four active points, all remaining cells one, in every phase."))

if __name__=="__main__":
    main()
