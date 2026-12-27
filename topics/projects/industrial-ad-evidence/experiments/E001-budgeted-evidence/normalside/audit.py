"""PE03. Sensitivity of the observed rank reversal. No model runs or fitting."""
from itertools import product
import numpy as np
from scipy.stats import rankdata

from amend.anticipate_score import combine
from amend.score import join
from common import expired,save,read_jsonl,parent_file
from normalside.transfer import C,load
from scorecard import parents,read,table


def rho(x,y):
    u = rankdata(x,axis=-1)
    v = rankdata(y,axis=-1)
    u -= u.mean(axis=-1,keepdims=True)
    v -= v.mean(axis=-1,keepdims=True)
    return (u*v).sum(-1)/np.sqrt((u*u).sum(-1)*(v*v).sum(-1))


def vary(matrix):
    return np.stack([matrix[np.arange(len(C)),t] for t in product(range(matrix.shape[1]),repeat=len(C))])


def spread(x):
    assert np.isfinite(x).all()
    return dict(n=x.size,negative=int((x<0).sum()),zero=int((x==0).sum()),
                positive=int((x>0).sum()),minimum=x.min(),median=np.median(x),maximum=x.max())


def assess(rows):
    z,p = (np.stack(col) for col in zip(*(combine(a,"where",1) for y,a in rows),strict=True))
    side = np.asarray([y for y,a in rows])
    yes = p==side[:,None,None]
    averaged = z.mean(-1)*(1-2*side[:,None])
    good = averaged>0
    return dict(n=len(rows),native=good[:,0].sum(),compressed=good[:,1].sum(),
        ties196=(averaged[:,0]==0).sum(),ties49=(averaged[:,1]==0).sum(),
        regain=(~good[:,0]&good[:,1]).sum(),lose=(good[:,0]&~good[:,1]).sum(),
        hit196=yes[:,0].sum(),hit49=yes[:,1].sum(),
        gain=(~yes[:,0]&yes[:,1]).sum(),loss=(yes[:,0]&~yes[:,1]).sum(),
        both196=yes[:,0].all(-1).sum(),both49=yes[:,1].all(-1).sum(),
        invalid=(p<0).sum())


def main():
    tid, = parents()
    t = read(tid)
    pilot,*runs = t["inputs"]
    real = load(tid,"real")
    raw = load(pilot,"pairs")
    norm = load(pilot,"same")
    votes,counts,tables,loo = [],[],[],[]
    for k in ("spot","light"):
        obs = []
        for pid in read(pilot)["inputs"]:
            for v in read_jsonl(parent_file(pid,"trace.jsonl")):
                e = v["edit"]
                if e["kind"]==k:
                    obs.append((e["side"],{a:w["by"][e["source"]] for a,w in v["arms"].items()}))
        assert len(obs)==96
        stats = assess(obs)
        votes.append(dict(model="3B",source=k,**stats))
        for col,label in (("hit196","full_hit"),("hit49","mean_hit"),("gain","gain"),("loss","loss")):
            assert stats[col]==sum(int(r[label]) for r in norm if r["kind"]==k)
    spot = {r["target"]:r for r in norm if r["kind"]=="spot"}
    def vec(by,k):
        return np.array([float(by[c][k]) for c in C])
    native = vec(spot,"full")
    x = vec(spot,"delta")
    by_base = np.array([[np.mean([float(r["delta"]) for r in raw if r["source"]==r["target"]==c
                              and int(r["i"])%4==i and r["kind"]=="spot"]) for i in range(4)] for c in C])
    assert np.allclose(x,by_base.mean(1))
    for rid in runs:
        expired()
        model,rows,_ = join(read(rid)["inputs"])
        stats = assess([(r[2]%2,r[3]) for r in rows])
        votes.append(dict(model=model,source="OF",**stats))
        g = [r for r in real if r["model"]==model]
        data = {r["category"]:r for r in g if r["kind"]=="both"}
        for col,label in (("hit196","full_hit"),("hit49","mean_hit"),("gain","gain"),("loss","loss")):
            assert stats[col]==sum(int(r[label]) for r in data.values())
        y,n = vec(data,"delta"),vec(data,"full")
        assert min(n)>0 and min(native)>0
        by_type = np.array([[float(r["delta"]) for r in g if r["category"]==c and r["kind"]!="both"] for c in C])
        assert np.allclose(y,by_type.mean(1))
        for i,c in enumerate(C):
            loo.append(dict(model=model,dropped=c,rho=rho(np.delete(x,i),np.delete(y,i))))
        tables.append(dict(model=model,delta=rho(x,y),relative=rho(x/native,y/n),full=rho(native,n),
           probe_strength_loss=rho(native,-x),real_strength_loss=rho(n,-y),
           order0=rho(vec(spot,"first_order"),vec(data,"first_order")),
           order1=rho(vec(spot,"second_order"),vec(data,"second_order"))))
        for mode,u in (("type",rho(x,vary(by_type))),("base",rho(vary(by_base),y))):
            counts.append(dict(model=model,vary=mode,**spread(u)))
    table("audit.csv",tables)
    table("votes.csv",votes)
    table("sensitivity.csv",counts)
    table("omit.csv",loo)
    assert np.isclose(tables[0]["delta"],t["primary"])
    edits = read(read(read(pilot)["inputs"][0])["inputs"][0])["records"]
    geom = []
    for kind in ("spot","light"):
        g = [r for r in edits if r["kind"]==kind]
        for k in ("changed","l2","amplitude"):
            z = np.abs([r[k] for r in g])
            geom.append(dict(kind=kind,key=k,minimum=z.min(),median=np.median(z),maximum=z.max()))
    table("pixels.csv",geom)
    save("summary.json",dict(inputs=[tid],sensitivity=counts,products=len(C),normal=24,real=72))


if __name__=="__main__":
    main()
