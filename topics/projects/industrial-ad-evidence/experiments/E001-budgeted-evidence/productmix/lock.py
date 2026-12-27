"""DINO27e2b. Commit normal-only policies before opening evaluation logs."""
import numpy as np
from common import expired,save,parent_file,sha
from scorecard import parents,read,table
from productmix.policy import risk,choose

CAP=12.


def adjacent(price,cost):
    order=np.argsort(price,kind="stable")
    assert price.min()<=cost+1.e-10 and cost<=price.max()+1.e-10
    cost=np.clip(cost,price.min(),price.max())
    j=np.searchsorted(price[order],cost)
    w=np.zeros(len(order))
    if price[order[j]]==cost:
        w[order[j]]=1.
    else:
        i,h=order[j-1:j+1]
        w[h]=(cost-price[i])/(price[h]-price[i])
        w[i]=1-w[h]
    return w


def panel(data,slot,diagnostics):
    assert set(data)=={"keys","prices","train"}
    arms=data["keys"]
    f=data["train"]
    assert len(f)==6 and all(set(r)=={"views","teacher"} for r in f)
    c=np.asarray(data["prices"])
    assert len(c)==len(arms) and c.min()<CAP<c.max()
    idx=np.arange(16)
    loss=np.stack([risk(r,arms,idx) for r in f])
    same=np.stack([risk(r,arms,idx,False) for r in f])
    picks=np.stack([choose(z,c,CAP) for z in loss])
    policies=dict(
        normal=picks,
        single=np.stack([choose(z,c,CAP,False) for z in loss]),
        within=np.stack([choose(z,c,CAP) for z in same]),
        common=np.tile(choose(loss.mean(0),c,CAP),(6,1)),
        others=(picks.sum(0)-picks)/5.,
        time=np.tile(adjacent(c,CAP),(6,1)),
        matched=np.stack([adjacent(c,w@c) for w in picks]))
    deletes=[]
    for j,r in enumerate(f):
        expired()
        d=np.stack([choose(risk(r,arms,idx[idx!=i]),c,CAP) for i in idx])
        deletes.append(d)
        tv=np.abs(d-picks[j]).sum(1)/2
        for name,v in policies.items():
            w=v[j]
            assert np.min(w)>=-1e-12 and abs(w.sum()-1.)<1e-10 and w@c<=CAP+1.e-9
            assert name=="others" or np.count_nonzero(w)<=2
            diagnostics.append(dict(slot=slot,case=j,policy=name,hardware=w@c,l1=w@loss[j],
               tv=tv.mean() if name=="normal" else "",worst=tv.max() if name=="normal" else "",
               routes="|".join(f"{a}={x:.9f}" for a,x in zip(arms,w,strict=True) if x>0)))
    return dict(keys=arms,prices=c.tolist(),policy={k:w.tolist() for k,w in policies.items()},
                delete=np.stack(deletes).tolist(),loss=loss.tolist())


def main():
    src,=parents()
    data=read(src,"anonymous.json")
    assert len(data)==4
    rows=[]
    out=[panel(a,i,rows) for i,a in enumerate(data)]
    save("choices.json",out)
    table("selection.csv",rows)
    save("summary.json",dict(source=src,cap=CAP,policies=list(out[0]["policy"]),
         anonymous_sha256=sha(parent_file(src,"anonymous.json").read_bytes()),
         access="Only anonymized normal scores and per-arm pooled hardware costs. No query condition.",
         sensitivity="Deletion changes probabilities only. Nested risks omit the outer and inner cases."))


if __name__=="__main__":
    main()
