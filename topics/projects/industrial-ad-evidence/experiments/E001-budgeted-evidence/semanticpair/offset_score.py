"""C13e. Paired counterfactual geometry. References to mask position never change a proposal."""
from collections import defaultdict
import csv
import numpy as np
from common import save,expired,parent_file,read_jsonl,product_rows
from evidence.verify import mask_pixels
from scorecard import read,table,metric,parents,dump_metrics
from semanticpair.offset import SIDES,STEPS
from semanticpair.score_box import P,touch
from semanticpair.box import TRANSPOSE

R=4096


def geometry(xy,box):
    # All coordinates relative to the fixed box centre. Average continuous unit-square mass.
    b=np.array(box)
    c=(b[:2]+b[2:])*.5
    hw=(b[2:]-b[:2])*.5
    z=np.stack(xy).astype(float)+.5
    d=z.mean(1)-c
    r=z-z.mean(1)[:,None]
    def covered(centre,residual):
        q=np.abs(centre[:,None]+residual)
        return np.clip(hw[:,None]+.5-q,0,1).prod(0).mean()
    keep=covered(d,r)
    u=covered(d[::-1],r)
    v=covered(d,r[::-1])
    both=covered(d[::-1],r[::-1])
    cc=covered(np.zeros(2),r)
    tc=covered(np.zeros(2),r[::-1])
    dc=((keep-u)+(v-both))*.5
    rc=((keep-v)+(u-both))*.5
    assert abs(dc+rc-keep+both)<1e-12
    return dict(original=keep,swap_offset=u,swap_shape=v,swap_both=both,centred=cc,centred_t=tc,
        centre_effect=cc-tc,delta=keep-both,offset_part=dc,shape_part=rc,interaction=keep-u-v+both)


def collect(run,prior):
    with parent_file(prior,"items.csv").open() as stream:
        saved={(r["id"],int(r["side"])):r for r in csv.DictReader(stream)}
    assert read(run)["source"]==read(prior)["source"]
    rows=read_jsonl(parent_file(run,"predictions.jsonl"))
    data={r["id"]:r for p in P for r in product_rows(p,"manifest" if p in P[:2] else "extension",("dev",))["dev"]}
    out=[]
    for r in rows:
        row=data[r["id"]]
        assert r["product"]==row["product"]
        a={k:v for k,v in r.items() if k not in ("rect","edge","origin")}
        a.update(label=bool(row["label"]),tiny=bool(row["tiny"]),interior=not r["edge"]["keep"])
        out.append(a)
        if not row["label"]:
            continue
        xy=mask_pixels(row["mask_path"],row["mask_sha256"])
        boxes=np.array([r["rect"][step] for step in STEPS])
        assert np.all(np.prod(boxes[:,:,2:]-boxes[:,:,:2],axis=2)==r["s"]**2)
        scores=touch(xy,boxes).astype(float)/len(xy[0])
        for step,w in zip(STEPS,scores,strict=True):
            a.update({step+"."+name:w[k] for name,k in (("S",0),("W",1),("V",2),("D",r["k"]),("T",TRANSPOSE[r["k"]]))})
        old=saved[r["id"],r["s"]]
        for suffix,name in (("S","AS"),("D","AD"),("T","AT")):
            assert a["keep."+suffix]==float(old[name])
        a.update(geometry(xy,r["origin"]))
        assert abs(a["original"]-a["keep.D"])<1e-12
    return out


def shuffle(rows,seed):
    # Exchange directions only among long-window images. Keep negative controls in the donor pool.
    rng=np.random.default_rng(seed)
    groups=defaultdict(list)
    f=np.array([r["k"] for r in rows])
    for i,r in enumerate(rows):
        if r["k"]:
            groups[r["product"],r["bucket"],r["band"]].append(i)
    out=np.tile(f,(R,1))
    for key,ix in sorted(groups.items()):
        block=f[ix]
        out[:,ix]=block[np.argsort(rng.random((R,len(ix))),axis=1)]
        assert np.array_equal(np.sort(block),np.sort(out[0,ix]))
    change=(out!=f[None]).any(0)
    return out,change


def score(rows):
    moves=[]
    mech=[]
    null=[]
    for s in SIDES:
        expired()
        chunk=[r for r in rows if r["s"]==s]
        assert len(chunk)==506
        shuffled,movable=shuffle(chunk,1305+s)
        for pool in ("all","tiny","large"):
            ids=np.array([i for i,r in enumerate(chunk) if r["label"] and (pool=="all" or r["tiny"]==(pool=="tiny"))])
            for group in ("all","long","interior","mobile"):
                ix=ids
                if group!="all":
                    ix=ix[[chunk[i]["k"]!=0 for i in ix]]
                if group=="interior":
                    ix=ix[[chunk[i]["interior"] for i in ix]]
                if group=="mobile":
                    ix=ix[movable[ix]]
                n=len(ix)
                if n==0:
                    continue
                base=dict(side=s,pool=pool,group=group,n=n)
                def x(key):
                    return np.array([chunk[i][key] for i in ix])
                name=x("product")
                rng=np.random.default_rng(13051)
                boot=np.hstack([rng.choice(np.flatnonzero(name==p),(R,int((name==p).sum())))
                            for p in P if (name==p).any()])
                for step in STEPS:
                    for suffix in ("S","D","T"):
                        y=x(step+"."+suffix)
                        b=x("keep."+suffix)
                        d=y-b
                        lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
                        moves.append(dict(**base,step=step,shape=suffix,cover=y.mean(),half=int((y>.5).sum()),
                            hit=int((y>0).sum()),delta=d.mean(),gain=int(((y>.5)&(b<=.5)).sum()),
                            loss=int(((y<=.5)&(b>.5)).sum()),lo=lo,hi=hi))
                    if group!="all":
                        orig=x(step+".D")
                        sim=np.where(shuffled[:,ix]==1,x(step+".W"),x(step+".V"))
                        avg=sim.mean(1)
                        lo,hi=np.quantile(avg,[.025,.975])
                        null.append(dict(**base,step=step,movable=int(movable[ix].sum()),observed=orig.mean(),
                            shuffled=avg.mean(),lo=lo,hi=hi,ge=int((avg>=orig.mean()-1e-12).sum())))
                if group=="all":
                    continue
                for key in ("original","swap_offset","swap_shape","swap_both","centred","centred_t",
                            "centre_effect","delta","offset_part","shape_part","interaction","offset_minus_shape"):
                    y=x(key) if key!="offset_minus_shape" else x("offset_part")-x("shape_part")
                    lo,hi=np.quantile(y[boot].mean(1),[.025,.975])
                    mech.append(dict(**base,term=key,mean=y.mean(),lo=lo,hi=hi,
                         gt=int((y>1e-12).sum()),lt=int((y<-1e-12).sum()),median=np.median(y)))
    return moves,mech,null


def main():
    run,prior=parents()[:2]
    records=collect(run,prior)
    moves,mech,null=score(records)
    table("motions.csv",moves)
    table("geometry.csv",mech)
    table("matched.csv",null)
    table("items.csv",[r for r in records if r["label"]])
    estimates=[r for r in mech if r["side"]==146 and r["pool"]=="tiny" and r["group"]=="long"]
    dump_metrics([metric("C13e","dev",r["term"],"axis_component",r["mean"],"fraction","geometry.csv") for r in estimates])
    save("summary.json",dict(run=run,prior=prior,draws=R,primary=estimates,
        interpretation="Conditional on actual long windows. Continuous mask transposition is explanatory only."))
if __name__=="__main__":
    main()
