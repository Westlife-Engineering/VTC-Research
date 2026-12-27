"""G06. Paired effect of self-proposals (one averaged vote per pair)."""
import numpy as np
from common import PRODUCTS,EXPAND,OUT,expired,parent_file,read_jsonl,save
from evidence.verify import mask_cells,load_map
from scorecard import parents,read,table,metric,dump_metrics


def load(run):
    from bias.exchange import propose,pair_table
    cfg=read(run,"design.json")
    p,side,rows,h,g,names,maps=load_map(cfg["h01"])
    assert p==cfg["product"] and side==392
    records=read_jsonl(parent_file(run,"predictions.jsonl"))
    prev=read_jsonl(parent_file(cfg["parent"],"predictions.jsonl"))
    heat=maps[:,names.index("16.raw.eight")]
    order=rows+h
    pairs=pair_table(rows,h,g)
    data=[]
    for r,old,(kind,a,b) in zip(records,prev,pairs,strict=True):
        assert (r["kind"],r["a"],r["b"])==(kind,order[a]["id"],order[b]["id"])
        assert all(r[k]==old[k] for k in ("a","b","i","raw","kind"))
        c=mask_cells([rows[a]],14)[0] if kind=="visibility" else None
        w=[]
        for j,z in zip((a,b),r["proposals"],strict=True):
            assert z["origin"]==order[j]["id"] and (z["windows"],z["translated"])==propose(heat[j],heat[j])
            w.append(z["windows"])
        for reader in ("b20","lm"):
            def score(contents):
                return np.array([q[reader] for q in contents])
            raw=score(r["raw"])
            for mode in ("hard","soft"):
                d=dict(product=p,pair=r["i"],kind=kind,reader=reader,mode=mode,same=int(w[0]==w[1]))
                for k in ("hot","mirror"):
                    d[k]=np.stack([score(r["scores"][mode+"."+str(window[k][0])]) for window in w])
                    if c is not None:
                        d[k+"_hit"]=np.array([int(c[window[k]].sum()>0) for window in w])
                if c is not None:
                    d.update(near=order[b]["time_gap"]<=300,tiny=bool(order[a]["tiny"]))
                d["raw"]=raw
                data.append(d)
    return data


def stats(records,reader,mode,group,direction):
    # The estimand is averaged over whichever image proposes, keeping both directions paired.
    def arr(k):
        x=np.stack([q[k] for q in records])
        return x if k=="raw" or direction=="both" else x[:,[int(direction)]]
    def gap(x):
        return x[...,0]-x[...,1]
    hot=arr("hot")
    mirror=arr("mirror")
    raw=arr("raw")
    n=len(records)
    z=dict(reader=reader,mode=mode,group=group,direction=direction,n=n,same=sum(q["same"] for q in records))
    if group!="normal":
        z.update(hot_hit=int(arr("hot_hit").any(1).sum()),mirror_hit=int(arr("mirror_hit").any(1).sum()),
                 proposals_per_pair=hot.shape[1])
    diff=(gap(mirror)-gap(hot)).mean(1)
    for key,value in (("raw",gap(raw)),("hot",gap(hot).mean(1)),("mirror",gap(mirror).mean(1))):
        z.update({key+"_win":int((value>0).sum()),key+"_ties":int((value==0).sum()),key+"_mean":value.mean()})
    rise=(hot[:,:,1]-mirror[:,:,1]).mean(1)
    drop=(mirror[:,:,0]-hot[:,:,0]).mean(1)
    assert np.allclose(rise+drop,diff)
    z.update(positive=int((diff>0).sum()),ties=int((diff==0).sum()),double=int(((rise>0)&(drop>0)).sum()),
             opposite=int(((rise<0)&(drop<0)).sum()),effect=float(diff.mean()),median=float(np.median(diff)))
    rng=np.random.default_rng(4306)
    sampled=np.zeros(4096)
    for p in PRODUCTS+EXPAND:
        part=diff[[r["product"]==p for r in records]]
        if len(part):
            sampled+=rng.choice(part,(4096,len(part))).sum(1)/n
    z["lo"],z["hi"]=np.quantile(sampled,[.025,.975])
    return z


def main():
    allrows=[]
    for run in parents():
        expired()
        allrows.extend(load(run))
    out=[];items=[];product=[]
    for rd in ("b20","lm"):
        for mode in ("hard","soft"):
            by=[r for r in allrows if r["mode"]==mode and r["reader"]==rd]
            norm=[r for r in by if r["kind"]=="normal"]
            vis=[r for r in by if r["kind"]=="visibility"]
            assert (len(vis),len(norm))==(172,114) and len({(r["product"],r["pair"]) for r in by})==len(by)
            subsets=dict(all=vis,near=[r for r in vis if r["near"]],tiny=[r for r in vis if r["tiny"]],
                         normal=norm,hit=[r for r in vis if r["hot_hit"].any()],miss=[r for r in vis if not r["hot_hit"].any()])
            for group,rows in subsets.items():
                for direct in (["both",0,1] if group=="all" else ["both"]):
                    z=stats(rows,rd,mode,group,direct)
                    out.append(z)
                    if group=="all" and direct=="both":
                        items.append(metric("G06",group,rd+"."+mode,"mean_mirror_minus_hot_gap",z["effect"],
                                            "logprob" if rd=="lm" else "cosine_distance","paired.csv"))
            for p in PRODUCTS+EXPAND:
                part=[r for r in vis if r["product"]==p]
                product.append(dict(product=p,**stats(part,rd,mode,"all","both")))
    table("paired.csv",out)
    table("product.csv",product)
    dump_metrics(items)
    save("summary.json",dict(visible=172,placebo=114,arms=4,unit="one pair; average of two gap measurements",
                             direction="both (primary), 0 (visible proposes), 1 (hidden proposes)"))


if __name__=="__main__":
    main()
