"""G07. Matched transport contrast between candidate vs mirror content at K=49 or 196."""
import numpy as np
from common import PRODUCTS,EXPAND,expired,parent_file,read_jsonl,save
from evidence.verify import load_map,mask_cells
from scorecard import parents,read,table,metric,dump_metrics


def collect(run):
    from bias.retention import indices
    from bias.exchange import pair_table,propose
    g05=read(run,"design.json")["source"]
    base=read(g05,"design.json")["source"]
    p,side,rows,h,g,names,maps=load_map(base)
    heat=maps[:,names.index("16.raw.eight")]
    order=rows+h
    pairs=pair_table(rows,h,g)
    before=read_jsonl(parent_file(g05,"predictions.jsonl"))
    after=read_jsonl(parent_file(run,"predictions.jsonl"))
    data=[]
    for q,v,(kind,a,b) in zip(before,after,pairs,strict=True):
        assert (v["a"],v["b"],v["kind"])==(order[a]["id"],order[b]["id"],kind)
        assert all(q[k]==v[k] for k in ("a","b","kind","i","windows"))
        assert v["windows"]==propose(heat[a],heat[b])[0]
        ix,arms=indices(v["windows"])
        assert v["common"]==ix and set(v["scores"])==set(arms)
        meta=dict(product=p,kind=kind,pair=v["i"])
        if kind!="normal":
            c=mask_cells([rows[a]],14)[0]
            meta.update(tiny=bool(rows[a]["tiny"]),near=order[b]["time_gap"]<=300,
                        hit=bool(c[v["windows"]["hot"]].sum()),mirror=bool(c[v["windows"]["mirror"]].sum()))
        # Per source: two possible content states (each arm repeats and swaps four merger rows).
        def read_arm(region,position):
            if position=="full":
                orig=q["raw"]
                mixed=q["interventions"]["merger."+region]
                return np.array([[t["lm"],s["lm"]] for t,s in zip(orig,mixed,strict=True)])
            key=region+"."+(region if position=="native" else position)
            return np.array(v["scores"][key])
        for pos in ("full","raster","native","hot","mirror"):
            d=dict(meta,position=pos)
            for window in ("hot","mirror"):
                z=read_arm(window,pos)
                assert z.shape==(2,2) and np.isfinite(z).all()
                raw,swap=(z[0]-z[1]).tolist()
                d.update({window+"_raw":raw,window+"_swap":swap,window+"_response":raw-swap,
                          window+"_drop":z[0,0]-z[0,1],window+"_rise":z[1,1]-z[1,0]})
            d.update(effect=d["hot_response"]-d["mirror_response"],
                     base_gap=d["hot_raw"]-d["mirror_raw"])
            if pos=="full":
                assert d["base_gap"]==0
            data.append(d)
    return data


def stat(data,arm,group):
    n=len(data)
    assert n
    z=dict(arm=arm,group=group,n=n)
    a=lambda k:np.array([d[k] for d in data])
    for k in ("hot_raw","hot_swap","mirror_raw","mirror_swap","hot_response","mirror_response","base_gap","effect"):
        s=a(k)
        z[k]=s.mean()
        z[k+"_win"]=int((s>0).sum())
        z[k+"_tie"]=int((s==0).sum())
    z.update(both=int(((a("hot_drop")>a("mirror_drop"))&(a("hot_rise")>a("mirror_rise"))).sum()))
    rng=np.random.default_rng(4307)
    for k in ("effect","base_gap","delta_full"):
        s=a(k)
        draws=np.zeros(4096)
        for p in PRODUCTS+EXPAND:
            take=s[a("product")==p]
            if len(take):
                draws+=rng.choice(take,(4096,len(take))).sum(-1)/n
        z[k]=float(np.mean(s))
        z[k+"_lo"],z[k+"_hi"]=np.quantile(draws,[.025,.975])
    return z


def main():
    data=[]
    for run in parents():
        expired()
        data.extend(collect(run))
    whole={(r["product"],r["pair"]):r for r in data if r["position"]=="full"}
    assert len(whole)==286 and len(data)==5*len(whole)
    for d in data:
        d["delta_full"]=d["effect"]-whole[d["product"],d["pair"]]["effect"]
    out=[];sub=[];items=[]
    for pos in ("full","raster","native","hot","mirror"):
        by=[r for r in data if r["position"]==pos]
        normal=[r for r in by if r["kind"]=="normal"]
        seen=[r for r in by if r["kind"]=="visibility"]
        assert (len(seen),len(normal))==(172,114)
        subsets=dict(all=seen,near=[r for r in seen if r["near"]],tiny=[r for r in seen if r["tiny"]],
                     hit=[r for r in seen if r["hit"]],miss=[r for r in seen if not r["hit"]],normal=normal)
        for key,q in subsets.items():
            row=stat(q,pos,key)
            out.append(row)
            if key=="all":
                items.append(metric("G07","G02",pos,"net_response",row["effect"],"logprob","paired.csv"))
                for p in PRODUCTS+EXPAND:
                    sub.append(dict(product=p,**stat([r for r in q if r["product"]==p],pos,"all")))
    table("per-pair.csv",data)
    table("paired.csv",out)
    table("product.csv",sub)
    dump_metrics(items)
    save("summary.json",dict(n=172,normal=114,hit=89,unit="V/H pair",
        response="gap before - after fixed-content transport; net subtracts mirror response",
        positions="full K196; K49 raster; K49 last rows at native, same hot or same mirror coordinates"))


if __name__=="__main__":
    main()
