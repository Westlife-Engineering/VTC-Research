"""G05 paired effects. Only inspect pixel masks after both directions are saved."""
from collections import defaultdict
import numpy as np

from common import PRODUCTS, EXPAND, OUT, expired, paired, parent_file, read_jsonl, save
from evidence.verify import load_map, mask_cells
from scorecard import parents, read, metric, dump_metrics, table
from vision.analyze import reduce


def exact_lm(g02):
    source=read(g02)["sizes"]["392"]["parent"]
    rows=read_jsonl(parent_file(source,"predictions.jsonl"))
    hidden=read_jsonl(parent_file(g02,"hidden-392.jsonl"))
    by={r["id"]:r["lm"]["score"] for r in rows+hidden}
    assert len(by)==len(rows)+len(hidden)
    return by


def collect(run,g02):
    from bias.exchange import pair_table, propose
    d=read(run,"design.json")
    p,side,rows,h,g,names,x=load_map(d["source"])
    assert side==392 and p==d["product"]
    obs=read_jsonl(parent_file(run,"predictions.jsonl"))
    pairs=pair_table(rows,h,g)
    order=rows+h
    lm=exact_lm(g02[p])
    vis=reduce(x[:,names.index("20.raw.eight")],2)
    heat=x[:,names.index("16.raw.eight")]
    values=[]
    for i,(rec,(kind,ia,ib)) in enumerate(zip(obs,pairs,strict=True)):
        assert (rec["i"],rec["kind"],rec["a"],rec["b"])==(i,kind,order[ia]["id"],order[ib]["id"])
        assert (rec["windows"],rec["translated"])==propose(heat[ia],heat[ib])
        for j,k in enumerate([ia,ib]):
            assert rec["raw"][j]==dict(lm=lm[order[k]["id"]],b20=vis[k])
        meta=dict(product=p,kind=kind,pair=i,translated=int(rec["translated"]))
        if kind=="visibility":
            assert order[ib]["matched_id"]==order[ia]["id"]
            c=mask_cells([order[ia]],14)[0]
            meta.update(hot_hit=bool(c[rec["windows"]["hot"]].sum()),mirror_hit=bool(c[rec["windows"]["mirror"]].sum()),
                        coverage=c[rec["windows"]["hot"]].sum()/c.sum(),tiny=bool(order[ia]["tiny"]),
                        near=order[ib]["time_gap"]<=300,defect=order[ib]["type"])
        for key,arm in (("b20","pixel"),("b20","b16"),("lm","pixel"),("lm","b16"),("lm","merger")):
            orig,u,v=[np.array([q[key] for q in z]) for z in
                       (rec["raw"],rec["interventions"][arm+".hot"],rec["interventions"][arm+".mirror"])]
            assert np.isfinite([orig,u,v]).all()
            row=dict(meta,reader=key,arm=arm)
            for measure,z in [("raw",orig),("hot",u),("mirror",v)]:
                gap=z[0]-z[1]
                row.update({measure+"_gap":gap,measure+"_win":int(gap>0),measure+"_tie":int(gap==0),
                            measure+"_abs":float(np.abs(z-orig).mean())})
            row.update(a_drop=v[0]-u[0],b_rise=u[1]-v[1],effect=(v[0]-v[1])-(u[0]-u[1]))
            values.append(row)
    return values


def aggregate(part,group,product,reader,arm,do_ci=False):
    n=len(part)
    assert n>0
    a=lambda key:np.array([r[key] for r in part])
    z=dict(group=group,product=product,reader=reader,arm=arm,n=n,translated=int(a("translated").sum()))
    if group!="normal":
        z.update(hot_hit=int(a("hot_hit").sum()),mirror_hit=int(a("mirror_hit").sum()),
                 mean_coverage=float(a("coverage").mean()))
    for key in ["raw","hot","mirror"]:
        z.update({key+"_"+suffix:int(a(key+"_"+suffix).sum()) for suffix in ["win","tie"]})
        z[key+"_mean"]=float(a(key+"_gap").mean())
        z[key+"_abs"]=float(a(key+"_abs").mean())
    for key in ["a_drop","b_rise","effect"]:
        t=a(key)
        z.update({key+"_positive":int((t>0).sum()),key+"_tie":int((t==0).sum()),
                  key+"_mean":float(t.mean()),key+"_median":float(np.median(t))})
    z.update(both=int(((a("a_drop")>0)&(a("b_rise")>0)).sum()),
             opposite=int(((a("a_drop")<0)&(a("b_rise")<0)).sum()))
    if do_ci:
        rng=np.random.default_rng(4305)
        t=a("effect")
        drawn=np.zeros(4096)
        for p in PRODUCTS+EXPAND:
            v=t[a("product")==p]
            if len(v):
                drawn+=rng.choice(v,(4096,len(v))).sum(1)/len(t)
        z["effect_lo"],z["effect_hi"]=np.quantile(drawn,[.025,.975])
    return z


def main():
    runs=parents()
    g02=read(runs[0])["index"]
    data=[]
    for run in runs[1:]:
        expired()
        data.extend(collect(run,g02))
    agg=[];products=[];items=[];defects=[]
    for key,arm in sorted({(r["reader"],r["arm"]) for r in data}):
        both=[r for r in data if r["reader"]==key and r["arm"]==arm]
        norm=[r for r in both if r["kind"]=="normal"]
        vis=[r for r in both if r["kind"]=="visibility"]
        assert len(vis)==172 and len({(r["product"],r["pair"]) for r in both})==len(both)
        subsets=dict(all=vis,near=[r for r in vis if r["near"]],tiny=[r for r in vis if r["tiny"]],
                     hit=[r for r in vis if r["hot_hit"]],miss=[r for r in vis if not r["hot_hit"]],
                     isolated=[r for r in vis if r["hot_hit"] and not r["mirror_hit"]],
                     normal=norm)
        for name,group in subsets.items():
            row=aggregate(group,name,"all",key,arm,True)
            agg.append(row)
            if name=="all":
                items.append(metric("G05",name,key+"."+arm,"mean_mirror_minus_hot_gap",row["effect_mean"],
                                    "logprob" if key=="lm" else "cosine_distance","paired.csv"))
            for p in PRODUCTS+EXPAND:
                q=[r for r in group if r["product"]==p]
                if q:
                    products.append(aggregate(q,name,p,key,arm))
        for label in sorted({r["defect"] for r in vis}):
            q=[r for r in vis if r["defect"]==label]
            defects.append(aggregate(q,"defect."+label,"all",key,arm))
    table("per-pair.csv",data)
    table("paired.csv",agg)
    table("product.csv",products)
    table("types.csv",defects)
    dump_metrics(items)
    save("summary.json",dict(visible=len(vis),controls=len(norm),near=len(subsets["near"]),
                              original_lm_equal=2*(len(vis)+len(norm)),original_visual_equal=2*(len(vis)+len(norm)),
                              estimand="paired gap at mirror minus gap at proposed window, pooled objects",
                              bootstrap="4096 pairs resampled within product, conditional on subset, descriptive"))


if __name__=="__main__":
    main()
