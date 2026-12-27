"""DINO34d. Restrict aligned ellipses to intermediate center separations.

Reuse the two existing cutoffs. No part of the shape policy sees a mask.
Exact threshold integration also reassigns the ellipses among available
separated reports with equal totals within product and report source.
"""
import csv
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from reservoir.guard import DIST,ENDPOINTS,BUDGET,BLOCKS,MODES
from reservoir.guard_pool import GROUPS
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.pairs import cutoff_law,gate

KINDS=("circle","inverse","band","axis","random")


def actions(data,g,mode):
    x,y,s=data["x"],data["y"],data["s"]
    q={"first":x,"fixed":y}.get(mode,s)
    order,mass=cutoff_law(q[g["neg"]])
    t=np.r_[q[:16].max(),order][:,None]
    alert=q[16:]>t
    call=np.zeros_like(alert)
    if mode in ("first","fixed"):
        choice=np.full_like(alert,3 if mode=="fixed" else 0,dtype=int)
    else:
        far=data["sep"]>100
        small=data["gap"]<=1.
        extra={"positive":True,"wide":far,"farWide":far,
               "guardWide":far&small,"reverse":far&~small}.get(mode,False)
        need=gate(x[16:],t,"r15")
        sure=x[16:]-1.5>t
        assert np.array_equal(sure,alert&~need)
        call=need|(sure&extra)
        low=np.full(alert.shape[1],int(mode in ("mix","guardWide","guardVH","farWide","reverse")))
        if mode=="guardVH":
            low[far&small]=0
        choice=np.where(call,2,low)
        np.testing.assert_array_equal(alert[0],data["main"])
    return alert,call,choice,mass


def assignments(alert,choice,dist):
    gap=dist[np.arange(dist.shape[0]),choice]
    wide=(gap>DIST)&alert
    band=wide&(gap<=100.)
    weight=np.zeros_like(wide,dtype=float)
    for source in range(dist.shape[1]):
        pool=wide&(choice==source)
        quota=(band&pool).sum(1)
        weight+=pool*(quota/np.maximum(1,pool.sum(1)))[:,None]
    np.testing.assert_allclose(weight.sum(1),band.sum(1),rtol=0,atol=1.e-12)
    return {"circle":np.zeros_like(alert),"inverse":wide,"band":band,"axis":alert,"random":weight}


def outcomes(d,g,mode,source,metadata):
    alert,call,choice,mass=actions(d,g,mode)
    idx=np.arange(alert.shape[1])
    tiny=d["tiny"]
    opts=assignments(alert,choice,d["dist"])
    parts=d["vals"][idx,choice]
    circle,axis=parts[:,:,0],parts[:,:,1]
    delta=axis-circle
    values={}
    for key,weight in opts.items():
        a=circle*alert[:,:,None,None]+weight[:,:,None,None]*delta
        values[key]=a
    rows=[]
    for j,budget in enumerate(BUDGET):
        for k in ("circle","inverse","axis"):
            prev=source[mode,k,budget]
            check=values[k][:,:,j]
            assert int(prev["calls"])==call[0].sum()
            for u,name in enumerate(ENDPOINTS):
                assert np.isclose(check[0,:,u].sum(),float(prev[name]))
                if u<=2:
                    assert np.isclose(mass@check[1:,:,u].sum(1)/tiny.sum(),float(prev["m14_"+name]))
        base=values["band"][0,:,j]
        b=dict(**metadata,mode=mode,budget=budget,alerts=int(alert[0].sum()),
               calls=int(call[0].sum()),axis=int(opts["band"][0].sum()),
               separated=int(opts["inverse"][0].sum()),axis_high=int((opts["band"][0]&(choice[0]>=2)).sum()))
        for field,name in enumerate(ENDPOINTS):
            b[name]=base[:,field].sum()
            if field<=2:
                b["m14_"+name]=mass@values["band"][1:,:,j,field].sum(1)/tiny.sum()
        for k in ("circle","inverse","random","axis"):
            tag={"circle":"c","inverse":"i","random":"r","axis":"a"}[k]
            dif=values["band"][:,:,j]-values[k][:,:,j]
            for u,name in enumerate(ENDPOINTS):
                b[tag+"_"+name]=dif[0,:,u].sum()
                if name in ("half","ends_hit","ends_half") and k!="random":
                    b[tag+"_"+name+"_up"]=(dif[0,:,u]>0).sum()
                    b[tag+"_"+name+"_down"]=(dif[0,:,u]<0).sum()
                if u<=2:
                    b[tag+"_m14_"+name]=mass@dif[1:,:,u].sum(1)/tiny.sum()
        for op,band in (("low",choice[0]<2),("high",choice[0]>=2)):
            for tag,k in (("c","circle"),("i","inverse"),("r","random")):
                dif=values["band"][0,:,j]-values[k][0,:,j]
                b[op+"_"+tag+"_half"]=dif[band,1].sum()
        rows.append(b)
    return rows


def panel(job):
    cfg=read(job)
    first=cfg.get("first",280)
    last=cfg["last"]
    assert tuple(cfg["endpoints"])==ENDPOINTS and cfg["budget"]==list(BUDGET)
    ref={}
    with parent_file(job,"by.csv").open() as f:
        for r in csv.DictReader(f):
            ref.setdefault((r["product"],r["block"]),{})[r["mode"],r["shape"],int(r["budget"])]=r
    obs=[]
    for block in cfg["blocks"]:
        for p in P:
            expired()
            rows,h,g,_=groups(p)
            meta=dict(first=first,last=last,block=block,product=p)
            with np.load(parent_file(job,p+"."+block+".npz")) as z:
                d=dict(z)
            assert len(d["main"])==len(rows)-16
            np.testing.assert_array_equal(d["tiny"],[bool(r["label"] and r["tiny"]) for r in rows[16:]])
            for mode in MODES:
                obs+=outcomes(d,g,mode,ref[p,block],meta)
        print(first,last,block,flush=True)
    return obs


def reduce(rows):
    base={};by_lib={}
    for r in rows:
        k=tuple(r[i] for i in ("first","last","mode","budget"))
        x=base.setdefault((*k,r["block"]),{})
        assert r["product"] not in x
        x[r["product"]]=r
    libs=[]
    for key,x in base.items():
        assert tuple(x)==P or list(x)==list(P)
        first,last,mode,budget,block=key
        name=f"{first}.{last}.{block}.{mode}.{budget}"
        d=dict(arm=name,first=first,last=last,block=block,mode=mode,budget=budget)
        for attr in x[P[0]]:
            if attr in (*d,"product"):
                continue
            val=np.array([v[attr] for v in x.values()])
            d[attr]=val.mean() if "m14" in attr else val.sum()
        for s in ("c","i","r"):
            np.testing.assert_allclose(d[s+"_half"],d["low_"+s+"_half"]+d["high_"+s+"_half"],atol=1.e-10)
        libs.append(d)
        by_lib.setdefault(key[:-1],{})[block]=d
    pools=[]
    for (first,last,mode,budget),data in by_lib.items():
        assert set(data)==set(BLOCKS)
        for label,blocks in GROUPS.items():
            k=f"{first}.{last}.{label}.{mode}.{budget}"
            rec=dict(arm=k,first=first,last=last,group=label,blocks=len(blocks),mode=mode,budget=budget)
            for attr in data[blocks[0]]:
                if attr in (*rec,"block"):
                    continue
                vals=np.array([data[b][attr] for b in blocks])
                rec[attr]=vals.mean()
                if attr in ("c_half","i_half","r_half","c_m14_half","i_m14_half","r_m14_half","c_ends_hit","i_ends_hit"):
                    rec[attr+"_pos"]=(vals>1.e-10).sum()
                    rec[attr+"_min"]=vals.min()
                    rec[attr+"_max"]=vals.max()
                    diff=np.array([[base[first,last,mode,budget,b][p][attr] for p in P] for b in blocks]).mean(0)
                    rec[attr+"_products"]=(diff>1.e-10).sum()
                    rec[attr+"_min5"]=(diff.sum()-diff.max())/(5 if "m14" in attr else 1)
            pools.append(rec)
    return libs,pools


def main():
    jobs=parents()[:12]
    obs=[r for job in jobs for r in panel(job)]
    libs,pools=reduce(obs)
    assert len(obs)==len(P)*2*2*len(BLOCKS)*len(MODES)*len(BUDGET)
    table("by.csv",obs)
    table("libraries.csv",libs)
    table("pooled.csv",pools)
    for b in BUDGET:
        for first in (280,392):
            rows=[r for r in pools if r["budget"]==b and r["first"]==first and
                  r["mode"] in ("fixed","first","mix","need","positive","guardWide","farWide")]
            table(f"table{first}_{b}.csv",rows)
    dump_metrics([metric("DINO34d","six-dev",r["arm"],"m14_half",r["m14_half"],"ratio","pooled.csv")
                  for r in pools if r["budget"]==2048 and r["mode"] in ("fixed","mix","farWide")])
    save("summary.json",dict(jobs=jobs,rows=len(obs),modes=MODES,groups=GROUPS,budgets=BUDGET,
          lower_open=DIST,upper_closed=100,band="same for both budgets, measured between final centers",
          contrast="band minus c circle, i inverse, a axis, r conditional random among separated alerts by product, threshold and report source",
          limits="Post-hoc on dev. m14 averages products, counts summed. Shared queries and thresholds, no new tests."))


if __name__=="__main__":
    main()
