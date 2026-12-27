"""DINO77d. Evaluate time-only choices, then challenge them with ex-post optima."""
import csv
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from frontier.mixture import report,solve
from reexpand.allocation import labels
from reexpand.native_live import plan
from reexpand.native_price import compare,costs,describe
from reexpand.panel import EVENTS,CHECK,pack
from reexpand.sensitivity import joint_delta
from reexpand.split_cross import BOOT,draw
from scorecard import parents,read,table,metric,dump_metrics


def records(run,filename):
    with parent_file(run,filename).open() as f:
        return list(csv.DictReader(f))


def proposals(keys,prices,neighbors,y):
    count=len(keys)
    for row in neighbors:
        v=np.zeros(count)
        for k,w in zip(row["names"].split("|"),row["weights"].split("|"),strict=True):
            v[keys.index(k)]=float(w)
        assert np.isclose(v.sum(),1.) and min(v)>=0
        yield keys.index(row["arm"]),row["selector"],row["family"],row["choice"],v
    ix=np.flatnonzero([r["native"] for r in prices])
    ms=np.array([v["mean_ms"] for v in prices])
    profit=y[:,EVENTS.index("half")]
    fp=y[:,EVENTS.index("fp")]
    for i,r in enumerate(prices):
        if r["native"]:
            continue
        can=ix[np.abs(ms[ix]/ms[i]-1)<=.03]
        if len(can):
            k=can[np.argmax(profit[can])]
            yield i,"posthoc","all","band3",np.eye(count)[k]
        for label,bounds in (("time",[(ms[ix],ms[i])]),("time_fp",[(ms[ix],ms[i]),(fp[ix],fp[i])])):
            p=solve(profit[ix],bounds)
            if p is not None:
                x=np.zeros(count)
                x[ix]=p
                yield i,"posthoc","all",label,x


def observations(run,p,keys,rng):
    rows,h,_,_=groups(p)
    dev=rows[16:]
    assert read(run,p+".json")["ids"]==[r["id"] for r in rows+h]
    res=[];raw=[]
    with np.load(parent_file(run,p+".npz")) as f:
        for fold in range(8):
            expired()
            details=[];values=[]
            for k in keys:
                stem=f"f{fold}.{k}."
                s=f[stem+"s"]
                q=f[stem+"q"]
                details.append((s[16:len(rows)],s[-56:],q[:,1]))
                values.append(pack(dev,s,q))
            res.append(np.stack(values,1))
            raw.append(details)
    return np.stack(res),raw,labels(dev),draw(rng,dev)


def paired(keys,data,work,i,sel,scope,rule,weights,cache):
    n=len(keys)
    values,by,labels,index=data
    target=np.eye(n)[i]
    diff=target-weights
    items=np.einsum("a,fnao->fno",diff,values)
    parts=items.mean(0)
    per=np.add.reduceat(parts,by[:-1],axis=0)
    delta=parts.sum(0)
    lo,hi=np.quantile(index@parts,[.025,.975],axis=0)
    mean=values.mean(0).sum(0)
    readout=describe(work,weights)
    target_time=describe(work,target)
    row=dict(arm=keys[i],selector=sel,family=scope,choice=rule,controls=report(weights,keys),
             target_ms=target_time["mean_ms"],target_p95=target_time["p95_ms"],**readout)
    for j,k in enumerate(EVENTS):
        row[k]=delta[j]
        row[k+"_base"]=weights@mean[:,j]
        row[k+"_target"]=mean[i,j]
        assert np.isclose(delta[j],row[k+"_target"]-row[k+"_base"])
        if k in ("half","fp","micro","tp","pure","strict","T_half"):
            x=per[:,j]
            row.update({k+"_lo":lo[j],k+"_hi":hi[j],k+"_positive":int((x>1.e-9).sum()),
                        k+"_worst":x.sum()-x.max(),k+"_others":items[1:,:,j].sum(1).mean()})
    leaves=[]
    for p,z in enumerate(labels):
        pos,tiny,raw=z
        part=dict(arm=keys[i],selector=sel,family=scope,choice=rule,product=P[p])
        for j,k in enumerate(EVENTS):
            part[k]=per[p,j]
        for a in np.flatnonzero(weights):
            if (p,i,a) not in cache:
                arr=[joint_delta(pos,tiny,t[i],t[a]) for t in raw]
                cache[p,i,a]={k:np.mean([x[k] for x in arr]) for k in arr[0]}
            for k in ("half_common","half_only_plus","half_only_minus","half_up","half_down",
                      "micro_up","micro_down","fp_up","fp_down"):
                part[k]=part.get(k,0.)+weights[a]*cache[p,i,a][k]
        for k in ("half","micro","fp"):
            assert np.isclose(part[k],part[k+"_up"]-part[k+"_down"])
        leaves.append(part)
    for k in ("half_common","half_only_plus","half_only_minus","half_up","half_down",
              "micro_up","micro_down","fp_up","fp_down"):
        row[k]=sum(r[k] for r in leaves)
    for k,denom in (("half",1),("micro",1),("fp",0)):
        size=[(tiny if denom else ~pos).sum() for pos,tiny,_ in labels]
        row[k+"_pp"]=100*np.mean(per[:,EVENTS.index(k)]/size)
    row["delta_ms"]=row["target_ms"]-row["mean_ms"]
    row["delta_p95"]=row["target_p95"]-row["p95_ms"]
    return row,leaves


def main():
    price,audit,quality=parents()[:3]
    lock=read(price)
    live=lock["source"]
    assert read(audit)["source"]==live
    info=read(live)
    assert info["jobs"]==read(quality)["jobs"][:7]
    routes=list(plan(info["jobs"]))
    keys=[r.name for r in routes]
    work=costs(live,info)
    prices,neighbors=compare(routes,work)
    for records_now,file in ((prices,"prices.csv"),(neighbors,"neighbors.csv")):
        for calc,old in zip(records_now,records(price,file),strict=True):
            assert list(calc)==list(old)
            for k in calc:
                if type(calc[k]) is str:
                    assert calc[k]==old[k]
                else:
                    assert np.isclose(calc[k],float(old[k]))
    timing={v["arm"]:v for v in records(audit,"macro.csv")}
    for x in prices:
        ref=timing[x["arm"]]
        for k,v in (("mean_ms","mean_ms"),("forward","forward_ms"),("reverse","reverse_ms")):
            assert np.isclose(x[k],float(ref[v]))
    rng=np.random.default_rng(7704)
    batches=[observations(quality,p,keys,rng) for p in P]
    index=np.concatenate([a[-1] for a in batches],1)
    info=[(*u[2],u[1]) for u in batches]
    x=np.concatenate([u[0] for u in batches],axis=1)
    counts=np.cumsum([0]+[u[0].shape[1] for u in batches])
    assert x.shape==(8,506,len(keys),len(CHECK)) and index.shape==(BOOT,506)
    y=x.mean(0).sum(0)
    original={r["arm"]:r for r in records(quality,"all.csv")}
    np.testing.assert_allclose(y,[[float(original[k][v]) for v in CHECK] for k in keys],atol=1.e-10)
    data=x,counts,info,index
    all_rows=[];products=[];cache={}
    for args in proposals(keys,prices,neighbors,y):
        expired()
        r,per=paired(keys,data,work,*args,cache)
        all_rows.append(r)
        products.extend(per)
    base=[r for r in all_rows if r["selector"]=="both"]
    post=[r for r in all_rows if r["selector"]=="posthoc"]
    table("both.csv",base)
    table("stress.csv",post)
    table("products.csv",[r for r in products if r["selector"] in ("both","posthoc")])
    table("sensitivity.csv",[r for r in all_rows if r["selector"] in ("forward","reverse")])
    table("paired.csv",all_rows)
    dump_metrics([metric("DINO77d","six-dev",r["arm"]+"."+r["family"]+"."+r["choice"],
                 "R30_half_delta",r["half"],"items","both.csv") for r in base])
    save("summary.json",dict(price=price,audit=audit,quality=quality,source=live,draws=BOOT,seed=7704,
        products=len(products),comparisons=len(all_rows),stress=len(post),corridors=len(base),
        design="Timing on initial bank T16, quality R30 average of all eight. Independent pre-request arm draw. "
               "Paired percentiles conditional on fitted menu, fixed timing and choices. Post-hoc bounds use labels."))


if __name__=="__main__":
    main()
