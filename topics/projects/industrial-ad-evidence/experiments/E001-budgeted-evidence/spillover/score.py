"""MC01. Count grouped reversals and signed margins, one source per cluster."""
from collections import defaultdict
import itertools
import sys
import numpy as np
from common import PRODUCTS,EXPAND,parent_file,read_jsonl,save
from scorecard import parents,read,metric,table,dump_metrics

PRODUCT=PRODUCTS+EXPAND


def retrieval(job):
    prior=read(job)
    rows=read_jsonl(parent_file(job,"events.jsonl"))
    assert prior["n"]==len(rows)
    labels=prior["protocol"]["labels"]
    left,right=labels["Left"],labels["Right"]
    paired=defaultdict(dict)
    for r in rows:
        key=(r["product"],r["j"],r["q"])
        assert r["order"] not in paired[key]
        paired[key][r["order"]]=r
    order=[]
    layers=[]
    for (p,j,q),pair in paired.items():
        assert set(pair)=={1,-1} and pair[1]["id"]==pair[-1]["id"]
        for layer,slots in pair[1]["stats"].items():
            for k,x in slots.items():
                y=pair[-1]["stats"][layer][k]
                assert x["changed"]==y["changed"] and x["peak"]==y["peak"]
                assert np.isclose(x["relative"],y["relative"],rtol=1.e-5)
                layers.append(dict(product=p,j=j,q=q,layer=layer,slot=k,**x))
        for a in prior["arms"]:
            shape=(2,2,4)
            gap=np.zeros(shape)
            free=np.zeros(shape)
            rng=np.ones(shape)
            for t,h,w in itertools.product(range(2),range(2),range(4)):
                s=1-2*t
                name=".".join((a,prior["words"][w],prior["codes"][h]))
                item=pair[s]["obs"][name]
                assert item["gap"]==item["logits"][0]-item["logits"][1]
                assert item["first"]==item["top"][0]
                sign=s*(1-2*h)
                gap[t,h,w]=item["gap"]*sign
                free[t,h,w]=(int(item["first"]==left)-int(item["first"]==right))*sign
                rng[t,h,w]=int(item["first"] in (left,right))
            z=gap[:,:1,:2]*np.array([1,-1])
            both=(gap[:,:,:2]*np.array([1,-1]))>0
            native=free[:,:1,:2]*np.array([1,-1])
            # Balanced main single answer. j and q vary independently across each product.
            h=(q+j)%2
            row=dict(product=p,j=j,q=q,arm=a,
                single=int(z[h,0,0]>0),single_free=int(native[h,0,0]>0),single_tie=int(z[h,0,0]==0),
                single_outside=int(rng[h,0,0]==0),
                red=int(both[:,0,0].all()),blue=int(both[:,0,1].all()),
                joint=int((z>0).all()),free=int((native>0).all()),both=int(both.all()),
                any_tie=int((z==0).any()),wrong=int((z<0).all()),
                outside=int(not rng[:,0,:2].all()),fliplabel=int(both[:,1,:].all()),
                d_red=int((gap[:,0,2]>0).all()),d_blue=int((gap[:,0,2]<0).all()),
                n_red=int((gap[:,0,3]>0).all()),n_blue=int((gap[:,0,3]<0).all()))
            for k,x in (("main",gap[:,0,:].mean(0)),("cross",gap.mean((0,1)))):
                R,B,D,N=x
                C=(R-B)/2
                Q=(D-N)/2
                row.update({k+"_"+v:float(y) for v,y in dict(red=R,blue=B,defective=D,normal=N,
                   color=C,quality=Q,dominant=C-abs(Q),positive=C>0).items()})
            order.append(row)
    return order,layers


def summary(arm,rows,p="all",q=-1):
    allrows=[v for v in rows if v["arm"]==arm and (p=="all" or v["product"]==p) and (q==-1 or v["q"]==q)]
    assert allrows
    y=dict(product=p,q=q,arm=arm,n=len(allrows))
    for field in allrows[0]:
        if field in ("product","j","q","arm"):
            continue
        op=np.mean if field.startswith(("main_","cross_")) else np.sum
        y[field]=op([r[field] for r in allrows])
    groups=defaultdict(list)
    for r in allrows:
        groups[r["product"],r["j"]].append(r)
    y["items"]=len(groups)
    for name in ("joint","both","free"):
        g=[all(x[name] for x in part) for part in groups.values()]
        y[name+"_all"]=sum(g)
    return y


def main():
    if "probe" in sys.argv:
        job=parents()[0]
        assert read(job)["part"]=="probe"
        rows,layers=retrieval(job)
        table("one.csv",rows)
        table("one_layer.csv",layers)
        save("summary.json",dict(job=job,probe=True,items=1))
        return
    jobs=parents()[:2]
    pilot=read_jsonl(parent_file(parents()[2],"events.jsonl"))
    assert len(pilot)==2 and pilot==read_jsonl(parent_file(jobs[0],"events.jsonl"))[:2]
    assert read(parents()[2],"checks.json")==read(jobs[0],"checks.json")
    cfg=read(jobs[0])
    assert [read(job)["part"] for job in jobs]==["a","b"]
    for key in ("old","protocol","arms","words","codes"):
        assert cfg[key]==read(jobs[1])[key]
    assert cfg["words"]==["red","blue","defective","normal"] and cfg["codes"]==["LR.p.p","LR.m.p"]
    rows=[]
    layers=[]
    for j in jobs:
        x,y=retrieval(j)
        rows.extend(x)
        layers.extend(y)
    arms=cfg["arms"]
    assert len(set((r["product"],r["j"],r["q"],r["arm"]) for r in rows))==len(rows)==24*4*6
    old=read_jsonl(parent_file(cfg["old"],"events.jsonl"))
    old_by={}
    for r in old:
        old_by[r["product"],r["j"],r["order"]]=r
    assert len(old_by)==48
    broad=[]
    for p in PRODUCT:
        for j in range(4):
            correct=[]
            for code,lab in zip(cfg["codes"],(1,-1),strict=True):
                for sign in (1,-1):
                    for w,polarity in (("red",1),("blue",-1)):
                        entry=old_by[p,j,sign]["obs"][w+"."+code]
                        correct.append(entry["gap"]*sign*lab*polarity>0)
            broad.append(dict(product=p,joint=int(all(correct[:4])),both=int(all(correct))))
    table("broad.csv",[dict(product=p,n=len(g),joint=sum(x["joint"] for x in g),both=sum(x["both"] for x in g))
                     for p in ("all",)+PRODUCT for g in [[r for r in broad if p=="all" or r["product"]==p]]])
    summaries=[summary(a,rows) for a in arms]
    shifts=[]
    for a in arms:
        for b in ("full","target"):
            if a==b:
                continue
            for k in ("joint","both","free","single"):
                def outcome(arm):
                    return {(r["product"],r["j"],r["q"]):r[k] for r in rows if r["arm"]==arm}
                x,y=outcome(a),outcome(b)
                assert len(x)==96 and x.keys()==y.keys()
                shifts.append(dict(arm=a,ref=b,quantity=k,win=sum(x[i]>y[i] for i in x),loss=sum(x[i]<y[i] for i in x),
                           common=sum(x[i] and y[i] for i in x),neither=sum(not (x[i] or y[i]) for i in x)))
    table("shifts.csv",shifts)
    tables=[summary(a,rows,p=p) for a in arms for p in PRODUCT]
    pos=[summary(a,rows,q=q) for a in arms for q in range(4)]
    spread=[]
    for b,k in itertools.product(("input","7","8","16","24","32","merger"),arms[2:]):
        obs=[s for s in layers if s["layer"]==b and s["slot"]==k]
        assert len(obs)==96
        x=np.array([r["relative"] for r in obs])
        spread.append(dict(layer=b,slot=k,n=len(obs),mean=x.mean(),median=np.median(x),min=x.min(),max=x.max(),
                changed=sum(r["changed"] for r in obs),peak=max(r["peak"] for r in obs)))
    rng=np.random.default_rng(79001)
    # Resample sources within product. Keep all four quadrants tied.
    draw=(rng.integers(0,4,size=(4096,6,4))+np.arange(6)[None,:,None]*4).reshape(4096,24)
    ci=[]
    fields=("joint","both","free","single","main_color","main_quality","main_dominant")
    def values(a):
        by={(r["product"],r["j"],r["q"]):r for r in rows if r["arm"]==a}
        return np.asarray([[[by[p,j,q][t] for t in fields] for q in range(4)]
            for p in PRODUCT for j in range(4)]).mean(1)
    v={a:values(a) for a in arms}
    for a in arms:
        for base in (None,"target","full"):
            if a==base:
                continue
            x=v[a]-(0 if base is None else v[base])
            low,high=np.quantile(x[draw].mean(1),[.025,.975],axis=0)
            for t,m,l,h in zip(fields,x.mean(0),low,high,strict=True):
                ci.append(dict(arm=a,ref=base or "zero",field=t,value=m,lo=l,hi=h))
    for name,data in dict(total=summaries,by=tables,position=pos,spread=spread,paired=ci,individual=rows,layers=layers).items():
        table(name+".csv",data)
    dump_metrics([metric("MC01","six-trainfit",r["arm"],"joint",r["joint"],"item-quadrants","total.csv") for r in summaries])
    save("summary.json",dict(jobs=jobs,arms=arms,items=24,pairs=96,queries=9216,seed=79001,bootstrap=4096))


if __name__=="__main__":
    main()
