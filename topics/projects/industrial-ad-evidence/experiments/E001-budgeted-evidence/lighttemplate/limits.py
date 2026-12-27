"""D60e. Independent witnesses, rigorous exclusion, finite candidate ladders."""
import sys
from collections import defaultdict
import numpy as np
from common import expired,parent_file,save,sha
from crossdata.records import CATS,V03,LOCK,samples
from lighttemplate.cert import Engine,S
from lighttemplate.axes import P,SHAPES
from mapfusion.subpixel import SUB
from scorecard import parents,read,table,metric,dump_metrics
from shiftlight.score import load
from vten.maskaudit import masks

ARMS=("b11","b12","live98","live392")
FIELDS=("score","ix","field","point")
PAIRS=np.stack(np.triu_indices(32,1),axis=1)
ORACLES=("vh","original","far8","any8","far32","any32")

def maps(p,job,c2,d1,native):
    raw={}
    with np.load(parent_file(job,p+".npz")) as f:
        for k in ARMS:
            raw["square",k]={v:f[k+"."+v] for v in FIELDS}
    if native:
        assert p==P
        with np.load(parent_file(c2,p+".npz")) as f:
            raw["native","b11"]={v:f["native."+("" if v=="field" else "square.")+v] for v in FIELDS}
        with np.load(parent_file(d1,"native.npz")) as f:
            for k in ARMS[1:]:
                raw["native",k]={v:f[k+"."+("" if v=="field" else "square.")+v] for v in FIELDS}
    return raw

def coords(ix,h,w,nh,nw):
    assert S%(2*nh)==S%(2*nw)==0
    y,x=np.divmod(np.asarray(ix,dtype=np.int64),nw)
    assert (y>=0).all() and (y<nh).all()
    return np.stack([(2*y+1)*h*(S//(2*nh)),(2*x+1)*w*(S//(2*nw))],axis=-1)

def candidate(f,info,i,grid,h,w,truth):
    nh,nw=SHAPES[grid]
    ix=info["ix"][i]
    field=info["field"][i]
    score=info["score"]
    flag=score[i]>max(score[:16])
    assert score[i]==field[ix].astype(float).mean()
    order=np.argsort(-field,kind="stable")
    assert ix[0]==order[0]
    sites=np.r_[ix,order[~np.isin(order,ix)][:30]]
    assert len(np.unique(sites))==32
    y,x=np.divmod(sites,nw)
    a,b=PAIRS.T
    far=(((y[a]-y[b])*nw)**2+((x[a]-x[b])*nh)**2)*1024**2>(32*nh*nw)**2
    assert far[0]
    pos=coords(sites,h,w,nh,nw)
    vh=coords(info["point"][i],h,w,nh*SUB,nw*SUB)
    pairs=np.concatenate((pos[PAIRS],vh[None]))
    val=f.score(pairs)
    choices={"vh":len(PAIRS),"original":0}
    for n in (8,32):
        for key,valid in (("far",far&(b<n)),("any",b<n)):
            j=np.where(valid,val[:-1],-1).argmax()
            assert val[j]>=val[0]
            choices[key+str(n)]=j
    assert tuple(choices)==ORACLES
    for key in ("far","any"):
        assert val[choices[key+"32"]]>=val[choices[key+"8"]]
    assert val[choices["any32"]]==val[:-1].max()
    best=val.argmax()
    assert np.any(pairs[best,0]!=pairs[best,1])
    return dict(alarm=int(flag),**{k:int(val[j]) for k,j in choices.items()},
                best=int(val[best]),**dict(zip(("cy1","cx1","cy2","cx2"),pairs[best].ravel(),strict=True)))

def product(p,job,geo,c2,d1,engine,native):
    refs,rows=samples(p)
    rec=read(job,p+".json")
    assert rec["refs"]==[r["id"] for r in refs] and rec["ids"]==[r["id"] for r in rows]
    if native:
        assert rec["ids"]==read(c2)["ids"]==read(d1)["ids"]
    d=load(geo,p)
    h,w,k=[int(d[j]) for j in ("height","width","k")]
    raw=maps(p,job,c2,d1,native)
    groups=defaultdict(list)
    for scene,ids in enumerate(d["take"]):
        if not d["tiny"][ids[0]]:
            continue
        assert d["tiny"][ids].all()
        for i in ids:
            gt=masks(rows[i+16])
            groups[sha(gt.astype("<i8").tobytes())].append((i,scene,gt))
    evidence=[];records=[]
    for token,items in groups.items():
        expired()
        gt=items[0][2]
        engine.frame(h,w,k,gt)
        tab=[]
        for i,scene,m in items:
            expired()
            np.testing.assert_array_equal(m,gt)
            for (grid,model),values in raw.items():
                result=candidate(engine,values,i+16,grid,h,w,len(gt))
                if grid=="square":
                    assert result["vh"]==int(d[model+".pixels"][i,0,0])
                meta=dict(product=p,scene=scene,light=d["lights"][i],grid=grid,arm=model,
                     size=len(gt),need=engine.need,mask=token)
                tab.append(dict(**meta,**result))
        # The proof is independent of the detector pool. Upgrade only with a real witness.
        cert=engine.solve()
        best=max(tab,key=lambda v:v["best"])
        if best["best"]>=engine.need:
            assert cert["code"]!=0
        code=1 if best["best"]>=engine.need else cert["code"]
        evidence.append(dict(product=p,mask=token,size=len(gt),need=engine.need,k=k,frames=len(items),
                       **cert,candidate=best["best"],classification=code))
        records.extend(dict(**r,classification=code) for r in tab)
        print(p,items[0][1],len(gt),len(items),cert["nodes"],code,flush=True)
    return evidence,records

def aggregate(rows):
    by=defaultdict(list)
    for r in rows:
        cond="regular" if r["light"]=="regular" else "shifted"
        for p in (r["product"],"all"):
            if p=="all" and r["grid"]!="square":
                continue
            by[p,r["grid"],r["arm"],cond].append(r)
    result=[]
    for (p,grid,arm,cond),sub in by.items():
        scores=defaultdict(list)
        for r in sub:
            c=r["classification"]
            ok=int(c==1)
            a=r["alarm"]
            item=dict(positive=a,feasible=ok,impossible=int(c==0),unknown=int(c<0),
                feasible_alarm=ok*a,impossible_alarm=(c==0)*a,unknown_alarm=(c<0)*a,
                lost_alarm=ok*(1-a),possible_alarm=(c!=0)*a)
            for key in ORACLES:
                good=int(r[key]>=r["need"])
                assert not good or ok
                item[key]=good
                item[key+"_alarm"]=a*good
                item[key+"_cover"]=r[key]/r["size"]
            scores[r["product"],r["scene"]].append(item)
        n=len(scores)
        u=dict(product=p,grid=grid,arm=arm,condition=cond,n=n)
        for k in item:
            total=sum(np.mean([s[k] for s in group]) for group in scores.values())
            u[k]=total/n if k.endswith("_cover") else total
        assert abs(u["feasible"]+u["impossible"]+u["unknown"]-n)<1e-8
        result.append(u)
    return result

def main():
    v03,job,geo,c2,d1,checker=parents()[:6]
    assert v03==V03 and read(d1)["c2"]==c2 and read(c2)["geo"]==geo and read(c2)["source"]==job
    assert all(read(i)["manifest"]==LOCK for i in (job,geo,c2,d1,checker))
    engine=Engine()
    assert read(checker)["compiler"]["source"]==engine.meta["source"]
    scope=sys.argv[1]
    assert scope in ("sheet","all")
    proof=[];rows=[]
    if scope=="all":
        old=parents()[6]
        assert read(old)["compiler"]["source"]==engine.meta["source"] and read(old)["source"]==job
        assert read(old)["scope"]=="sheet"
    for p in ((P,) if scope=="sheet" else CATS):
        e,z=product(p,job,geo,c2,d1,engine,scope=="sheet")
        rows.extend(z);proof.extend(e)
    summary=aggregate(rows)
    if scope=="all":
        import csv
        with parent_file(old,"bounds.csv").open() as f:
            check={(r["condition"],r["arm"]):r for r in csv.DictReader(f) if r["product"]==P and r["grid"]=="square"}
        for x in summary:
            if x["product"]==P:
                prior=check[x["condition"],x["arm"]]
                for k in x:
                    if k not in ("condition","arm","grid","product"):
                        np.testing.assert_allclose(x[k],float(prior[k]),rtol=0,atol=1.e-10)
    assert {r["n"] for r in summary if r["product"]=="all"}=={8 if scope=="sheet" else 35}
    table("proof.csv",proof);table("witness.csv",rows)
    table("bounds.csv",summary)
    dump_metrics([metric("DINO60e-"+scope,"AD2-dev",v["arm"]+"."+v["condition"],
        "far32_half",v["far32"],"count","bounds.csv") for v in summary if v["product"]=="all"])
    save("summary.json",dict(scope=scope,manifest=LOCK,source=job,compiler=engine.meta,rows=len(rows),
         tests=497*len(rows),masks=len(proof),nodes=sum(int(z["nodes"]) for z in proof),
         original="Strictly fixed original two peak centres and original VH; anchors chosen on square-normalized far32.",
         scale=S,decision="1 witness, 0 proof of exclusion, -1 unresolved",step=16,limit=30000))

if __name__=="__main__":
    main()
