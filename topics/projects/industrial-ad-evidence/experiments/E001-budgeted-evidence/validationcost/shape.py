"""DINO33e. Same threshold donors and same geometry across operational arms."""
import csv
from collections import defaultdict
import numpy as np
from common import expired,save,parent_file
from scorecard import parents,read,table
from validationcost.project import P,BLOCKS,HIGH
from validationcost.law import ranklaw,plans,joint
from validationcost.compare import donor,comparison,total,aggregate
from smalltower.pairs import gate
BLOCK=BLOCKS[:-1]
MODES=("fixed","need","mix","wide","farWide","guardWide","positive")
SHAPE=("circle","inverse","axis")
END=("hit","half","cover","all_half","two_hit","two_half","ends_hit","ends_half","ends_cover")

def obs(d,a,s,h,shape,mode,n,mask,r,diam):
    tiny,y=d["tiny"],d["y"]
    fixed=mode=="fixed"
    key=("s" if fixed else "d")+str(h)
    z=donor(d,key,mask,n)
    t,w=ranklaw(z,n or 1,r)
    t=t[:,None]
    flag=d[key][-len(y):]>t
    if fixed:
        call=flag&False
        ix=np.full(flag.shape,3)
    else:
        x=d["s280"][-len(y):]
        far=d["distance"]>100
        low=int(mode in ("mix","farWide","guardWide"))
        add={"wide":far,"farWide":far,"guardWide":far&(a["gap"]<=1),"positive":True}.get(mode,False)
        call=gate(x,t,"r15")|((x-1.5>t)&add)
        ix=np.where(call,2,low)
    dist=np.take_along_axis(a["dist"].T,ix,axis=0)
    use=(dist>diam) if shape=="inverse" else np.full(ix.shape,shape=="axis")
    v=a["vals"][np.arange(len(y)),ix,use.astype(int),1,:]*flag[:,:,None]
    out=dict(micro=flag[:,tiny].sum(1),fp=flag[:,~y].sum(1),calls=call.sum(1),
             axis=(use&flag).sum(1),**dict(zip(END,v.sum(1).T)))
    assert np.isin(v[:,:,1],(0.,1.)).all()
    out["half"]=out["half"].astype(np.int64)
    out["macro_half"]=out["half"]/tiny.sum()
    out["macro_cover"]=out["cover"]/tiny.sum()
    detail={k:w@u for k,u in out.items()}
    if not n:
        old=s[mode,shape]
        for k,u in detail.items():
            if k in old:
                assert abs(float(old[k])-u)<1.e-10,(mode,shape,k,old[k],u)
    assert not v[:,~tiny,1].any()
    return z,w,detail,out,flag[:,tiny],v[:,tiny,1].astype(bool),flag[:,~y]

def names(h,mode):
    return f"s{h}" if mode=="fixed" else f"d{h}."+mode

def load(k,p,proj,lookup,truth):
    with np.load(parent_file(proj,p+"."+k+".npz")) as a:
        d={u:a[u] for u in a.files}
    L=len(d["y"])
    data={}
    for h in HIGH:
        run=lookup[h,k]
        with np.load(parent_file(run,p+"."+k+".npz")) as a:
            v={key:a[key] for key in ("vals","gap","dist","long")}
            for x,y in (("sep","distance"),("positive","y"),("tiny","tiny")):
                np.testing.assert_array_equal(a[x],d[y])
            for x,y in (("x","s280"),("y",f"s{h}"),("s",f"d{h}")):
                np.testing.assert_array_equal(a[x],np.r_[d[y][:16],d[y][-L:]])
            for i,name in enumerate(("s280","mix",f"d{h}",f"s{h}")):
                np.testing.assert_array_equal(v["vals"][d["tiny"],i,0,:,2],d[name+"area"])
            data[h]=(v,truth[h,k,p])
    return d,data

def pairs():
    for s in HIGH:
        get=lambda m:names(s,m)
        for mode in ("farWide","guardWide","mix","wide","positive"):
            for b in ("s784","s588"):
                yield get(mode),b
        for a,b in (("mix","need"),("wide","need"),("farWide","mix"),("guardWide","mix"),
                    ("farWide","wide"),("farWide","positive"),("guardWide","farWide")):
            yield get(a),get(b)
    yield "s784","s588"

def main():
    proj,price,quota,bank=parents()[:4]
    assert read(quota)["prior"]==price
    lookup={};truth=defaultdict(dict)
    for run in read(bank)["source"]:
        cfg=read(run)
        h=cfg["last"]
        assert cfg["source"]==read(proj)["sources"][HIGH.index(h)] and list(END)==cfg["endpoints"]
        for b in cfg["blocks"]:
            if b in BLOCK: lookup[h,b]=run
        with parent_file(run,"by.csv").open() as f:
            for row in csv.DictReader(f):
                if row["budget"]=="2048": truth[h,row["block"],row["product"]][row["mode"],row["shape"]]=row
        diam=cfg["diameter"]
        assert abs(diam-2*np.sqrt(2048/(2*np.pi)))<1.e-10
    methods=[names(h,m) for h in HIGH for m in MODES]
    check={(r["block"],r["rule"],r["high"]):float(r["base_half"])+float(r["score"])
           for r in csv.DictReader(parent_file(quota,"quota.csv").open()) if r["quota"]=="wide" and r["base"]=="mix"}
    summary=[];detail=[];contrast=[]
    for b in BLOCK:
        expired()
        print(b,flush=True)
        allp=[load(b,p,proj,lookup,truth) for p in P]
        for rule,mask,n,r in plans(allp[0][0]["rest"]):
            if rule=="R16c": continue
            cache={}
            for shape in SHAPE:
                args=dict(block=b,rule=rule,shape=shape)
                obslist=[]
                for d,a in allp:
                    obslist.append({names(h,m):obs(d,*a[h],h,shape,m,n,mask,r,diam) for h in HIGH for m in MODES})
                for method in methods:
                    rows=[u[method][2] for u in obslist]
                    detail.extend(dict(**args,product=p,arm=method,**z) for p,z in zip(P,rows))
                    result=aggregate(rows)
                    if shape=="circle" and method.endswith("farWide"):
                        assert abs(result["half"]-check[b,rule,method[1:4]])<1e-10
                    summary.append(dict(**args,arm=method,**result))
                for a,b0 in pairs():
                    parts=[];rows=[];delta=[]
                    for p,src in zip(P,obslist):
                        key=p,a.split(".")[0],b0.split(".")[0]
                        if key not in cache:
                            cache[key]=joint(src[a][0],src[b0][0],n or 1,r)
                        z,h=comparison(src[a],src[b0],cache[key])
                        rows.append(z);parts.append(h["half"])
                        delta.append(src[a][2]["macro_half"]-src[b0][2]["macro_half"])
                    contrast.append(dict(**args,a=a,b=b0,**aggregate(rows),**total(parts),
                        macro=np.mean(delta),min5=(sum(delta)-max(delta))/5,max5=(sum(delta)-min(delta))/5,
                        better=sum(u>1e-10 for u in delta)))
    table("by.csv",detail);table("summary.csv",summary);table("contrast.csv",contrast)
    save("summary.json",dict(projection=proj,prices=price,quota=quota,sources=bank,blocks=BLOCK,methods=methods,
        endpoints=END,diameter=diam,check="T16 against D29f5, circle farWide against D33c. Paired across methods within each shape only.",
        denominators={k:sum(int(truth[784,"8x0",p]["mix","circle"][k]) for p in P) for k in ("long","separated","ntiny","anomaly")}))
if __name__=="__main__":
    main()
