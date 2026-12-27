"""DINO33b. Expected outcomes and full paired distributions of counts across six products."""
from collections import defaultdict
import numpy as np
from common import expired,save,parent_file
from scorecard import parents,table,read
from validationcost.project import P,BLOCKS,METHODS,HIGH,MODES,flags,outcome
from validationcost.law import plans,ranklaw,joint,verify

def donor(d,arm,mask,n):
    x=d[arm.split(".")[0]]
    return x[16:16+len(mask)][mask] if n else np.array([x[:16].max()])

def panel(d,mask,n,r):
    y,tiny=d["y"],d["tiny"]
    allobs={}
    for arm in METHODS:
        src=donor(d,arm,mask,n)
        t,w=ranklaw(src,n or 1,r)
        t=t[:,None]
        flag,need,early,call=flags(d,arm,t)
        _,_,cov=outcome(d,arm,t)
        _,_,small=outcome(d,arm,t,0)
        f=flag[:,tiny]
        by=dict(micro=f.sum(1),tp=flag[:,y].sum(1),fp=flag[:,~y].sum(1),
            joint=(cov>0).sum(1),half=(cov>=.5).sum(1),cover=cov.mean(1),half512=(small>=.5).sum(1),
            calls=call.sum(1),calls_neg=call[:,~y].sum(1),early=early.sum(1),
            early_tiny=early[:,tiny].sum(1),required=need.sum(1))
        by.update(macro_recall=by["micro"]/tiny.sum(),macro_half=by["half"]/tiny.sum(),
                  macro_fpr=by["fp"]/(~y).sum(),macro_calls=by["calls"]/len(y))
        z={name:w@v for name,v in by.items()}
        z["fpr5"]=w@(by["macro_fpr"]<=.05)
        allobs[arm]=(src,w,z,by,f,cov>=.5,flag[:,~y])
    return allobs

def dist(h,w):
    low=int(h.min())
    return low,np.bincount((h-low).ravel(),weights=w.ravel())

def total(parts):
    low=0;v=np.ones(1)
    for i,w in parts:
        low+=i
        v=np.convolve(v,w)
    assert abs(v.sum()-1)<1.e-12
    xx=np.arange(len(v))+low
    q=xx[np.searchsorted(v.cumsum(),[.05,.95])]
    return dict(avg=v@xx,q05=q[0],q95=q[1],plus=v[xx>0].sum(),minus=v[xx<0].sum())

def pairs():
    for s in HIGH:
        for i,v in enumerate(MODES):
            a=f"d{s}.{v}"
            for b in ("s588","s784",*(f"d{s}.{h}" for h in MODES[:i])):
                yield a,b
    yield "s784","s588"
    for v in MODES:
        yield "d784."+v,"d588."+v

def comparison(a,b,w):
    xa,wa,za,va,fa,ha,na=a
    xb,wb,zb,vb,fb,hb,nb=b
    def same(x,y):
        return np.sum(w*(x.astype(float)@y.T))
    gain=same(ha,fb&~hb)
    loss=same(fa&~ha,hb)
    up=same(ha,~fb)
    down=same(~fa,hb)
    detail=dict(both=same(fa,fb),geo_up=gain,geo_down=loss,geo=gain-loss,
                one_up=up,one_down=down,one=up-down,micro_up=same(fa,~fb),micro_down=same(~fa,fb),
                fp_up=same(na,~nb),fp_down=same(~na,nb))
    h={k:dist(va[k][:,None]-vb[k],w) for k in ("half","micro","fp","calls")}
    for k,v in (("half",gain-loss+up-down),("micro",detail["micro_up"]-detail["micro_down"]),
                ("fp",detail["fp_up"]-detail["fp_down"])):
        assert abs(za[k]-zb[k]-v)<1e-10
    return detail,h

def aggregate(rows,macros=()):
    assert len(rows)==6
    return {k:(np.mean(v) if k.startswith("macro") or k in macros else np.prod(v) if k=="fpr5" else np.sum(v))
            for k in rows[0] for v in [[r[k] for r in rows]]}

def main():
    prior=parents()[0]
    cases=verify()
    assert list(BLOCKS)==read(prior)["blocks"]
    by=[];summary=[];detail=[];contrasts=[]
    for block in BLOCKS:
        expired()
        print(block,flush=True)
        data=[]
        for p in P:
            with np.load(parent_file(prior,p+"."+block+".npz")) as a:
                data.append({k:a[k] for k in a.files})
        rest=data[0]["rest"]
        assert all(np.array_equal(z["rest"],rest) for z in data)
        for rule,mask,n,r in (*plans(rest),*plans(rest,True)):
            args=dict(block=block,rule=rule,n=n,r=r)
            obs=[panel(d,mask,n,r) for d in data]
            for arm in METHODS:
                rows=[u[arm][2] for u in obs]
                by.extend(dict(**args,arm=arm,product=p,tiny=d["tiny"].sum(),negative=(~d["y"]).sum(),**v)
                       for p,d,v in zip(P,data,rows))
                agg=aggregate(rows,("cover",))
                for key in ("half","micro","fp","calls"):
                    m=total([dist(u[arm][3][key],u[arm][1]) for u in obs])
                    assert abs(m["avg"]-agg[key])<1.e-10
                    agg.update({key+"_"+k:v for k,v in m.items() if k in ("q05","q95")})
                summary.append(dict(**args,arm=arm,**agg))
            cache={}
            for a,b in pairs():
                rows=[];law=defaultdict(list);delta=[]
                for p,u in zip(P,obs):
                    key=p,a.split(".")[0],b.split(".")[0]
                    if key not in cache:
                        cache[key]=joint(u[a][0],u[b][0],n or 1,r)
                    comp,h=comparison(u[a],u[b],cache[key])
                    rows.append(comp)
                    delta.append(u[a][2]["macro_half"]-u[b][2]["macro_half"])
                    detail.append(dict(**args,a=a,b=b,product=p,delta=delta[-1],**comp))
                    for k,v in h.items(): law[k].append(v)
                q=dict(**args,a=a,b=b,**aggregate(rows),macro_delta=np.mean(delta),loo_min=(sum(delta)-max(delta))/5,
                       loo_max=(sum(delta)-min(delta))/5,products_better=sum(z>1.e-10 for z in delta))
                for k,parts in law.items():
                    q.update({k+"_"+v:h for v,h in total(parts).items()})
                assert abs(q["geo"]+q["one"]-q["half_avg"])<1.e-10
                contrasts.append(q)
    for name,items in (("by",by),("summary",summary),("decompose",detail),("pairs",contrasts)):
        table(name+".csv",items)
    save("summary.json",dict(prior=prior,cases=cases,rows=len(by),pairs=len(contrasts),scope="common subset per product. Products independent. Cutoff strictly exceeded. same* from the complementary 32 only."))
if __name__=="__main__":
    main()
