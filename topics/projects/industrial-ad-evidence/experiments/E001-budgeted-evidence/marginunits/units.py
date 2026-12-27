"""D56a. Exact order statistics with an arbitrary positive high-arm multiplier."""
from collections import defaultdict
from fractions import Fraction
from math import comb
import numpy as np
import pandas as pd
from common import OUT, expired, parent_file, save
from contrast.score import P
from learnallocation.audit import load
from learnallocation.fit import NAMES
from learnallocation.prepare import REPS
from reexpand.allocation import margin
from scorecard import dump_metrics, metric, parents, read

DEN=comb(56,30)
MASS=[[sum(comb(i,j)*comb(56-i,30-j) for j in range(r)) for i in range(57)] for r in (2,1)]
PROB=np.array(MASS,dtype=float)/DEN
COLS=("half","fp","micro","Rc","center","hi_half","hi_fp")
C=len(COLS)
PLANS={"signed":"quota.other.signed","risk":"quota.other.risk","tiny":"quota.other.tiny",
       "maximum":"quota.maximum","98":"fixed.98","196":"fixed.196","392":"fixed.392"}
GRID={"half":.5,"small":.8,"base":1.,"large":1.25,"double":2.}
PAIRS=[("signed","risk"),("signed","196"),("risk","196"),("tiny","196"),
       ("signed","maximum"),("risk","maximum"),("tiny","risk"),("tiny","392"),("signed","392"),
       ("risk","392"),("maximum","196")]


def units(source,model):
    assert read(model)["source"]==source and read(model)["names"]==list(NAMES)
    for rep in REPS:
        for fold in range(8):
            expired()
            for product in P:
                data=load(source,f"{product}-{fold}.test.npz")
                for side in (0,1):
                    m=load(model,f"{product}-{fold}.{rep}.{side}.npz")
                    ix=m["ix"]; n=len(ix)
                    acts={k:m["quota"][16:,NAMES.index(v[6:])] for k,v in PLANS.items() if v.startswith("quota.")}
                    assert all(v[:n].sum()==round(n/3) and v[n:].sum()==19 for v in acts.values())
                    risk=m["scores"][16:-56,NAMES.index("other.risk")]
                    acts.update({k:np.full(n+56,k=="392",bool) for k in ("98","196","392")})
                    for k,l in (("signed","risk"),("risk","signed")):
                        acts[k+"_"+l]=np.r_[acts[k][:n],acts[l][n:]]
                    meta=dict(rep=rep,fold=fold,product=product,side=side)
                    col={k:data[v][ix] for k,v in (("tiny","tiny"),("pos","pos"))}
                    scores={k:data[rep+k+".s"] for k in ("98","196","392")}
                    for loc in ("vh","center"):
                        col[loc]={k:data[rep+k+"."+loc][ix,1].astype(int) for k in scores}
                        assert all(not z[~col["tiny"]].any() for z in col[loc].values())
                    t=np.stack([scores[k][:16] for k in ("98","392")],axis=1)
                    ratio=t.std(0)[1]/t.std(0)[0]
                    sd=np.array([np.delete(t,j,axis=0).std(0) for j in range(16)])
                    factors=ratio*sd[:,0]/sd[:,1]
                    mx={k:np.r_[margin(v)[16+ix],margin(v)[-56:]] for k,v in scores.items()}
                    yield meta,ix,risk,acts,col,mx,ratio,factors


def score(q,b,h,v,c,tiny,neg,grid):
    """Columns are different candidate factors, h is the vector of high-arm query assignments."""
    z=(b[None,:,None]*grid[1]>=q[:,None,None]*grid[0]).sum(1)
    p,r=PROB[:,z]
    return np.array([v@p,neg@p,tiny@p,v@r,c@p,(v*h)@p,(neg*h)@p]).T,z


def piece(q,b,h,g):
    """Per query, emit positive rational breakpoints with blocker count increments.

    Equal scores always count as blockers. Increasing-count events happen at
    equality and decreasing-count events only on passing equality.
    """
    cross=(g!=h)&(((q>0)&(b>0))|((q<0)&(b<0)))
    start=int(np.count_nonzero((~cross)&(b>=q)))
    if not cross.any():
        return start,[]
    # All events for this query move in the same direction.
    sign=1 if bool(q>0)!=bool(h) else -1
    if sign<0:
        start+=int(cross.sum())
    a=Fraction(float(q))
    jumps=[]
    vals,mult=np.unique(b[cross],return_counts=True)
    for val,num in zip(vals,mult):
        w=Fraction(float(val))
        jumps.append((w/a if h else a/w,sign*int(num)))
    return start,sorted(jumps)


def build(store,start,q,b,h,g,v,ctr,tiny,neg):
    for i,t in enumerate(q):
        if not (tiny[i] or neg[i]):
            continue
        k,seq=piece(t,b,h[i],g)
        def reward(k):
            p=MASS[0][k]; r=MASS[1][k]
            return [p*int(v[i]),p*int(neg[i]),p*int(tiny[i]),r*int(v[i]),p*int(ctr[i]),
                    p*int(v[i] and h[i]),p*int(neg[i] and h[i])]
        old=reward(k)
        for j,m in enumerate(old):
            start[j]+=m
        for cut,step in seq:
            k+=step
            new=reward(k)
            if new!=old:
                delta=store[cut,step<0]
                for j in range(C):
                    delta[j]+=new[j]-old[j]
            old=new


def sweep(rep,stores,starts,rows):
    key=["rep","plan","mode"]
    raw=pd.DataFrame(rows)
    base=raw[(raw.rep==rep)&raw["mode"].isin(GRID)].groupby(key).sum(numeric_only=True)
    stamps={(Fraction(str(v)),False):k for k,v in GRID.items()}
    for plan,ev in stores.items():
        cur=starts[plan].copy()
        for k in sorted(set(stamps)|ev.keys()):
            if k in ev:
                cur=[x+y for x,y in zip(cur,ev[k])]
            if k in stamps:
                ref=base.loc[(rep,plan,stamps[k]),list(COLS)].values.astype(float)
                np.testing.assert_allclose(np.array(cur,dtype=float)/DEN,ref,rtol=0,atol=1.e-9)
    checked=[]
    for one,two in PAIRS:
        ev,other=stores[one],stores[two]
        cur=[a-b for a,b in zip(starts[one],starts[two])]
        points=sorted(set(k[0] for k in ev)|set(k[0] for k in other)|{Fraction(1)})
        trace=[]
        def add(left,right,kind):
            trace.append((left,right,kind,tuple(cur)))
        prev=Fraction(0)
        for cut in points:
            add(prev,cut,"open")
            for side in (False,True):
                a,b=ev.get((cut,side)),other.get((cut,side))
                if a:
                    cur=[x+y for x,y in zip(cur,a)]
                if b:
                    cur=[x-y for x,y in zip(cur,b)]
                if not side:
                    add(cut,cut,"tie")
            prev=cut
        add(prev,None,"open")
        unit=next(z for l,r,k,z in trace if l==r==1)
        for j,col in enumerate(COLS[:5]):
            for name,lo,hi in (("near",Fraction(4,5),Fraction(5,4)),("stress",Fraction(1,2),Fraction(2)),
                               ("all",Fraction(0),None)):
                valid=[(l,r,k,z) for l,r,k,z in trace if (r is None or r>lo or (r==lo and k=="tie"))
                        and (hi is None or l<hi or (l==hi and k=="tie"))]
                row=dict(rep=rep,contrast=one+"-"+two,band=name,metric=col,cuts=len(points),
                         base=unit[j]/(8*DEN),minimum=min(z[j] for _,_,_,z in valid)/(8*DEN),
                         maximum=max(z[j] for _,_,_,z in valid)/(8*DEN))
                for key,seq in (("left",reversed(valid)),("right",valid)):
                    def toward(l,r):
                        return (r is not None and r<=1) if key=="left" else l>=1
                    match=next(((l,r,k,z) for l,r,k,z in seq if toward(l,r) and z[j]*unit[j]<0),None)
                    if match:
                        l,r,k,z=match
                        x=r if key=="left" else l
                        row.update({key:float(x),key+"_exact":str(x),key+"_kind":k,
                                    key+"_fp":z[1]/(8*DEN),key+"_half":z[0]/(8*DEN)})
                checked.append(row)
    return checked


def main():
    src,model,scoreid=parents()[:3]
    prior=pd.read_csv(parent_file(scoreid,"half.csv")).set_index(["rep","fold","product","side","loc","plan"])
    rows=[]; crossed=[]; marked=[]; checks=0
    for rep in REPS:
        stores={k:defaultdict(lambda:[0]*C) for k in PLANS}
        starts={k:[0]*C for k in PLANS}
        for meta,ix,risk,acts,col,mx,ratio,factors in units(src,model):
            if meta["rep"]!=rep:
                continue
            n=len(ix)
            tiny=col["tiny"]; neg=~col["pos"]
            for plan,u in acts.items():
                h,g=u[:n],u[n:]
                low="196" if plan=="196" else "98"
                x=np.where(u,mx["392"],mx[low])
                q,b=x[:n],x[n:]
                v,ctr=[np.where(h,col[t]["392"],col[t][low]) for t in ("vh","center")]
                modes=dict(GRID,raw=ratio,**{"omit%02d"%i:f for i,f in enumerate(factors)})
                cc=np.array(list(modes.values()))[None,None,:]
                a=np.where(h[None,:,None].transpose(1,0,2),cc,1.)
                d=np.where(g[None,:,None],cc,1.)
                both,z=score(q,b,h,v,ctr,tiny,neg,(a,d))
                orig=z[:,2]
                assert np.all((b[None,:,None]*cc>=q[:,None,None]*cc).sum(1)==orig[:,None])
                assert np.all((a[:,0]*q[:,None]>0)==(q>0)[:,None])
                if plan in ("98","196","392"):
                    assert np.all(z==orig[:,None])
                if plan in PLANS:
                    build(stores[plan],starts[plan],q,b,h,g,v,ctr,tiny,neg)
                    for loc,j,hit in (("vh",0,v),("center",4,ctr)):
                        ref=prior.loc[(rep,meta["fold"],meta["product"],meta["side"],loc,PLANS[plan])]
                        vals=[both[2,j],both[2,1],both[2,2],hit@(q>0),hit.sum()]
                        np.testing.assert_allclose(vals,ref[["R_half","R_fp","R_micro","T_half","pure"]].to_numpy(float),
                                                   rtol=0,atol=1.e-9)
                        checks+=1
                for mode,ccase,y in [("both",both,z),
                    ("query",*score(q,b,h,v,ctr,tiny,neg,(a[:,:,:5],1.))),
                    ("pool",*score(q,b,h,v,ctr,tiny,neg,(1.,d[:,:,:5])))]:
                    for j,(name,value) in enumerate(modes.items()):
                        if j>=len(ccase):
                            break
                        key=name if mode=="both" else mode+"_"+name
                        val=ccase[j]
                        rows.append(dict(**meta,plan=plan,mode=key,scale=value,**dict(zip(COLS,val)),
                            T_half=v@(q>0),T_fp=np.count_nonzero(neg&(q>0)),pure=v.sum(),
                            drift=int((orig!=y[:,j]).sum()),changed=int((PROB[0,orig]!=PROB[0,y[:,j]]).sum())))
                marked.append(dict(**meta,plan=plan,ties=int((q[:,None]==b).sum()),equal0=(q==0).sum(),
                                   q=q.size,k=h.sum(),d=g.sum(),tiny=tiny.sum(),neg=neg.sum()))
        crossed+=sweep(rep,stores,starts,rows)
        print(rep,checks,[len(s) for s in stores.values()],flush=True)
    pd.DataFrame(marked).to_csv(OUT/"tally.csv",index=False)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"halves.csv",index=False)
    pd.DataFrame(crossed).to_csv(OUT/"flips.csv",index=False)
    keys=["rep","plan","mode"]
    macro=df.drop(columns=["product","side","scale"]).groupby(keys+["fold"],as_index=False).sum()
    macro.to_csv(OUT/"folds.csv",index=False)
    mean=macro.groupby(keys).mean().drop(columns="fold").reset_index()
    mean.to_csv(OUT/"summary.csv",index=False)
    metrics=[metric("DINO56a","six-dev",r["rep"]+"."+r["plan"]+"."+r["mode"],"R30_half",r["half"],
                    "items","summary.csv") for r in mean[mean["mode"].isin(GRID)].to_dict("records")]
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),direct_checks=checks,rows=len(rows),flips=len(crossed),
                             grid=GRID,den=DEN,marks=len(marked),frozen="D50a 169 queries, 19 normal per half"))


if __name__=="__main__":
    main()
