"""C15e. Freeze ties and coordinate reversals before mask access."""
import json
import numpy as np
from common import OUT,expired,save,read_jsonl,parent_file
from scorecard import read,parents
from semanticpair.cert_plan import P,original
from semanticpair.cert import MARGIN,SIDE,readout,necessary_threshold
from semanticpair.dino_box import SIZE,shapes,anchor,points

FLIPS={"x":(False,True),"y":(True,False),"xy":(True,True)}


def candidates(z):
    # Exact ties only, candidate origin order identical to the production rule.
    best=-np.inf
    rows=[]
    for h,w in shapes(SIDE):
        y,u=anchor(len(z),h)
        x,v=anchor(len(z),w)
        values=u@z@v.T
        s=values.max()
        if s<best:
            continue
        if s>best:
            best=s
            rows=[]
        i,j=np.where(values==best)
        rows.append(np.column_stack([y[i],x[j],y[i]+h,x[j]+w]))
    return best,np.vstack(rows)


def mirror(box,flip):
    r=box.copy()
    for i,swap in enumerate(flip):
        if swap:
            r[...,i]=SIZE-box[...,i+2]
            r[...,i+2]=SIZE-box[...,i]
    return r


def remap(pool,flip):
    q=mirror(pool,flip)
    key=q[:,0]*(SIZE+1)+q[:,1]
    # Shape priority is unchanged. The entire first shape precedes every other.
    legal=(pool[:,2]-pool[:,0])==(pool[0,2]-pool[0,0])
    return int(np.where(legal,key,np.inf).argmin())


def record(d,u):
    full=readout(d,"p25",None)
    tau=full["tau"]
    w=lambda a:np.maximum(a.astype(float)-tau,0.)**2
    z=w(d)
    ok=(u.astype(float)+MARGIN)>=necessary_threshold(d,"p25",full)
    thin=w(np.where(ok,d,-np.inf))
    assert np.array_equal(z,thin)
    v,pool=candidates(z)
    t,thinpool=candidates(thin)
    assert t==v==full["total"] and np.array_equal(pool,thinpool) and pool[0].tolist()==full["rect"]
    loc=points(np.array(full["positions"]),len(z))[0]
    centers=(pool[:,:2]+pool[:,2:])/2
    axis=(np.arange(len(z))+.5)*SIZE/len(z)
    centroid=np.array([axis@z.sum(1),axis@z.sum(0)])/z.sum() if z.sum() else loc
    near=lambda x:int(np.sum((centers-x)**2,axis=1).argmin())
    choose=dict(first=0,last=len(pool)-1,peak=near(loc),mass=near(centroid))
    flips={}
    for name,flip in FLIPS.items():
        choose[name]=remap(pool,flip)
        # Recompute floating-point integration on the same heatmap, reflected.
        zz=np.flip(z,axis=np.flatnonzero(flip).tolist()).copy()
        height,r=candidates(zz)
        mapped=mirror(r,flip)
        samepool=set(map(tuple,mapped))==set(map(tuple,pool))
        flips[name]=dict(first=mapped[0].tolist(),set_match=samepool,
                     changed=not np.array_equal(mapped[0],pool[choose[name]]),error=float(abs(height-v)))
        if samepool:
            assert not flips[name]["changed"]
    return dict(ties=pool.tolist(),choose=choose,mirrors=flips,peak=loc.tolist(),mass=centroid.tolist(),
                count=len(pool),kept=int(ok.sum()),shapes=len(set(pool[:,2]-pool[:,0])))


def main():
    gpu,audit=parents()[:2]
    assert read(audit)["source"]==gpu
    prior=read(read(gpu)["source"])
    curve=read(prior["curve"])
    ctrl={(e["id"],int(e["arm"].split(".")[0][1:])):e for e in read_jsonl(parent_file(gpu,"timing.jsonl"))
          if e["phase"]=="forward" and e["arm"].endswith(".exact.p25")}
    assert len(ctrl)==1012
    summaries={}
    with (OUT/"candidates.jsonl").open("x") as log:
        for s in (336,784):
            events=[]
            for p in P:
                expired()
                rows,_,values,bounds,_=original(curve,p,s)
                for i,r in enumerate(rows[16:],16):
                    q=record(values[i],bounds[i])
                    e=ctrl.pop((r["id"],s))
                    assert e["rect"]==q["ties"][0] and e["product"]==p
                    q.update(product=p,id=r["id"],side=s,alert=e["alert"])
                    print(json.dumps(q,allow_nan=False),file=log)
                    events.append(q)
            tied=[r for r in events if r["count"]>1]
            summaries[s]=dict(ties=len(tied),shapes=sum(r["shapes"]>1 for r in tied),
                count=sum(r["count"] for r in events),flips={
                  name:dict(changed=sum(r["mirrors"][name]["changed"] for r in events),
                            sets=sum(not r["mirrors"][name]["set_match"] for r in events),
                            max_error=max(r["mirrors"][name]["error"] for r in events)) for name in FLIPS})
            print(s,summaries[s])
    assert not ctrl
    save("summary.json",dict(gpu=gpu,audit=audit,sides=summaries,n=1012,
         note="p25, physical anchors only. Same-pool reversal and reflected numerical recomputation kept separate."))

if __name__=="__main__":
    main()
