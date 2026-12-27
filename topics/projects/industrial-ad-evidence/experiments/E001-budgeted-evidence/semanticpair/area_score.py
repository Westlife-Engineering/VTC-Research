"""C13d. Fixed-area pixel and shape audit using masks only after all windows are frozen."""
import csv
import numpy as np
from common import save,expired,parent_file,read_jsonl,product_rows
from scorecard import read,table,metric,parents,dump_metrics
from evidence.verify import mask_pixels
from semanticpair.area import SIDES
from semanticpair.score_box import P,touch

D=4096


def align(xy,bbox,k,s):
    """Axis-projected second moment, separately for mask spread and centre offset."""
    sign=1 if k==1 else -1 if k==2 else 0
    y,x=xy
    sy,sx=y.var(),x.var()
    x0=(bbox[1]+bbox[3])*.5
    y0=(bbox[0]+bbox[2])*.5
    dx=x.mean()+.5-x0
    dy=y.mean()+.5-y0
    v=sign*((sx-sy)/max(sx+sy,1.e-25))
    w=sign*((dx*dx-dy*dy)/max(dx*dx+dy*dy,1.e-25))
    return v,w,float(np.sqrt(dx*dx+dy*dy)/s),float(np.sqrt(sx+sy)/s)


def collect(source,prior):
    obs=read_jsonl(parent_file(source,"predictions.jsonl"))
    lookup={(r["id"],r["s"]):r for r in obs}
    assert len(lookup)==len(obs)==506*len(SIDES) and read(source)["source"]==read(prior)["source"]
    with parent_file(prior,"items.csv").open() as f:
        old={r["id"]:r for r in csv.DictReader(f)}
    names=list(obs[0]["coords"])
    pos=[]
    details=[]
    for p in P:
        expired()
        rows=product_rows(p,"manifest" if p in P[:2] else "extension",("dev",))["dev"]
        rect=[]
        truth=[]
        for row in rows:
            uid=row["id"]
            slots=[]
            for s in SIDES:
                v=lookup.pop((uid,s))
                assert v["product"]==p and list(v["coords"])==names
                k=v["k"]
                r=np.array(list(v["coords"].values()))
                assert np.prod(r[:,2:]-r[:,:2],1).tolist()==[s*s]*len(r)
                a=dict(product=p,id=uid,side=s,k=k,old=v["old"],tie=v["counts"][k],sq_tie=v["counts"][0],
                    close=v["flat_ratio"]<=.01,orient_near=abs(v["orient_margin"])<=.01,
                    best_gap=v["flat_ratio"],dir_margin=v["orient_margin"],square_margin=v["square_margin"],
                    shape_change=k!=v["old"],near_change=v["coords"]["AD"]!=v["coords"]["AD_nearest"])
                details.append(a)
                if row["label"]:
                    pos.append(dict(**a,tiny=bool(row["tiny"])))
                    slots.append(r)
            if row["label"]:
                truth.append(row)
                rect.append(slots)
        rect=np.array(rect)
        e=np.arange(len(truth))
        z=[]
        for i,row in enumerate(truth):
            xy=mask_pixels(row["mask_path"],row["mask_sha256"])
            assert len(xy[0])==row["mask_pixels"]
            z.append(touch(xy,rect)/float(len(xy[0])))
            for j,s in enumerate(SIDES):
                a=pos[(i-len(truth))*len(SIDES)+j]
                assert (a["id"],a["side"])==(row["id"],s)
                bbox=rect[i,j,names.index("AD")]
                v,w,dist,span=align(xy,bbox,a["k"],s)
                a.update(spread=v,offset=w,relative_dist=dist,relative_span=span)
                if s==146:
                    u=old.pop(a["id"])
                    for arm in ("AD","AT","AS","QS","QD"):
                        assert z[-1][i,j,names.index(arm)]==float(u[arm])
        z=np.stack(z)
        direct=z[e,e]
        wrong=(z.sum(0)-direct)/(len(e)-1)
        for i in e:
            for j,s in enumerate(SIDES):
                a=pos[(i-len(truth))*len(SIDES)+j]
                for l,arm in enumerate(names):
                    a[arm]=direct[i,j,l]
                    a[arm+"_wrong"]=wrong[i,j,l]
    assert not lookup and not old and len(pos)==275*len(SIDES)
    return details,pos,names


def ties(allrows):
    out=[]
    for s in SIDES:
        a=[r for r in allrows if r["side"]==s]
        def x(key):
            return np.array([r[key] for r in a])
        n=len(a)
        out.append(dict(side=s,n=n,area=s*s,fraction=(s/1024)**2,short_side=s/2,long_side=2*s,
            squares=int((x("k")==0).sum()),wide=int((x("k")==1).sum()),tall=int((x("k")==2).sum()),
            within01=int(x("close").sum()),orient_within01=int(x("orient_near").sum()),
            gap_median=np.median(x("best_gap")),changed_shape=int(x("shape_change").sum()),
            square_tied=int((x("sq_tie")>1).sum()),tied=int((x("tie")>1).sum()),
            max_plateau=int(x("tie").max()),median_plateau=np.median(x("tie")),
            mean_plateau=x("tie").mean(),nearest_changed=int(x("near_change").sum())))
    return out


def report(rows,names):
    allrows=[]
    effect=[]
    assoc=[]
    for s in SIDES:
        part=[r for r in rows if r["side"]==s]
        for pool in ("all","tiny","large"):
            items=[r for r in part if pool=="all" or r["tiny"]==(pool=="tiny")]
            n=len(items)
            head=dict(side=s,pool=pool,n=n)
            def x(key):
                return np.array([r[key] for r in items])
            ps=x("product")
            rng=np.random.default_rng(5313)
            idx=np.hstack([rng.choice(np.flatnonzero(ps==p),(D,int((ps==p).sum())))
                         for p in P if (ps==p).any()])
            for arm in names:
                v=x(arm)
                allrows.append(dict(**head,arm=arm,cover=v.mean(),half=int((v>.5).sum()),
                    hit=int((v>0).sum()),full=int((v==1).sum()),wrong=x(arm+"_wrong").mean()))
            for u,w in (("AD","QS"),("AD","AT"),("AD","AS"),("AD","QD"),("AS","QS"),("QD","QS"),
                        ("AD_nearest","AD"),("AD_nearest","QS_nearest"),("prefer_wide","prefer_tall"),
                        ("AD","prefer_square"),("AD","shrink_AD"),("AD","shrink_retune"),
                        ("shrink_AD","shrink_QS"),("shrink_AD","shrink_AS"),("shrink_retune","shrink_AD")):
                d=x(u)-x(w)
                v=(x(u)>.5).astype(int)-(x(w)>.5)
                lo,hi=np.quantile(d[idx].mean(1),[.025,.975])
                effect.append(dict(**head,arm=u,base=w,delta=d.mean(),lo=lo,hi=hi,
                   up=int((d>0).sum()),down=int((d<0).sum()),gain=int((v>0).sum()),loss=int((v<0).sum())))
            long=x("k")!=0
            for subset,sel in (("long",long),("won",long&(x("AD")>x("AT"))),
                               ("near",long&x("orient_near")),("far",long&~x("orient_near")),
                               ("tied",long&(x("tie")>1)),("unique",long&(x("tie")==1))):
                if not sel.any():
                    continue
                axis=x("spread")[sel]
                displacement=x("offset")[sel]
                now=x("AD")[sel]
                flip=x("AT")[sel]
                assoc.append(dict(**head,subset=subset,size=int(sel.sum()),cover=now.mean(),transpose=flip.mean(),
                    spread=axis.mean(),offset=displacement.mean(),along=int((axis>0).sum()),
                    offset_along=int((displacement>0).sum()),hit_gain=int(((now>0)&(flip==0)).sum()),
                    relative_dist=np.median(x("relative_dist")[sel]),relative_span=np.median(x("relative_span")[sel])))
    return allrows,effect,assoc


def main():
    source,prior=parents()[:2]
    details,pos,names=collect(source,prior)
    panel,effect,assoc=report(pos,names)
    for f,rows in (("ties",ties(details)),("panel",panel),("effects",effect),("axis",assoc),("items",pos)):
        table(f+".csv",rows)
    main=[r for r in panel if r["arm"]=="AD" and r["pool"]=="all"]
    dump_metrics([metric("C13d","dev",str(r["side"]),"coverage",r["cover"],"fraction","panel.csv") for r in main])
    save("summary.json",dict(source=source,prior=prior,n=len(pos),sides=SIDES,main=main,
        scale="native pixel dimensions; compare mask variation and displacement relative to selected direction and square side."))
if __name__=="__main__":
    main()
