"""D78b. Source and target marginals cancel in the matched minus crossed contrast."""
import numpy as np
from common import parent_file,save,expired
from scorecard import parents,read,table
from phasetransfer.prepare import RULES,CONDS
from phasetransfer.study import OUTCOMES,ROUTES,data
from phasetransfer.contrast78 import draw,groups,state

SEED=7806
COUNT=32768


def design():
    for s14,s28,kind in [(3,7,"near"),(4,8,"balanced")]:
        for k,dist in [(s14,14),(s28,28)]:
            forward=[(0,1,k,2),(0,2,k+1 if kind=="near" else k-1,1)]
            yield f"{kind}{dist}",forward
            yield f"back-{kind}{dist}",[(t,u,a,b) for a,b,t,u in forward]


def outcomes(b,a,k):
    return a[k].astype(int)-b[k]


def replay(d,base,alt,t,r,key,quad):
    # Source A,B. Targets C,D. w selects an alternative-only success.
    b1,b2,m,n=[d[base,t,r,i] for i in quad]
    a1,a2,p,q=[d[alt,t,r,i] for i in quad]
    v=outcomes(b1,a1,key)>0
    w=outcomes(b2,a2,key)>0
    u=outcomes(m,p,key)
    y=outcomes(n,q,key)
    both1=m["micro"]&p["micro"]
    both2=n["micro"]&q["micro"]
    result=dict(chosen=(v.astype(int)+w)/2,distinct=v!=w,informative=(v!=w)&(u!=y),
                default=(m[key].astype(int)+n[key])/2,alternative=(p[key].astype(int)+q[key])/2,
                possible=((u>0).astype(int)+(y>0))/2)
    for label,left,right in [("match",v,w),("cross",w,v)]:
        s=left*u
        h=right*y
        result[label]=(s+h)/2
        result[label+"_win"]=((s>0).astype(int)+(h>0))/2
        result[label+"_lose"]=((s<0).astype(int)+(h<0))/2
        result[label+"_loc"]=(s*both1+h*both2)/2
        result[label+"_only"]=(s*~both1+h*~both2)/2
        for z in ("cover","jcover"):
            result[label+"_"+z]=(left*(p[z]-m[z])+right*(q[z]-n[z]))/2
    for k in ("","_win","_lose","_loc","_only","_cover","_jcover"):
        result["diff"+k]=result["match"+k]-result["cross"+k]
    source=v.astype(int)-w
    target=u-y
    np.testing.assert_array_equal(result["diff"],source*target/2)
    # Signed contribution if only the default or only the alternative were used.
    result["default_component"]=source*(n[key].astype(int)-m[key])/2
    result["alt_component"]=source*(p[key].astype(int)-q[key])/2
    np.testing.assert_array_equal(result["diff"],result["default_component"]+result["alt_component"])
    return result,source,target


def shuffling(g,x,y,seed=SEED,n=COUNT):
    """Keep both signed comparisons on each workpiece, including their tie pattern."""
    assert x.shape==y.shape==(len(g),2)
    rng=np.random.default_rng(seed)
    expected=0.
    obs=int((x*y).sum())
    sims=np.zeros(n,dtype=np.int32)
    changes=blocks=0
    for idx in groups(g):
        a=x[idx];b=y[idx]
        m=len(a)
        c=a.sum(axis=0)@b.sum(axis=0)
        expected+=c/m
        # Matrix has a non-additive component iff at least one permutation can change total.
        if not np.any((a-a[:1])@(b-b[:1]).T):
            sims+=int((a*b).sum())
            continue
        changes+=m
        blocks+=1
        for i in range(0,n,2048):
            hi=min(i+2048,n)
            p=rng.permuted(np.broadcast_to(np.arange(m),(hi-i,m)),axis=1)
            sims[i:hi]+=(a[p]*b).sum((1,2)).astype(np.int32)
    assert abs(sims.mean()-expected)<max(1e-10,6*sims.std()/np.sqrt(n))
    return dict(observed=obs/4,expected=expected/4,excess=(obs-expected)/4,swappable=changes,
                strata=blocks,atleast=(sims>=obs).sum(),draws=n,p=(1+(sims>=obs).sum())/(n+1),
                lower=np.quantile(sims,.025)/4,upper=np.quantile(sims,.975)/4)


def main():
    prior,study=parents()[:2]
    assert read(study)["inputs"][0]==prior
    ps,g,d=data(prior)
    weights=draw(g,7805)
    tests=[];allrows=[];parts=[];by=[];sides=[]
    for base,alt in ROUTES:
        for t in RULES:
            for r in CONDS:
                expired()
                for k in OUTCOMES:
                    for geometry,quads in design():
                        meta=dict(arm=base,replace=alt,t=t,role=r,endpoint=k,geometry=geometry)
                        bundles=[replay(d,base,alt,t,r,k,q) for q in quads]
                        vv,x,y=zip(*bundles,strict=True)
                        a,b=np.stack(x,axis=1),np.stack(y,axis=1)
                        vals={h:(vv[0][h].astype(float)+vv[1][h])/2 for h in vv[0]}
                        row=dict(**meta,**{k0:v.sum() for k0,v in vals.items()})
                        row["vs_best"]=row["match"]-max(0,row["alternative"]-row["default"])
                        row["cross_best"]=row["cross"]-max(0,row["alternative"]-row["default"])
                        row["lo"],row["hi"]=np.quantile(weights@vals["diff"],[.025,.975])
                        row["match_lo"],row["match_hi"]=np.quantile(weights@vals["match"],[.025,.975])
                        allrows.append(row)
                        if t=="fit" and k=="half" and r=="QR":
                            for sign,v in zip((1,-1),vv,strict=True):
                                sides.append(dict(**meta,sign=sign,**{h:c.sum() for h,c in v.items()}))
                            for i,p in enumerate(ps):
                                by.append(dict(**meta,product=p,n=sum(g==i),
                                               **{h:c[g==i].sum() for h,c in vals.items()}))
                        if geometry=="near14" and t=="fit" and k=="half" and r=="QR":
                            stage=g.copy()
                            for j in (0,1,2):
                                stage=stage*4+state(d[base,t,r,j])
                            for label,group in (("product",g),("stage",stage)):
                                test=shuffling(group,a,b)
                                assert test["observed"]==row["diff"]
                                tests.append(dict(**meta,control=label,**test))
                        if "back" not in geometry and t=="fit" and k=="half" and r=="QR":
                            for j,(q,v) in enumerate(zip(quads,vv,strict=True)):
                                ids=q[:2]
                                for tgt in q[2:]:
                                    tar=outcomes(d[base,t,r,tgt],d[alt,t,r,tgt],k)
                                    for src in ids:
                                        w=outcomes(d[base,t,r,src],d[alt,t,r,src],k)>0
                                        parts.append(dict(**meta,direction=j,src=src,tgt=tgt,chosen=w.sum(),
                                                          win=sum(w&(tar==1)),lose=sum(w&(tar==-1)),net=sum(w*tar)))
    for f,rows in (("factor",allrows),("products",by),("directions",sides),("random",tests),("pieces",parts)):
        table(f+".csv",rows)
    save("summary.json",dict(inputs=parents(),n=len(g),products=ps,simulations=COUNT,seed=SEED,
                             contrasts=len(allrows),draws=len(weights),bootstrap_seed=7805))


if __name__=="__main__":
    main()
