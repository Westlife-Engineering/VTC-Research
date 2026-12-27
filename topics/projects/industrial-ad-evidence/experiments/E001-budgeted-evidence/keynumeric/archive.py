"""D72c1. Separate threshold motion, score motion, and changed report geometry."""
from itertools import product
import numpy as np
from common import expired,parent_file,save,OUT
from contrast.score import P
from evidence.verify import groups
from productmix.upper import load_csv
from reexpand.split_cross import draw
from validationcost.law import ranklaw,joint
from scorecard import parents,read,table

METHODS=("physical","next","wide")
QS=(98,294)
PHASES=("early","late")
FIELDS=("half","pure","micro","fp","tp","strict","T_half")


def readout(s,q,pos,tiny):
    x=s[16:16+len(pos)]
    h=q[:,1,1]
    cut,w=ranklaw(s[-56:],30,2)
    a=(x[:,None]>cut)@w
    b,d=ranklaw(s[-56:],30,1)
    return np.column_stack((a*h,h,a*tiny,a*~pos,a*pos,h*((x[:,None]>b)@d),(x>s[:16].max())*h))


def decomp(pair1,pair2,n):
    (a,h),(b,k)=pair1,pair2
    sa,sb=a[16:16+n,None],b[16:16+n,None]
    ta,w=ranklaw(a[-56:],30,2)
    tb,_=ranklaw(b[-56:],30,2)
    x,y=(sa>ta)@w,(sb>tb)@w
    ex=((sa>ta)@joint(a[-56:],b[-56:],30,2)*(sb>tb)).sum(1)
    left=((sa>tb)@w-(sb>ta)@w+x-y)*.5
    right=(x-y)-left
    u,v=h[:,1,1].astype(float),k[:,1,1].astype(float)
    loc=(u-v)*.5*(x+y)
    score=left*.5*(u+v)
    ref=right*.5*(u+v)
    added=x*u-ex*u*v
    lost=y*v-ex*u*v
    np.testing.assert_allclose(added-lost,loc+score+ref,atol=1.e-10,rtol=0)
    return np.column_stack((loc,score,ref,added,lost,x-ex,y-ex))


def contrasts(v):
    a,b,c=(v[:,i] for i in range(3))
    return dict(repeat=a,controlled=b,total=c,numeric=a-b,by_content=c-b,matched_content=c-a)


def main():
    job=parents()[0]
    jobs=parents()[1:9]
    assert jobs==read(job)["jobs"]
    truth={(v["query"],v["effect"],v["outcome"]):v for v in load_csv(job,"effects")}
    rng=np.random.default_rng(7202)
    pieces=[];bs=[];flips=[];local=[];details=[];calcs=[]
    for p in P:
        rows,h,_,_=groups(p)
        dev=rows[16:]
        n=len(dev)
        pos=np.array([r["label"] for r in dev],bool)
        tiny=np.array([r["tiny"] for r in dev],bool)
        assert read(job,p+".json")["ids"]==[r["id"] for r in rows+h]
        bs.append(draw(rng,dev))
        tmp=np.zeros((8,2,n,3,len(FIELDS)))
        with np.load(parent_file(job,p+".npz")) as f:
            for i,j in enumerate(jobs):
                expired()
                meta=read(j,p+".json")
                assert meta["ids"]==read(job,p+".json")["ids"] and meta["observed"]==meta["ids"]+meta["rest"]
                assert len(set(meta["refs"]+meta["rest"]))==64 and read(j)["fold"]==i
                checks=load_csv(j,"checks")
                for z in checks:
                    if z["product"]==p:
                        for col in ("support","s","ix","point","near","third"):
                            assert int(z[col+"_diff"])==0
                with np.load(parent_file(j,p+".npz")) as src:
                    for qi,q in enumerate(QS):
                        for sign,stage in zip((1,-1),PHASES):
                            pairs=[];ids=[];points=[]
                            for mi,m in enumerate(METHODS):
                                arm=f"q{q}.{m}.{stage}."
                                stem=f"f{i}."+arm
                                s,a=f[stem+"s"],f[stem+"q"]
                                np.testing.assert_array_equal(src[arm+"s"],s)
                                np.testing.assert_array_equal(s,src[arm+"near"][:,:,4].astype(float).mean(1))
                                tmp[i,qi,:,mi]+=sign*readout(s,a,pos,tiny)
                                pairs.append((s,a))
                                ids.append(src[arm+"ix"][16:16+n])
                                points.append(src[arm+"point"][16:16+n])
                            ds=decomp(*pairs[:2],n)
                            e=np.abs(pairs[0][0][16:16+n]-pairs[1][0][16:16+n])
                            moved=(ids[0]!=ids[1]).any(1)
                            shifted=(points[0]!=points[1]).any(1)
                            details.append(dict(product=p,fold=i,q=q,phase=stage,n=n,ds=e.sum(),dmax=e.max(),
                                   peak=moved.sum(),center=shifted.sum(),no_peak_change=e[~moved].sum(),
                                   qty_repeat=len(e[~moved]),loc_with_move=ds[moved,0].sum(),loc_no_move=ds[~moved,0].sum(),
                                   **dict(zip(("loc","score","threshold","added","lost","alarm_up","alarm_dn"),ds.sum(0)))))
        pieces.append(tmp)
        np.savez_compressed(OUT/(p+".npz"),outcomes=tmp)
        for qi,q in enumerate(QS):
            z=tmp[:,qi].mean(0)
            for k,w in contrasts(z).items():
                local.append(dict(product=p,q=q,comparison=k,nonzero=(abs(w[:,0])>1.e-9).sum(),**dict(zip(FIELDS,w.sum(0)))))
    values=np.concatenate(pieces,axis=2)
    u=np.concatenate(bs,axis=1)
    assert u.shape==(4096,506)
    for qi,q in enumerate((*QS,"difference")):
        m=values[:,qi] if qi<2 else values[:,1]-values[:,0]
        by=contrasts(m.mean(0))
        for name,obs in by.items():
            ci=np.quantile(u@obs,[.025,.975],axis=0)
            fold=contrasts(m.sum(1))[name]
            for a,key in enumerate(FIELDS):
                y=obs[:,a].sum()
                b,c=ci[:,a]
                if name!="matched_content":
                    ref=truth[str(q),name,key]
                    np.testing.assert_allclose((y,b,c),[float(ref[v]) for v in ("delta","lo","hi")],rtol=0,atol=1.e-9)
                calcs.append(dict(q=q,comparison=name,metric=key,delta=y,lo=b,hi=c,fold_min=fold[:,a].min(),fold_max=fold[:,a].max(),
                                  pos_folds=sum(fold[:,a]>1.e-9),changed=(abs(obs[:,a])>1.e-9).sum(),
                                  positive=(obs[:,a]>1.e-9).sum(),largest=abs(obs[:,a]).max()))
    for q in QS:
        for ph in PHASES:
            use=[v for v in details if v["q"]==q and v["phase"]==ph]
            keys=("n","ds","peak","center","qty_repeat","no_peak_change","loc_with_move","loc_no_move",
                  "loc","score","threshold","added","lost","alarm_up","alarm_dn")
            row={k:sum(v[k] for v in use) for k in keys}
            np.testing.assert_allclose(row["loc"]+row["score"]+row["threshold"],row["added"]-row["lost"],atol=1.e-9)
            flips.append(dict(q=q,phase=ph,**row,dmax=max(v["dmax"] for v in use)))
        z=flips[-2:]
        change=sum(s*(v["added"]-v["lost"]) for s,v in zip((1,-1),z))/8
        np.testing.assert_allclose(change,float(truth[str(q),"numeric","half"]["delta"]),atol=1.e-9)
    for name,data in dict(contrasts=calcs,products=local,flips=flips,details=details).items():
        table(name+".csv",data)
    save("summary.json",dict(source=job,jobs=jobs,items=506,aggregates=len(calcs),fields=FIELDS,methods=METHODS,
        note="Physical minus next on dev. flips sums over all 8 folds, divide by 8 for the average."))
if __name__=="__main__":
    main()
