"""D78a. Recover the allowed D71 workpieces, centers and joint success before action analysis."""
import sys
import numpy as np
import pandas as pd
from common import OUT,expired,save,parent_file,sha
from scorecard import read,parents,table
from shiftphase.geometry import Ordered,box
from shiftphase.design import SHIFTS,sources,MODES
from shiftphase.score import labels,visible
from shiftphase.paired import VIEWS
from reexpand.dense import head,centers
from reexpand.stage import Route
from reviewpath.cpu import Review
from reviewpath.live import style

CONDS=("Q","R","QR")
RULES=("fit","lock")
FIELDS=("score","point","ix","micro","fp","pure","cover","half","jcover","hit","m14","m14_half","tr")


def name(mode,t,condition,j):
    return f"{mode}.{t}.{condition if j else 'base'}.{j}"


def main():
    main,paired,*ps=parents()[:10]
    scores,fit,d64,raw=ps[:3],ps[3],ps[4],ps[5:8]
    assert read(paired)["source"]==dict(zip(MODES,scores))
    original=pd.read_csv(parent_file(d64,"by.csv")).set_index(["arm","product","fold"])
    ref=pd.read_csv(parent_file(paired,"by.csv"),dtype={"mode":str}).set_index(["product","mode","arm","ruler","view"])
    engine=Ordered();review=Review()
    groups=sources(main)
    counters=[];checks=[];measurements=[]
    for mode,prior,extract in zip(MODES,scores,raw,strict=True):
        cfg=read(prior)
        assert cfg["mode"]==mode and cfg["source"]==extract and cfg["baseline"]==d64
        assert read(extract)["fit"]==fit and read(extract)["source"]==main
        assert cfg["engine"]["source"]==engine.meta["source"]
        side=672 if mode=="672" else 784
        route=Route(784,11,3,11,392,"mean") if mode=="mean" else Route(side,11)
        index=pd.read_csv(parent_file(prior,"by.csv")).set_index(["product","index","condition","t"])
        for p,(rows,refs) in groups.items():
            expired()
            dev=rows[16:]
            assert read(prior,p+".json")["ids"]==[r["id"] for r in dev]
            assert read(extract,p+".json")==dict(ids=[r["id"] for r in rows],refs=[r["id"] for r in refs])
            tiny,pos,truth=labels(dev)
            model=head(fit,p)
            store=dict(tiny=tiny,pos=pos)
            cached={}
            with np.load(parent_file(prior,p+".npz")) as f,np.load(parent_file(extract,p+".npz")) as data:
                for j,(kind,dy,dx) in enumerate(SHIFTS[:13]):
                    for condition in CONDS if j else ("base",):
                        expired()
                        sy,sx=(dy,dx) if "Q" in condition else (0,0)
                        area=box(side,kind,sy,sx)
                        seen=visible(truth,len(dev),area)
                        assert seen[tiny].all()
                        path=f"{j}.{condition}."
                        s,near,ix,h=[data[path+k] for k in ("s","near","ix","third")]
                        np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
                        for t in RULES:
                            pref=path+t+"."
                            item={k:f[pref+k] for k in FIELDS}
                            tr=item["tr"]
                            np.testing.assert_array_equal(s[16:],item["score"])
                            np.testing.assert_array_equal(tr,s[:16] if t=="fit" else data["0.base.s"][:16])
                            point=centers((near.astype(float)-tr.mean())/tr.std(),ix,h,side//14,model)
                            if t=="fit":
                                np.testing.assert_array_equal(point,data[path+"point"])
                            np.testing.assert_array_equal(point[16:],item["point"])
                            np.testing.assert_array_equal(ix[16:],item["ix"])
                            key=(kind,sy,sx,sha(point[16:].tobytes()))
                            if key not in cached:
                                ids=np.stack([engine(v,side,kind,sy,sx) for v in point[16:]])
                                assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
                                y,x=np.divmod(ids,1024)
                                assert y.min()>=area[0] and y.max()<area[1] and x.min()>=area[2] and x.max()<area[3]
                                if not j:
                                    n=(side//14)*15
                                    check=np.stack([review(v,n,style(v,n,"inverse")) for v in point[16:]])
                                    np.testing.assert_array_equal(ids,check)
                                cov=np.zeros(len(dev))
                                for i in np.flatnonzero(tiny):
                                    mask=truth[i][2]
                                    cov[i]=np.isin(ids[i],mask,assume_unique=True).sum()/len(mask)
                                cached[key]=sha(ids.astype("<i4").tobytes()),cov
                            digest,cov=cached[key]
                            assert digest==index.loc[p,j,condition,t]["pixels"]
                            alarm=s[16:]>tr.max()
                            for k,val in (("cover",cov),("half",alarm&(cov>=.5)),("pure",cov>=.5),("micro",alarm&tiny),
                                          ("fp",alarm&~pos),("jcover",alarm*cov),("hit",alarm&(cov>0))):
                                np.testing.assert_array_equal(item[k],val)
                            if not j:
                                row=original.loc[route.name,p,0]
                                for key,target in (("half","T_half2048"),("micro","T_micro"),("pure","pure"),("fp","T_fp")):
                                    assert item[key].sum()==row[target]
                            store.update({name(mode,t,condition,j)+"."+k:v for k,v in item.items()})
                            counters.append(dict(product=p,mode=mode,index=j,condition=condition,ruler=t,
                                points=2*len(dev),pixels=2048*len(dev),tiny=tiny.sum(),mask_intersections=tiny.sum()))
            for condition in CONDS:
                for t in RULES:
                    for view,ids in VIEWS.items():
                        def field(j,k):
                            return store[name(mode,t,condition,j)+"."+k]
                        for cross in (True,False):
                            pairs=[(ids[0],ids[1])] if cross else [(j,0) for j in ids]
                            v=view+"-pair" if cross else view
                            comparison=ref.loc[p,mode,condition,t,v]
                            measured={}
                            for key in ("half","micro","fp","pure"):
                                rows0=np.array([field(i,key) for i,_ in pairs])
                                rows1=np.array([field(i,key) for _,i in pairs])
                                measured[key]=rows0.sum(1).mean()
                                measured["flip" if key=="half" else key+"_flip"]=(rows0!=rows1).sum(1).mean()
                            for k,val in measured.items():
                                assert comparison[k]==val,(k,p,mode,v,val,comparison[k])
                            checks.append(dict(product=p,mode=mode,condition=condition,ruler=t,view=v,**measured))
            np.savez_compressed(OUT/(p+"."+mode+".npz"),**store)
            print(mode,p,len(cached),flush=True)
    table("by.csv",checks)
    table("verification.csv",counters)
    save("summary.json",dict(inputs=parents(),engine=engine.meta,products=list(groups),modes=MODES,
          pairs=len(checks)*8,points=int(sum(v["points"] for v in counters)),
          masks=int(sum(v["mask_intersections"] for v in counters)),pixels=sum(v["pixels"] for v in counters)))


if __name__=="__main__":
    main()
