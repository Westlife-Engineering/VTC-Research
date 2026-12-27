"""DINO38f. Apply signal rules without refitting to the four public AD2 groups."""
from collections import defaultdict
import numpy as np
from common import save,parent_file,expired
from crossdata.records import CATS,V03,LOCK,samples
from mapfusion.pair import resize
from scorecard import read,parents
from subpatch.online import neighborhoods
from transfergeometry.policy import tables,summarize,switched
from transfergeometry.score import load,raw,ratios
from transfergeometry.signals import cues
from vten.read_maps import view

def endpoints(z,u,flag):
    d=ratios(z,u,flag,1)
    tiny=z["tiny"][:,None]
    allvals=np.stack([d["hit"]&tiny,d["half"]&tiny,d["coverage"]*tiny,d["half"],
        d["ends"],d["ends_half"],d["ends"],d["ends_half"]],axis=2)
    return allvals[:,0],allvals[:,3]

def main():
    manifest,job,prior=parents()
    assert manifest==V03 and read(job)["manifest"]==LOCK
    src=read(job)["job"]
    methods=read(src)
    assert methods["prior"]==prior
    index=read(prior)["index"]
    summary=[]
    for p in CATS:
        expired()
        _,rows=samples(p)
        h,w=rows[16]["height"],rows[16]["width"]
        z,cfg=load(job,p)
        cut=2*np.sqrt(z["K"][1]/(2*np.pi))*1024/np.sqrt(h*w)
        for s,(low,high) in enumerate(cfg["scales"]):
            a,x,first=view(index[p],low,rows,"g2")
            b,y,last=view(index[p],high,rows,"far32")
            joint=.5*(resize(a,high//14,"near")+b)
            paths={}
            with np.load(parent_file(src,f"{p}.{low}.npz")) as points,np.load(parent_file(prior,f"{p}.{low}.npz")) as q:
                for path,key,heat in (("first","first",a),("high","high",b),("blend","shape50",joint)):
                    u,flag=raw(z,s,path,2,0,1)
                    base,alt=endpoints(z,u,flag)
                    n=heat.shape[-1]
                    sites=q[key][16:]
                    val=heat[16:].reshape(len(sites),-1)[np.arange(len(sites))[:,None,None],neighborhoods(n)[sites]]
                    features=cues(points[key][2,16:],n*15,h,w,val)
                    assert np.array_equal(features["dist"][z["y"]]>cut,u[z["y"],0,8])
                    paths[path]=dict(base=base,chosen=alt,tiny=z["tiny"],y=z["y"],alert=flag,**features)
            paths["need"]=switched(paths["first"],paths["blend"],z["flags"][s,1])
            for path,allrows in paths.items():
                parts=defaultdict(list)
                for light in sorted(set(z["lights"])):
                    condition="regular" if light=="regular" else "shifted"
                    frame={k:v[z["lights"]==light] for k,v in allrows.items()}
                    for item in summarize(frame,cut):
                        parts[condition,item["rule"]].append(item)
                for (condition,rule),items in parts.items():
                    avg={k:np.mean([r[k] for r in items]) for k in items[0] if k!="rule"}
                    summary.append(dict(product=p,high=high,path=path,light=condition,rule=rule,**avg))
    count=tables(summary)
    save("summary.json",dict(source=job,prior=prior,manifest=LOCK,rows=count,
        note="All far rules use actual native radius under the rounded proportional budget. Upper distance 100 with area-equivalent normalization."))
if __name__=="__main__":
    main()
