"""DINO38e. Original six development products; no new Real-IAD images."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
from common import OUT,save,expired,parent_file
from scorecard import read,parents,table
from contrast.score import P
from evidence.verify import groups,mask_pixels
from transfergeometry.masks import ends
from transfergeometry.signals import cues
from transfergeometry.rectangle import Rectangle

BLOCKS=tuple([f"8x{j}" for j in range(8)]+["32x0"])
VIEWS=("first","high","blend","mix")
D=2*np.sqrt(2048/(2*np.pi))

def analyze(p):
    lookup=jobs()
    engine=Rectangle()
    rows,_,g,_=groups(p)
    ids=[r["id"] for r in rows]
    dev=rows[16:]
    pos=np.flatnonzero([r["label"] for r in dev])
    records=[]
    masks={}
    for i in pos:
        r=dev[i]
        y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
        ids0=1024*y+x
        caps,a,aspect=ends(ids0,1024,1024)
        masks[i]=np.stack([y,x],axis=1)+.5,len(caps)>0,sum((len(q)+1)//2 for q in caps),a,aspect
    for high in (588,784):
        job=lookup[high,"8x0"]
        meta=read(job)
        raw=read(meta["job"])["source"]
        assert read(raw,p+".json")["ids"][:len(ids)]==ids
        with np.load(parent_file(raw,p+".npz")) as f:
            for block in BLOCKS:
                expired()
                run=lookup[high,block]
                assert read(run)["job"]==meta["job"]
                with np.load(parent_file(run,p+"."+block+".npz")) as ff:
                    center=ff["centers"]
                    vals=ff["vals"][:,:,:,1,:]
                    x,y,s=[ff[k] for k in ("x","y","s")]
                    assert list(ff["positive"])==[r["label"] for r in dev]
                    assert list(ff["tiny"])==[r["tiny"] for r in dev]
                    need=ff["required"]
                    gap=ff["gap"]
                    original=ff["dist"]
                assert center.shape==(len(dev),4,2)
                rawkey=dict(first="lo."+block,mix="lo."+block,high="hi."+block,blend=block+"_"+block)
                alerts=(s[16:]>s[:16].max(),y[16:]>y[:16].max())
                for path,j in zip(VIEWS,(0,3,2,1)):
                    side=280 if path in ("first","mix") else high
                    n=side//14*15
                    loc=center[:,j]
                    z=f[rawkey[path]+".z"][16:len(ids)]
                    features=cues(loc,n,1024,1024,z)
                    np.testing.assert_allclose(features["dist"],original[:,j],atol=1.e-10,rtol=0)
                    if path in ("first","mix"):
                        np.testing.assert_allclose(features["gap"],gap,rtol=0,atol=0)
                    base=vals[:,j,0]
                    far=features["dist"]>D
                    chosen=np.where(far[:,None],vals[:,j,1],base)
                    pts=(np.stack(np.divmod(loc,n),axis=2)+.5)*(1024/n)
                    contact=np.zeros(len(dev),int)
                    clip=np.zeros(len(dev),bool)
                    long=np.zeros(len(dev),bool)
                    feasible=long.copy();half_possible=long.copy()
                    aspect=np.zeros(len(dev));align=aspect.copy()
                    for i in pos:
                        mask,long[i],caparea,axis,aspect[i]=masks[i]
                        feasible[i]=long[i] and caparea<=2048
                        half_possible[i]=len(mask)<=4096
                        sep=pts[i,1]-pts[i,0]
                        vector=sep/np.linalg.norm(sep)
                        if axis is not None: align[i]=abs(axis@vector)
                        extent=np.maximum(1.,np.sqrt(.5+1.5*vector**2)) if far[i] else np.ones(2)
                        clip[i]=np.any(np.minimum(pts[i],1024-pts[i])<extent*D/2)
                        pix,radius=engine(1024,1024,n,loc[i],0,0,2048)
                        nearest=np.min(np.sum((mask[:,None]-pts[i])**2,axis=-1),axis=0)
                        contact[i]=np.sum(nearest<=radius[-1]+1.e-8)
                        if dev[i]["tiny"]:
                            assert bool(contact[i])==bool(base[i,0]) or abs(nearest.min()-radius[-1])<1e-8
                            hit=np.isin(pix,((mask[:,0]-.5)*1024+mask[:,1]-.5).astype(int),assume_unique=True).sum()
                            assert abs(base[i,2]-hit/len(mask))<1.e-12
                        assert bool(chosen[i,6])<=long[i]
                    truth=np.array([r["tiny"] for r in dev],bool)
                    key=f"{p}.{block}.{high}.{path}"
                    np.savez_compressed(OUT/(key+".npz"),**features,base=base,chosen=chosen,loc=loc,
                        tiny=truth,y=[r["label"] for r in dev],alert=alerts[int(path=="high")],need=need,
                        contact=contact,clip=clip,long=long,feasible=feasible,possible=half_possible,
                        aspect=aspect,align=align,group=[r["group"] for r in dev])
                    part=dict(product=p,block=block,high=high,path=path)
                    for name,sel in (("all",np.ones(len(dev),bool)),("far",far),("short",~far),
                          ("interior",~clip),("one",contact==1),("both",contact==2),("none",contact==0),
                          ("d100",features["dist"]>100),("mid",far&(features["dist"]<=100))):
                        q=truth&sel
                        m=long&sel
                        records.append(dict(**part,subset=name,n=q.sum(),eligible=half_possible[q].sum(),
                            cov=base[q,2].sum(),net=(chosen[q,2]-base[q,2]).sum(),gain=(chosen[q,2]>base[q,2]).sum(),
                            loss=(chosen[q,2]<base[q,2]).sum(),half=base[q,1].sum(),delta=(chosen[q,1]-base[q,1]).sum(),
                            alert_half=((chosen[q,1]-base[q,1])*alerts[int(path=="high")][q]).sum(),
                            long=m.sum(),feasible=feasible[m].sum(),ends=base[m,6].sum(),ends_alt=chosen[m,6].sum(),
                            endhalf=base[m,7].sum(),endhalf_alt=chosen[m,7].sum()))
    print(p,flush=True)
    return records

def jobs():
    return {(read(j)["last"],b):j for j in read(parents()[0])["source"] for b in read(j)["blocks"]}

def main():
    report,check=parents()[:2]
    engine=Rectangle(True)
    assert engine.meta["source"]==read(check)["compiler"]["source"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[r for x in pool.map(analyze,P) for r in x]
    group=defaultdict(list)
    keys=["block","high","path","subset"]
    for r in rows:
        group[tuple(r[k] for k in keys)].append(r)
    total=[]
    for index,a in group.items():
        assert len(a)==6
        v=dict(zip(keys,index))
        for k in a[0]:
            if k not in (*keys,"product"):v[k]=sum(r[k] for r in a)
        v["mean"]=v["net"]/v["n"] if v["n"] else ""
        if v["subset"]=="all":
            assert v["long"]==96 and v["n"]==213
        total.append(v)
    table("by.csv",rows);table("total.csv",total)
    table("main.csv",[r for r in total if r["block"]=="8x0"])
    save("summary.json",dict(compiler=engine.meta,source=report,check=check,products=P,blocks=BLOCKS,
        views=VIEWS,rows=len(rows),note="First and mix repeated at both high values with same locations but different dual thresholds."))
if __name__=="__main__":
    main()
