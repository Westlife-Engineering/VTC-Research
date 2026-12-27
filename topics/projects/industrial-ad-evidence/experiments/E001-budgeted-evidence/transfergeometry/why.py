"""DINO38d. Post hoc diagnosis of axis transfer. No annotation feeds position selection."""
import csv
from collections import defaultdict
from itertools import product
import numpy as np
from common import expired,parent_file,save
from crossdata.records import CATS,LOCK,V03,samples
from scorecard import parents,read
from transfergeometry.score import SHAPES,PATHS,load,raw,ratios,trimmed,CONDITIONS
from transfergeometry.masks import ends
from vten.maskaudit import masks

def grouping(rows,keys):
    parts=defaultdict(list)
    for r in rows:
        parts[tuple(r[k] for k in keys)].append(r)
    return parts

def side(p,z,cfg,src):
    _,rows=samples(p)
    dev=rows[16:]
    h,w=dev[0]["height"],dev[0]["width"]
    idx=np.flatnonzero(z["y"])
    data=[]
    for i in idx:
        ids=masks(dev[i])
        y,x=np.divmod(ids,w)
        data.append(np.stack((y,x),1)+.5)
    out=[]
    for s,(low,high) in enumerate(cfg["scales"]):
        with np.load(parent_file(src,f"{p}.{low}.npz")) as a:
            for path in ("first","high","blend"):
                key="shape50" if path=="blend" else path
                n=(low if path=="first" else high)//14*cfg["sub"]
                j=a[key][2,16:][idx]
                points=(np.stack(np.divmod(j,n),axis=2)+.5)*[h/n,w/n]
                gap=np.linalg.norm(points[:,1]-points[:,0],axis=1)
                d2=np.stack([((cloud[:,None,:]-q)**2).sum(2).min(0) for cloud,q in zip(data,points)])
                for b in (0,1,2):
                    K=z["K"][b]
                    u,flag=raw(z,s,path,2,0,b)
                    v=ratios(z,u,flag,b)
                    radii=u[idx,0,6]*np.sqrt(K/(2*np.pi))
                    hit=(d2<=(radii[:,None]**2+1e-8)).sum(1)
                    # At a boundary tie one or both centers may be equidistant.
                    assert np.all((hit>0)|~v["hit"][idx,0])
                    far=u[idx,0,8].astype(bool)
                    np.testing.assert_array_equal(far,gap>2*np.sqrt(K/(2*np.pi)))
                    for j,i in enumerate(idx):
                        long=z["meta"][i,2]>0
                        caparea=int(np.ceil(z["meta"][i,2:4]/2).sum())
                        d=dict(product=p,low=low,path=path,area=cfgarea(b),light=z["lights"][i],
                            group=z["groups"][i],tiny=int(z["tiny"][i]),long=int(long),
                            ends_possible=int(long and caparea<=K),near=int(hit[j]),far=int(far[j]),
                            dist=gap[j]/np.sqrt(h*w)*1024,clip=max(u[i,0,7],u[i,3,7]),alert=flag[i],
                            aspect=z["meta"][i,5],single=z["meta"][i,4],aligned=u[i,0,9])
                        for name,m in (("coverage","coverage"),("joint","joint"),("regular_mask","coverage_ref"),
                                     ("half","half"),("ends","ends"),("ends_half","ends_half"),
                                     ("nominal","raw_cov"),("area_ratio","nominal")):
                            vals=v[m][i].astype(float)
                            d[name]=vals[3]-vals[0]
                        d.update(orth=v["coverage"][i,4]-v["coverage"][i,0],circle=v["coverage"][i,0],
                            below=float(v["coverage"][i,0]<.5),prior_ends=float(v["ends"][i,0]))
                        out.append(d)
    return out

def cfgarea(b):
    return (512,2048,8192)[b]

def summary(rows):
    base="low path area product group".split()
    for keys,v in grouping(rows,base).items():
        meta=dict(zip(base,keys))
        normal,=[r for r in v if r["light"]=="regular"]
        alt=[r for r in v if r["light"]!="regular"]
        assert len(alt)==(6 if meta["product"]=="vial" else 5)
        values={k:np.mean([r[k] for r in alt]) for k in normal if k not in (*base,"light")}
        yield dict(**meta,**{k:normal[k] for k in values},**{k+"_shift":x for k,x in values.items()})

def measure(a):
    f=np.array([r["coverage"] for r in a])
    return dict(n=len(a),net=f.sum(),avg=f.mean(),plus=(f>0).sum(),minus=(f<0).sum(),
        half=sum(r["half"] for r in a),orth=np.mean([r["orth"] for r in a]),
        joint=np.mean([r["joint"] for r in a]),nominal=np.mean([r["nominal"] for r in a]),
        ends=sum(r["ends"] for r in a),feasible=sum(r["ends_possible"] for r in a))

def slicing(rows):
    for (low,path,area),v in grouping(rows,["low","path","area"]).items():
        for name,rule in (("all",lambda x:True),("tiny",lambda x:x["tiny"]),("ends",lambda x:x["long"])):
            evals=[r for r in v if rule(r)]
            base=dict(low=low,path=path,area=area,subset=name)
            for group,selected in [
                ("all",lambda r:True),("far",lambda r:r["far"]),("near",lambda r:not r["far"]),
                ("clip",lambda r:r["clip"]),("interior",lambda r:not r["clip"]),
                ("none",lambda r:not r["near"]),("single",lambda r:r["near"]==1),("both",lambda r:r["near"]==2),
                ("short",lambda r:r["dist"]<=100),("long",lambda r:r["dist"]>100),
                ("aligned",lambda r:r["single"] and r["aligned"]**2>=.5),
                ("transverse",lambda r:r["single"] and r["aligned"]**2<.5),
                ("elongated",lambda r:r["aspect"]>=3),("compact",lambda r:0<r["aspect"]<3),
                *[(p,lambda r,p=p:r["product"]==p) for p in CATS]]:
                use=[r for r in evals if selected(r)]
                if use: yield dict(**base,group=group,**measure(use))

def paired(rows):
    for (low,path,area),v in grouping(rows,["low","path","area"]).items():
        for name,rule in (("all",lambda x:True),("tiny",lambda x:x["tiny"]),("ends",lambda x:x["long"])):
            # Filter by the regular mask definition for same-unit contrasts.
            a=[r for r in v if rule(r)]
            f=np.array([r["coverage"] for r in a])
            g=np.array([r["coverage_shift"] for r in a])
            alt=np.array([r["regular_mask_shift"] for r in a])
            pp=np.array([r["product"] for r in a])
            omit=np.array([[x[pp!=p].mean() for p in CATS] for x in (f,g)])
            yield dict(low=low,path=path,area=area,subset=name,n=len(a),regular=f.mean(),shift=g.mean(),
                omit_min=omit[0].min(),omit_max=omit[0].max(),shift_min=omit[1].min(),shift_max=omit[1].max(),
                shift_mask=alt.mean(),both_up=((f>0)&(g>0)).sum(),both_down=((f<0)&(g<0)).sum(),
                flip=((f*g)<0).sum(),corr=np.corrcoef(f,g)[0,1] if min(f.std(),g.std())>0 else None,
                low_one=(f.sum()-f.max())/(len(a)-1),high_one=(f.sum()-f.min())/(len(a)-1))

def main():
    source,manifest=parents()
    assert manifest==V03
    job=read(source)["source"]
    src=read(job)["job"]
    rows=[]
    for p in CATS:
        expired()
        z,cfg=load(job,p)
        rows+=side(p,z,cfg,src)
    scenes=list(summary(rows))
    normal=[r for r in rows if r["light"]=="regular"]
    cuts=list(slicing(normal))
    pairs=list(paired(scenes))
    overview=list(csv.DictReader(parent_file(source,"all.csv").open()))
    for q in pairs:
        if q["subset"]=="ends": continue
        for cond,field in (("regular","regular"),("shifted","shift")):
            ref={r["shape"]:float(r["coverage"]) for r in overview if r["geom"]=="native" and r["head"]=="VH" and
                r["condition"]==cond and all(str(q[k])==r[k] for k in ("path","subset","area","low"))}
            assert abs(q[field]-ref["inverse"]+ref["circle"])<1.e-12
    trimmed("frames",rows);trimmed("scenes",scenes);trimmed("cuts",cuts);trimmed("paired",pairs)
    trimmed("slices",[r for r in cuts if r["area"]==2048 and r["subset"] in ("tiny","ends")])
    trimmed("contrast",[r for r in pairs if r["area"]==2048])
    trimmed("area",[r for r in overview if r["subset"]=="tiny" and r["path"]=="high" and r["shape"] in ("circle","inverse")])
    save("summary.json",dict(manifest=LOCK,source=source,frames=len(rows),scenes=len(scenes),cuts=len(cuts),
        note="Reg vs mean other lighting per scene, matched regular-mask baseline. near counts centers with any true pixel at the nominal filled-circle cutoff (ties included)."))
if __name__=="__main__":
    main()
