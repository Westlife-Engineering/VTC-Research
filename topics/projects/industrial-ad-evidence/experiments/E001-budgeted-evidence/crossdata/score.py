"""V04-score. Read only passed, complete maps. Same scene can occur once within a light."""
from collections import defaultdict
import json
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from common import ROOT,paired,parent_file,read_jsonl,save,sha,expired,auc
from scorecard import dump_metrics,metric,parents,read,table
from crossdata.records import CATS,TAPS,LOCK,grids,samples


def inventory():
    known={}
    h01="20261226T202837Z-gpu39-ee4ebb23ff1c4a08b9733cd11a929c99"
    def source(run):
        folder=ROOT/"runs"/run
        data=(folder/"source.json").read_bytes()
        assert sha(data)==json.loads((folder/"run.json").read_bytes())["working_tree_hash"]
        return json.loads(data)
    old=source(h01)
    for rid in parents():
        current=source(rid)
        for file in ("engine.py","vision/prefix.py","vision/grid.py","evidence/memory.py","roles/data.py"):
            assert old[file]==current[file]
        d=read(rid)
        p,s=d["product"],d["side"]
        assert d["manifest_sha256"]==LOCK and tuple(d["layers"])==TAPS and not d["language"]
        refs,rows=samples(p)
        assert d["ref"]==[r["id"] for r in refs] and d["n"]==len(rows)
        assert d["grids"]==grids(refs[0],s)
        assert (p,s) not in known
        arms={}
        for key,(h,w) in d["grids"].items():
            pred=read_jsonl(parent_file(rid,key+".jsonl"))
            paired(pred,rows)
            maps=np.load(parent_file(rid,key+".npy"),allow_pickle=False)
            assert maps.shape==(len(rows),len(TAPS),h*w) and np.isfinite(maps).all()
            assert all(sha(x.tobytes())==r["sha"] for r,x in zip(pred,maps,strict=True))
            arms[key]=maps
        known[p,s]=(rid,arms)
    assert set(known)=={(p,s) for p in CATS for s in (392,672)}
    return known


def masks(dev,shapes):
    out={hw:np.zeros((len(dev),hw[0]*hw[1]),dtype=np.int64) for hw in shapes}
    for i,row in enumerate(dev):
        expired()
        if not row["label"]:
            continue
        raw=Path(row["mask_path"]).read_bytes()
        assert sha(raw)==row["mask_sha256"]
        with Image.open(BytesIO(raw)) as im:
            assert im.size==(row["width"],row["height"])
            y,x=np.nonzero(np.asarray(im.convert("L")))
        assert len(y)==row["mask_pixels"]>0 and (400*len(y)<row["height"]*row["width"])==bool(row["tiny"])
        for (h,w),v in out.items():
            cy=(2*y+1)*h//(2*row["height"])
            cx=(2*x+1)*w//(2*row["width"])
            v[i]=np.bincount(cy*w+cx,minlength=h*w)
    return out


def regions(h,w):
    y,x=np.indices((h,w)).reshape(2,-1)
    edge=(4*np.minimum(2*y+1,2*h-2*y-1)<h)|(4*np.minimum(2*x+1,2*w-2*x-1)<w)
    return dict(full=np.ones(h*w,bool),edge=edge,center=~edge)


def readout(m,k,region):
    indices=np.flatnonzero(region)
    assert k<=len(indices)
    picks=indices[np.argsort(-m[:,indices],kind="stable",axis=1)[:,:k]]
    scores=np.take_along_axis(m,picks,axis=1).astype(np.float64).mean(1)
    cut=float(scores[:16].max())
    return scores[16:],picks[16:],cut


def stats(cells,y,tiny,z,picks,cut,ix):
    pos=ix[y[ix]]
    neg=ix[~y[ix]]
    assert len(pos)==15 and len(neg)>0
    overlap=cells[pos][:,picks[pos]].sum(axis=-1)
    found=overlap.diagonal()
    cover=found/cells[pos].sum(axis=1)
    hit=found>0
    other=((overlap>0).sum(1)-hit)/(len(pos)-1)
    d=z[pos,None]-z[neg]
    win=((d>0)+.5*(d==0)).mean(1)
    assert abs(win.mean()-auc(z[ix],y[ix]))<1e-12
    flags=z>cut
    data=dict(normals=len(neg),fp=int(flags[neg].sum()),fpr=float(flags[neg].mean()),cut=cut)
    for key,use in (("all",np.ones(len(pos),dtype=bool)),("tiny",tiny[pos])):
        a=flags[pos][use]
        h=hit[use]
        stats=dict(n=int(use.sum()),tp=int(a.sum()),recall=float(a.mean()),hit=int(h.sum()),hit_rate=float(h.mean()),
                   alert_hit=int((a&h).sum()),other_expect=float(other[use].sum()),other=float(other[use].mean()),
                   coverage=float(cover[use].mean()),auc=float(win[use].mean()),
                   wins_hit=float(win[use][h].sum()),wins_missed=float(win[use][~h].sum()))
        data.update({key+"_"+k:v for k,v in stats.items()})
    return data,dict(tp=flags[ix]&y[ix],fp=flags[ix]&~y[ix],hit=hit,alert_hit=hit&flags[pos],
                     tiny_tp=flags[pos]&tiny[pos],tiny_hit=hit&tiny[pos],tiny_alert_hit=hit&tiny[pos]&flags[pos])


def flips(a,b):
    out={}
    for key,u in a.items():
        v=b[key]
        assert u.shape==v.shape
        out[key+"_up"]=int((v&~u).sum())
        out[key+"_down"]=int((u&~v).sum())
    return out


def per_product(p,known):
    ref,query=samples(p)
    dev=query[16:]
    y=np.array([x["label"] for x in dev],bool)
    tiny=np.array([x["tiny"] for x in dev],bool)
    lights=sorted({x["source_lighting"] for x in dev})
    ix={}
    for light in lights:
        ix[light]=np.asarray(sorted([i for i,r in enumerate(dev) if r["source_lighting"]==light],key=lambda i:dev[i]["group"]))
    assert len({tuple(dev[i]["group"] for i in j) for j in ix.values()})==1
    shapes=[tuple(v) for s in (392,672) for v in grids(ref[0],s).values()]
    truth=masks(dev,shapes)
    geometry=[]
    results=[]
    pairs=[]
    full={}
    for side in (392,672):
        rid,arms=known[p,side]
        for mode,(h,w) in grids(ref[0],side).items():
            k=2 if side==392 else 6
            width,height=28*w,28*h
            regs=regions(h,w)
            geometry.append(dict(product=p,side=side,mode=mode,width=width,height=height,cells=h*w,
                area_ratio=width*height/side**2,aspect_ratio=(w/h)/(ref[0]["width"]/ref[0]["height"]),
                k=k,rate=k/(h*w),edge_cells=int(regs["edge"].sum()),run=rid))
            for layer,t in enumerate(TAPS):
                expired()
                for region,use in regs.items():
                    z,picks,cut=readout(arms[mode][:,layer],k,use)
                    base=dict(product=p,mode=mode,side=side,layer=t,region=region)
                    for light in ["regular"]+[l for l in lights if l!="regular"]:
                        r,a=stats(truth[h,w],y,tiny,z,picks,cut,ix[light])
                        if light=="regular":
                            stable=a
                            if region=="full":
                                full[mode,side,t]=a
                        results.append(dict(**base,light=light,**r,**flips(stable,a)))
    def compare(reason,u,v):
        pairs.append(dict(product=p,contrast=reason,first="-".join(map(str,u)),
                          second="-".join(map(str,v)),**flips(full[u],full[v])))
    compare("primary",("square",392,20),("square",672,23))
    for layer in (20,23):
        for mode in ("square","aspect"):
            compare("scale",(mode,392,layer),(mode,672,layer))
        for side in (392,672):
            compare("aspect",("square",side,layer),("aspect",side,layer))
    for mode in ("square","aspect"):
        for side in (392,672):
            compare("depth",(mode,side,20),(mode,side,23))
    return geometry,results,pairs


def reduce_table(data,fields):
    group=defaultdict(list)
    for r in data:
        group[tuple(r[k] for k in fields)].append(r)
    out=[]
    for key,part in group.items():
        d=dict(zip(fields,key))
        for k,v in part[0].items():
            if k not in fields and type(v) in (float,int):
                d[k]=float(np.mean([r[k] for r in part]))
        out.append(d)
    return out


def main():
    known=inventory()
    geometry=[]
    pairs=[]
    results=[]
    for p in CATS:
        g,r,f=per_product(p,known)
        results.extend(r)
        pairs.extend(f)
        geometry.extend(g)
        print(p,len(r),flush=True)
    table("geometry.csv",geometry)
    table("lights.csv",results)
    table("flips.csv",pairs)
    fields=["mode","side","layer","region"]
    prod=[dict(**r,condition="regular") for r in results if r["light"]=="regular"]
    other=reduce_table([r for r in results if r["light"]!="regular"],["product"]+fields)
    prod=[{k:v for k,v in r.items() if k!="light"} for r in prod]+[dict(**r,condition="shifted") for r in other]
    table("products.csv",prod)
    macro=reduce_table(prod,fields+["condition"])
    assert len(macro)==96 and len(prod)==384
    for row in macro:
        part=[r for r in prod if all(r[k]==row[k] for k in fields+["condition"])]
        assert len(part)==4
        for k in ("normals fp all_n all_tp all_hit all_alert_hit all_other_expect tiny_n tiny_tp tiny_hit "
                  "tiny_alert_hit tiny_other_expect all_wins_hit all_wins_missed tiny_wins_hit tiny_wins_missed").split():
            row[k]=sum(r[k] for r in part)
        assert (row["all_n"],row["normals"],row["tiny_n"])==(60,27,35)
        for key in list(row):
            if key.endswith(("_up","_down")):
                row[key]=sum(r[key] for r in part)
        for key in ("all","tiny"):
            hit=row[key+"_hit"]
            miss=row[key+"_n"]-hit
            row[key+"_auc_hit"]=row[key+"_wins_hit"]/hit if hit>0 else ""
            row[key+"_auc_miss"]=row[key+"_wins_missed"]/miss if miss>0 else ""
    table("summary.csv",macro)
    leave=[]
    for drop in CATS:
        kept=[r for r in prod if r["product"]!=drop and r["region"]=="full"]
        for row in reduce_table(kept,fields+["condition"]):
            keep=fields+["condition","all_auc","tiny_auc","all_hit_rate","tiny_hit_rate","fpr"]
            leave.append(dict(drop=drop,**{k:row[k] for k in keep}))
    table("leave.csv",leave)
    primary=[r for r in macro if r["region"]=="full" and (r["side"],r["layer"]) in ((392,20),(672,23))]
    assert len(primary)==8
    items=[]
    for r in primary:
        arm=f'{r["mode"]}-{r["side"]}-b{r["layer"]}'
        for k in ("all_auc","tiny_auc","all_hit_rate","tiny_hit_rate","fpr"):
            items.append(metric("A2-public-dev",r["condition"],arm,k,r[k],"fraction","summary.csv"))
    dump_metrics(items)
    save("summary.json",dict(primary=primary,parents=parents(),manifest=LOCK,paired=pairs,
         source="P2b public development; regular once per scene; shifted scene means; four-product macro"))
    print([r for r in pairs if r["contrast"]=="primary"])


if __name__=="__main__":
    main()
