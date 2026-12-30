"""N1. Association of whole-frame level and contrast offsets with existing rankings.

Pure CPU, no fitting. The 24x24 cell moments are calculated before the image
normalization from the exact resized RGB arrays. No masks or answer fields
enter the offsets. These are nuisance proxies, not camera parameters.
"""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import digest
from .images import rgb,resized_digest
from .inc_account import table
from .inc_stats import bootstrap
from .runlog import write_json

ARMS=("full.full","q16.pool","late24.avg64","core12.pool","g16")
SUP=("R1","R2")
FACTORS=("level","contrast")


def moments(pixels):
    assert pixels.shape==(672,672,3) and pixels.dtype==np.uint8
    blocks=pixels.reshape(24,28,24,28,3).transpose(0,2,1,3,4).reshape(576,784,3).astype(np.float64)
    return np.stack((blocks.mean(1),np.log1p(blocks.std(1))))


def offsets(query,normal):
    assert query.shape==normal.shape==(2,576,3)
    diff=np.median(query-normal,axis=1)
    assert np.isfinite(diff).all()
    return np.sqrt(np.mean(diff**2,axis=1)),diff


def probability(signed):
    assert np.isfinite(signed).all() and signed.size
    return float((1.+np.sign(signed).mean())/2.)


def comparisons(v,n,signals):
    assert len(v)==len(n)>=1
    result=dict(auc=probability(v[:,None]-n),paired=probability(v-n),
                mean_v=float(v.mean()),mean_n=float(n.mean()))
    if len(n)>=2:
        i,j=np.triu_indices(len(n),1)
        for name,m in signals.items():
            assert len(m)==len(n)
            result[name]=probability((n[i]-n[j])*(m[i]-m[j]))
    return result


def prepare(root):
    data=root/"dataset/data"
    manifest=data/"MANIFEST.sha256"
    files={name:sig for sig,name in [x.split("  ",1) for x in manifest.read_text().splitlines()]}
    sha=digest(manifest)
    hashes={str(manifest):sha}

    def locked(path,expected=None):
        sig=digest(path)
        assert expected is None or sig==expected
        hashes[str(path)]=sig
        return path

    def rows(name):
        p=locked(data/name,files[name])
        return list(map(json.loads,p.read_bytes().splitlines()))

    def scores(src,table):
        folder=root/"summary"/src
        doc=json.loads(locked(folder/"audit.json").read_bytes())
        assert sha==doc["manifest"]
        with locked(folder/table,doc["sha"][table]).open() as f:
            return list(csv.DictReader(f))

    pairs=rows("pairs.jsonl")
    by={p["pair_id"]:p for p in pairs}
    n=len(pairs)
    assert n==len(by) and n in (360,720,1080)
    refs=rows("supports.jsonl")
    items=rows("items.jsonl")
    archive={t["view_id"]:t for t in refs+items}
    assert len(archive)==180+2*n
    idx={}
    for z in scores("geom-fuse","inputs.csv"):
        k,i,s=z["key"],z["pair_id"],z["support"]
        if k in ARMS:
            assert z["support_view"]==by[i]["support"][s] and (s,i,k) not in idx
            idx[s,i,k]=float(z["n"])
    assert len(idx)==len(ARMS)*n*2
    if n==360:
        for z in scores("ablate","cases.csv"):
            if z["arm"]=="ad-nocmp":
                i=z["pair_id"]
                assert by[i]["product"]==z["product"] and by[i]["camera"]==z["camera"]
                assert ("R1",i,"ad-nocmp") not in idx
                idx["R1",i,"ad-nocmp"]=float(z["n"])
        assert len(idx)==(2*len(ARMS)+1)*n
    return data,archive,by,idx,hashes


def measure(data,archive,by,idx):
    def image(view):
        z=archive[view]
        path=data/z["image"]
        assert path.resolve().is_relative_to(data) and digest(path)==z["image_sha256"]
        photo=rgb(path)
        assert resized_digest(photo)==z["resized_sha256"]
        return moments(np.asarray(photo))

    refs={}
    output=[]
    for pid,pair in sorted(by.items()):
        current={}
        for side,prefix in (("visible","v"),("normal","n")):
            view=pair[side]["view_id"]
            item=archive[view]
            assert item["role"]==side and item["pair_id"]==pid
            assert (item["product"],item["camera"])==(pair["product"],pair["camera"])
            current[prefix]=image(view)
        for support in SUP:
            ref=pair["support"][support]
            if ref not in refs:
                refs[ref]=image(ref)
            z=archive[ref]
            assert (z["product"],z["camera"])==(pair["product"],pair["camera"])
            row=dict(product=z["product"],camera=z["camera"],batch=pair["batch"],pair_id=pid,
                     support=support,support_id=ref)
            for prefix,source in current.items():
                rms,color=offsets(source,refs[ref])
                for i,factor in enumerate(FACTORS):
                    key=factor+"_"+prefix
                    row[key]=float(rms[i])
                    for ch,c in zip("rgb",color[i],strict=True):
                        row[key+"_"+ch]=float(c)
            for arm in ARMS+("ad-nocmp",):
                if (support,pid,arm) in idx:
                    row[arm]=idx[support,pid,arm]
            output.append(row)
    assert len(refs)==180 and len(output)==2*len(by)
    return output


def aggregate(rows):
    groups=defaultdict(list)
    for z in rows:
        groups[z["support"],z["product"],z["camera"]].append(z)
    assert len(groups)==180
    detail,product,main=[],[],[]
    results=defaultdict(lambda:defaultdict(list))
    for (support,p,cam),block in sorted(groups.items()):
        def col(key):
            return np.array([z[key] for z in block],dtype=np.float64)
        signals={a:col(a) for a in ARMS+("ad-nocmp",) if a in block[0]}
        for f in FACTORS:
            a=col(f+"_v")
            b=col(f+"_n")
            metrics=comparisons(a,b,signals)
            for m,value in metrics.items():
                obs=len(block)
                n=obs**2 if m=="auc" else (obs*(obs-1)//2 if m in signals else obs)
                results[support,f,m][p].append((value,n))
                detail.append(dict(support=support,product=p,camera=cam,factor=f,metric=m,n=n,value=value))
    w=bootstrap(18,4000,42)
    for (s,f,k),values in sorted(results.items()):
        assert len(values)==18
        ids=sorted(values)
        sums=np.array([sum(x for x,_ in values[t]) for t in ids])
        size=np.array([len(values[t]) for t in ids])
        per_item=np.array([sum(n*v for v,n in values[t]) for t in ids])
        counts=np.array([sum(n for v,n in values[t]) for t in ids])
        for j,p in enumerate(ids):
            product.append(dict(support=s,product=p,factor=f,metric=k,cameras=size[j],n=counts[j],
                                value=sums[j]/size[j]))
        draws=(w@sums)/(w@size)
        lo,hi=np.quantile(draws[1:],[.025,.975])
        main.append(dict(support=s,factor=f,metric=k,cameras=size.sum(),n=counts.sum(),
                         value=float(draws[0]),lo=lo,hi=hi,by_count=per_item.sum()/counts.sum(),
                         above_half=int((sums/size>.5).sum()) if not k.startswith("mean_") else None))
    return main,product,detail


def run(root,out):
    assert not out.exists() and out.parent.is_dir()
    data,archive,by,idx,hashes=prepare(root)
    records=measure(data,archive,by,idx)
    main,product,detail=aggregate(records)
    out.mkdir()
    tables={"cases":records,"main":main,"product":product,"camera":detail}
    for name,rows in tables.items():
        table(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),module=digest(__file__),
        inputs=hashes,sha={n+".csv":digest(out/(n+".csv")) for n in tables},pairs=len(by),
        draws=4000,seed=42,unit="equal weight per nonempty product-camera; resample whole products",
        meaning="n counts V x N for auc, pairs for paired and means, unordered N pairs for concordance. "
                "Any tie scores 0.5. Mean RMS per query, level in RGB codes, contrast log(1+SD). "
                "Camera/pose/defect/illumination mixed. No threshold, model update or causal inference.",
        scope="X only AD no-comparison full m, R1 only. Native raw m and g16.4 on both supports."))
    print(out,len(by),len(main))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
