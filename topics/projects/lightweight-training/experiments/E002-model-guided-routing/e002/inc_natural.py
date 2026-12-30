"""N2 and N3. Matched controls on the original discovery images.

Only the archive keys join signals. No file suffix, label or paired image
contributes to any score, calibration, support selection or inference.
"""
import argparse
import csv
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import EXP,digest
from .inc_account import table
from .inc_cascade import X_INPUTS,X_MANIFEST
from .inc_fuse import cutoff
from .inc_geom_fuse import fit
from . import inc_photometry as light
from .runlog import write_json

NATIVE={"core12.pool":"m28","q16.pool":"m88","full.full":"mfull"}
RAW={**NATIVE,"g16":"g16"}
COMBOS={"f"+k[1:]:(k,"g16") for k in NATIVE.values()}


def audited(folder,file,proof):
    p=folder/"audit.json"
    proof[str(p)]=digest(p)
    meta=json.loads(p.read_bytes())
    expected=meta["sha"][file]
    src=folder/file
    assert digest(src)==expected,src
    proof[str(src)]=expected
    with src.open() as f:
        yield from csv.DictReader(f)


def read_inputs(folder,by,proof):
    result=defaultdict(dict)
    for z in audited(folder,"inputs.csv",proof):
        if z["key"] in RAW:
            alias=RAW[z["key"]]
            s,i=z["support"],z["pair_id"]
            record=result[s,i]
            assert s in light.SUP and by[i]["support"][s]==z["support_view"] and alias not in record
            record[alias]=tuple(float(z[u]) for u in "vn")
    assert len(result)==len(by)*2 and all(set(z)==set(RAW.values()) for z in result.values())
    return dict(result)


def calibrations(x,proof):
    folder=x/"summary/geom-frozen"
    assert digest(folder/"inputs.csv")==X_INPUTS
    data=x/"dataset/data"
    manifest=data/"MANIFEST.sha256"
    assert digest(manifest)==X_MANIFEST
    files={name:sig for sig,name in [line.split("  ",1) for line in manifest.read_text().splitlines()]}
    pairs=data/"pairs.jsonl"
    assert digest(pairs)==files["pairs.jsonl"]
    proof.update({str(manifest):X_MANIFEST,str(pairs):files["pairs.jsonl"]})
    by={z["pair_id"]:z for z in map(json.loads,pairs.open())}
    assert len(by)==360
    src=read_inputs(folder,by,proof)
    keys=sorted({z["product"] for z in by.values()})
    result={}
    for s in light.SUP:
        for product in keys:
            ids=sorted(i for i,z in by.items() if z["product"]!=product)
            assert len(ids)==340
            train={k:np.asarray([src[s,i][k][1] for i in ids]) for k in RAW.values()}
            cuts={k:cutoff(v,10) for k,v in train.items()}
            stats={}
            for kind,fields in COMBOS.items():
                shared=np.column_stack([train[k] for k in fields])
                _,t,mean,sd=fit(shared,shared)
                cuts[kind]=float(t["t10"])
                stats[kind]=dict(mean=mean.tolist(),sd=sd.tolist())
            result[s,product]=dict(cuts=cuts,stats=stats,ids=sha256("\n".join(ids).encode()).hexdigest())
    return result,by,src


def score(data,stats):
    assert set(data)==set(RAW.values()) and all(len(v)==2 for v in data.values())
    result=dict(data)
    for k,fields in COMBOS.items():
        a=stats[k]
        z=(np.array([data[f] for f in fields]).T-np.array(a["mean"]))/np.array(a["sd"])
        result[k]=tuple(float(v) for v in z.sum(1))
    assert np.isfinite(list(result.values())).all()
    return result


def obtain(root,x):
    _,items,by,idx,proof=light.prepare(root)
    directory=root/"summary"
    fold,old,base=calibrations(x,proof)
    n=len(by)
    values=read_inputs(directory/"geom-fuse",by,proof)
    if n==360:
        assert root==x and by==old and values==base
    else:
        assert set(old).isdisjoint(by)
        assert {p[r]["group_id"] for p in old.values() for r in ("normal","visible")}.isdisjoint(
            p[r]["group_id"] for p in by.values() for r in ("normal","visible"))
    records={}
    for z in audited(directory/"photometry","cases.csv",proof):
        s,i=z["support"],z["pair_id"]
        p=by[i]
        assert z["support_id"]==p["support"][s] and (s,i) not in records
        info={k:p[k] for k in ("product","camera","batch","pair_id")}
        assert all(value==z[k] for k,value in info.items())
        fit_info=fold[s,p["product"]]
        obs=score(values[s,i],fit_info["stats"])
        for key,alias in RAW.items():
            assert idx[s,i,key]==obs[alias][1]==float(z[key])
        for factor in light.FACTORS:
            obs[factor]=tuple(float(z[factor+"_"+u]) for u in "vn")
        vis=p["visible"]
        item=items[vis["view_id"]]
        records[s,i]=dict(**info,code=item["defect_code"],bin=item["area_bin"],
            view_v=vis["view_id"],view_n=p["normal"]["view_id"],support=s,scores=obs,cuts=fit_info["cuts"])
    assert records.keys()==values.keys()
    if n==360:
        for z in audited(directory/"ablate","cases.csv",proof):
            if z["arm"]=="ad-nocmp":
                i=z["pair_id"]
                assert float(z["n"])==idx["R1",i,"ad-nocmp"]
                scores=records["R1",i]["scores"]
                assert "ad" not in scores
                scores["ad"]=tuple(float(z[k]) for k in "vn")
        assert sum("ad" in d["scores"] for d in records.values())==360
    else:
        checked=set()
        for z in audited(directory/"geom-fuse","cases.csv",proof):
            arm=z["arm"]
            if z["policy"]!="frozen" or z["method"] not in ("m","m+g16") or arm not in NATIVE:
                continue
            s,i=z["support"],z["pair_id"]
            a=NATIVE[arm] if z["method"]=="m" else "f"+NATIVE[arm][1:]
            rec=records[s,i]
            assert (s,i,a) not in checked
            vals=rec["scores"][a]
            cut=rec["cuts"][a]
            assert np.allclose([*vals,cut],[float(z[c]) for c in ("v","n","t10")],rtol=0,atol=1e-12)
            assert [int(v>cut) for v in vals]==[int(z[k]) for k in ("hit10","fp10")]
            checked.add((s,i,a))
        assert len(checked)==n*12
    counts=Counter((s,z["product"],z["camera"]) for (s,i),z in records.items())
    assert len(counts)==180 and min(counts.values())>=2
    product=Counter((s,z["product"]) for (s,i),z in records.items())
    assert len(product)==36 and set(product.values())=={n//18}
    return list(records.values()),fold,proof


def run(root,x,out):
    from . import inc_days,inc_straddle
    assert not out.exists() and out.parent.is_dir()
    rows,fold,proof=obtain(root,x)
    tabs={}
    for worker in (inc_days,inc_straddle):
        results=worker.aggregate(rows)
        for key,rr in results.items():
            assert key not in tabs and rr and Path(key).name==key
            tabs[key]=rr
    out.mkdir()
    for key,t in tabs.items():
        table(out/(key+".csv"),t)
    names=("inc_natural","inc_days","inc_straddle","inc_photometry","inc_stats","inc_geom_fuse","inc_fuse")
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),pairs=len(rows)//2,
        modules={k:digest(EXP/"e002"/(k+".py")) for k in names},inputs=proof,
        sha={k+".csv":digest(out/(k+".csv")) for k in tabs},
        calibration=[dict(support=s,product=p,**data) for (s,p),data in sorted(fold.items())],
        notes="m = original binary margin, f = X z(m) + z(g16), both before early exit. "
        "28 = 16 + 12, 88 = 16 + 72, full = 576 + 576, ad = no comparison X R1 only. "
        "Dates are filename suffixes, used only in retrospective diagnostics.",
        seed=42,draws=4000))
    print(out,len(rows),{k:len(z) for k,z in tabs.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","x","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    run(args.root.resolve(),args.x.resolve(),args.out.resolve())
