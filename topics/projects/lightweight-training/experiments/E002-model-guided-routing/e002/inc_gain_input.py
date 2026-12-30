"""N7. Global 0.90 contrast, measured at the frozen BF16 processor output."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_tone_float as smooth,inc_tone as tone,images
from .config import digest
from .inc_account import table
from .inc_photometry import offsets
from .runlog import write_json

GAIN=.90
CELLS=("00","10","01","11")


def render(x,state):
    assert state in ("0","1")
    lut=smooth.lut_for(x.mean((0,1)),dict(gain=[GAIN if state=="1" else 1.]*3))
    return smooth.pack(x,lut),lut


def image(path,record):
    assert digest(path)==record["image"]
    x=np.asarray(images.rgb(path))
    assert tone.pixel_hash(x)==record["rgb"]
    return x


def pixels(image_path,record):
    """Physical patch rows. Visit each input independently of the other image."""
    x=image(image_path,record)
    result={}
    for state in ("0","1"):
        px,_=render(x,state)
        assert smooth.tensor_sha(px)==record["sha"+state]
        result[state]=px
    return result


def audited(path,expected,proof):
    actual=digest(path)
    if expected is not None:
        assert expected==actual
    proof[str(path)]=actual
    return path


def index(root):
    base=root/"summary/gain-input"
    info=json.loads((base/"audit.json").read_bytes())
    assert info["manifest"]==digest(root/"dataset/data/MANIFEST.sha256")
    assert info["gate"] and info["gain"]==GAIN
    assert info["module"]==digest(__file__) and info["helper"]==digest(smooth.__file__)
    records=list(map(json.loads,audited(base/"views.jsonl",info["sha"]["views.jsonl"],{}).open()))
    result={z["view_id"]:z for z in records}
    assert len(result)==len(records)==900
    return result


def pooled(moment):
    mu,sd=moment[0],np.expm1(moment[1])
    assert mu.shape==sd.shape==(576,3)
    return mu.mean(0),np.sqrt(((mu-mu.mean(0))**2+sd**2).mean(0))


def prepare(root,proof):
    base=root/"dataset/data"
    manifest=audited(base/"MANIFEST.sha256",None,proof)
    files={name:sig for sig,name in [x.split("  ",1) for x in manifest.read_text().splitlines()]}

    def read(name):
        return list(map(json.loads,audited(base/name,files[name],proof).open()))

    pairs=read("pairs.jsonl")
    by={p["pair_id"]:p for p in pairs}
    items=read("items.jsonl")+read("supports.jsonl")
    refs={z["view_id"]:z for z in items}
    assert len(by)==len(pairs)==360 and len(items)==len(refs)==900
    folder=root/"summary/tone-float"
    meta=json.loads(audited(folder/"audit.json",None,proof).read_bytes())
    assert meta["manifest"]==proof[str(manifest)]
    assert meta["module"]==digest(smooth.__file__)
    expected={}
    for z in map(json.loads,audited(folder/"proof.jsonl",meta["sha"]["proof.jsonl"],proof).open()):
        for side,key in (("Q","query_id"),("R","support_id")):
            sha=z[side]["O"]["bf16_sha256"]
            assert expected.setdefault(z[key],sha)==sha
    assert set(expected)==set(refs)
    return proof[str(manifest)],by,refs,expected


def build(root,items,expected):
    rows=[]
    moments={}
    channels=[]
    for i,(view,item) in enumerate(sorted(items.items())):
        rec=dict(view_id=view,image=item["image_sha256"],rgb=item["resized_sha256"])
        x=image(root/"dataset/data"/item["image"],rec)
        vals=[]
        for state in "01":
            px,lut=render(x,state)
            rec["sha"+state]=smooth.tensor_sha(px)
            if state=="0":
                assert rec["sha0"]==expected[view]
            else:
                smooth.verify_stock(x,lut,px,False)
            moments[view,state]=smooth.inverse_moments(px)
            vals.append(pooled(moments[view,state]))
        (before,base),(after,new)=vals
        for j,ch in enumerate("rgb"):
            ratio=float(new[j]/base[j]) if base[j] else None
            channels.append(dict(view_id=view,channel=ch,sd0=base[j],sd1=new[j],before=before[j],
                                 drift=after[j]-before[j],ratio=ratio,eligible=base[j]>=5,
                                 ok=bool(ratio is not None and .88<=ratio<=.92)))
        assert rec["sha0"]!=rec["sha1"] or np.all(base<5)
        rows.append(rec)
        if (i+1)%180==0:
            print(i+1,"of",len(items),flush=True)
    return rows,moments,channels


def check(by,moments,channels):
    block=defaultdict(list)
    cases=[]
    for pid,p in sorted(by.items()):
        for s,rid in sorted(p["support"].items()):
            for side,role in (("V","visible"),("N","normal")):
                view=p[role]["view_id"]
                row=dict(support=s,side=side,pair_id=pid,view=view,reference=rid)
                for arm in CELLS:
                    sizes,_=offsets(moments[view,arm[0]],moments[rid,arm[1]])
                    row["level"+arm],row["contrast"+arm]=sizes
                for key in ("level","contrast"):
                    row["I_"+key]=sum(row[key+a]*(1 if a[0]!=a[1] else -1) for a in CELLS)/2
                block[s,side].append(row)
                cases.append(row)
    main=[]
    for (s,side),rows in sorted(block.items()):
        assert len(rows)==360
        for k in list(rows[0])[5:]:
            values=np.array([z[k] for z in rows])
            main.append(dict(support=s,side=side,metric=k,n=len(values),mean=values.mean(),
                             p05=np.quantile(values,.05),median=np.median(values),p95=np.quantile(values,.95),
                             positive=int((values>0).sum())))
    valid=[z for z in channels if z["eligible"]]
    rate=sum(z["ok"] for z in valid)/len(valid)
    ratio=np.array([z["ratio"] for z in valid])
    cert=dict(n=len(channels),eligible=len(valid),passed=sum(z["ok"] for z in valid),rate=rate,
              gate=rate>=.95,median=float(np.median(ratio)),minimum=float(ratio.min()),maximum=float(ratio.max()),
              max_mean_shift=max(abs(float(z["drift"])) for z in channels))
    return cert,cases,main


def run(root,out):
    assert not out.exists() and out.parent.is_dir()
    proof={}
    manifest,by,refs,expected=prepare(root,proof)
    rows,moments,channels=build(root,refs,expected)
    cert,cases,main=check(by,moments,channels)
    out.mkdir()
    with (out/"views.jsonl").open("x") as src:
        for row in rows:
            print(json.dumps(row,sort_keys=True,allow_nan=False),file=src)
    tabs={"cases.csv":cases,"channels.csv":channels,"main.csv":main,"dosage.csv":[cert]}
    for name,rr in tabs.items():
        table(out/name,rr)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=manifest,
        module=digest(__file__),helper=digest(smooth.__file__),inputs=proof,
        sha={k:digest(out/k) for k in ("views.jsonl",*tabs)},gain=GAIN,stock_checks=len(refs),**cert,
        scope="X. Whole-image RGB codes after converting normalized BF16 processor values back. "
              "0 unaltered, 1 centered gain 0.9, query first. SD measured over all 672x672 pixels, "
              "per channel. I is off-diagonal mean minus diagonal mean. No model answers used."))
    if cert["gate"]:
        assert index(root)=={r["view_id"]:r for r in rows}
    print(out,cert)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out"):
        p.add_argument("--"+name,required=True,type=Path)
    args=p.parse_args()
    run(args.root.resolve(),args.out.resolve())
