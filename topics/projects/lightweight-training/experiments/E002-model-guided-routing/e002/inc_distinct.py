"""V9. Four subrows, one normal neighbourhood. Effects of removing support-row reuse."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_codrift as v8, inc_distinct_op as op
from .inc_hidden_window import d,read,require,sha,table,digest,write_json

w = v8.w
ARMS = ("unique","replay","shuffle","h16","g16","g24","M7")
G = v8.op.GRID


def setup(root,proof):
    sample = w.Sample(root/"dataset")
    require(sample.manifest_sha256==d.X_MANIFEST and len(sample.pairs)==360,"X population")
    taps = v8.taps(root,proof)
    require(set(taps)==set(sample.items)|set(sample.support_rows),"images")
    entries,_ = w.b8.index(root)
    geom = w.geometry.index(root)
    meta = json.loads(read(root/"summary/influence/audit.json",proof))
    for rel in ("isolate-input/audit.json","isolate-input/inputs.jsonl","subspace-design/audit.json",
                "subspace-design/inputs.jsonl"):
        path = root/"summary"/rel
        require(sha(read(path,proof))==meta["inputs"][str(path)],"source binding")
    old = {}
    spec = root/"config/influence01.queue.json"
    require(sha(read(spec,proof))==meta["inputs"][str(spec)],"V6 queue")
    for job in json.loads(spec.read_bytes())["jobs"]:
        path = Path(job["run"])/"provenance/items.jsonl"
        raw = read(path,proof)
        require(sha(raw)==meta["inputs"][str(path)],"V6 tape")
        for z in map(json.loads,raw.splitlines()):
            key = i,s,t = z["pair_id"],z["support"],z["role"]
            require(key not in old and z["status"]=="passed" and z["parts"]["match"]["ref"]==geom[i,s]["support_id"],
                    "native source")
            old[key] = z["parts"]["match"]["basic"]
    require(len(old)==1440,"all images")
    return sample,taps,entries,geom,old


def unit(root,proof,z):
    data = read(root/z["path"],proof)
    require(len(data)==576*4*1280*2 and sha(data)==z["sha256"],"H16 storage")
    return op.unit(torch.frombuffer(bytearray(data),dtype=torch.bfloat16).reshape(576,4,1280))


def top(x):
    require(len(x)==576 and np.isfinite(x).all(),"cell scores")
    return np.argsort(-x,kind="stable")[:12]


def location(indices,trial,signal):
    vec = np.zeros(576,dtype=bool)
    vec[indices] = True
    require(vec.sum()==12,"selection")
    a,b = trial["truth"],trial["placebo"]
    require(len(a)==len(b)>0 and not set(a).intersection(b),"comparison")
    votes = vec[G].sum(1)
    count = int(votes[a].sum()-votes[b].sum())
    if signal is None:
        return count,None
    win = np.sort(np.clip(signal[G].astype(float),0,2),axis=1)[:,-4:].mean(1)
    return count,float(win[a].mean()-win[b].mean())


def record(raw,old,m7,trial,cover,head):
    signals = dict(raw,**{k:np.array(old[k],float) for k in ("h16","g16","g24")})
    error = np.abs(signals["h16"]-signals["replay"])
    require(error.max()<1.e-5,"local h16 numeric replay")
    choices = {k:top(z) for k,z in signals.items()}
    choices["M7"] = np.array(m7,dtype=int)
    for arm in ARMS:
        sel = choices[arm]
        require(sel.shape==(12,) and len(set(sel))==12 and 0<=sel.min()<=sel.max()<576,"actual 12")
        count,win = location(sel,trial,signals.get(arm)) if trial["eligible"] else (None,None)
        cells = " ".join(map(str,sel))
        row = dict(head,arm=arm,cells=cells,count=count,win=win,error_max=float(error.max()),
                   changed=int(set(sel)!=set(choices["h16"])),kept=len(set(sel)&set(choices["h16"])),
                   hits=int((cover[sel]>0).any()) if cover is not None else None,
                   area=float(cover[sel].sum()/cover.sum()) if cover is not None else None)
        if arm in raw:
            penalty = raw[arm]-raw["replay"]
            require((penalty>=0).all(),"assignment gains similarity")
            row.update(active=float((penalty>0).mean()),extra=float(penalty.mean()),
                       active_top=float((penalty[sel]>0).mean()),extra_top=float(penalty[sel].mean()),
                       bound=float(penalty.max()))
        else:
            row.update(active=None,extra=None,active_top=None,extra_top=None,bound=None)
        yield row


def extract(root,proof,limit=360):
    sample,by,entries,geom,old = setup(root,proof)
    ids = op.columns()
    @lru_cache(maxsize=4)
    def normal(v):
        return op.lookup(unit(root,proof,by[v]),ids)

    pairs = {p["pair_id"]:p for p in sample.pairs}
    for j,i in enumerate(list(w.order(sample))[:limit],1):
        pair = pairs[i]
        anchor = ("R1","R2")[d.sha256(("C2-"+i).encode()).digest()[0]%2]
        trial = geom[i,anchor]
        for role,obj in sample.sides(pair):
            v = obj["view_id"]
            q = unit(root,proof,by[v])
            cover = None
            if role=="visible":
                cover = np.asarray(sample.items[v]["coverage"],float).reshape(576)
                require(cover.min()>=0 and cover.sum()>0,"label")
            for s in d.SUPPORTS:
                old_entry = entries["qwen",s,v]
                ref = pair["support"][s]
                require(ref==old_entry["ref"] and by[v]["kind"]=="query" and by[ref]["kind"]=="support" and
                        by[v]["pixels"]==old_entry["query_pixels"] and by[v]["z"]==old_entry["query_sha"] and
                        by[ref]["pixels"]==old_entry["ref_pixels"] and by[ref]["z"]==old_entry["ref_z_sha"],
                        "native taps")
                raw = op.score(q,normal(ref),ids)
                head = {k:pair[k] for k in ("pair_id","product","camera","batch")}
                head.update(bin=trial["pair_bin"],code=trial["pair_code"])
                head.update(anchor=anchor,eligible=int(trial["eligible"]),support=s,role=role,view_id=v)
                yield from record(raw,old[i,s,role],old_entry["query_cells"],trial,cover,head)
        if j%40==0:
            print("V9",j,flush=True)


def save(root,out):
    require(__debug__ and out==root/"summary/distinct" and not out.exists(),"fresh V9")
    torch.set_num_threads(1)
    proof = {}
    rows = list(extract(root,proof))
    require(len(rows)==360*4*7 and sum(z["eligible"] for z in rows)==351*4*7 and
            all(digest(k)==h for k,h in proof.items()),"evidence")
    out.mkdir()
    table(out/"cases.csv",rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),inputs=proof,
        module=digest(__file__),manifest=d.X_MANIFEST,n=360,eligible=351,torch=str(torch.__version__),
        modules={str(m.__file__):digest(m.__file__) for m in (op,v8,v8.op,w,w.b8,w.geometry,d)},
        sha={"cases.csv":digest(out/"cases.csv")},
        scope="V9. 576 cells times four H16 subrows. Per-query local distances, no paired image or mask "
              "in the selector. Labels enter only after the candidate vector and M7 baseline are fixed. "
              "replay=CPU h16, h16=V6 original device h16. unique=injective, shuffle=renamed subrows.",
        max_error=max(z["error_max"] for z in rows)))
    print(out,len(rows),max(z["error_max"] for z in rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    save(**vars(parser.parse_args()))
