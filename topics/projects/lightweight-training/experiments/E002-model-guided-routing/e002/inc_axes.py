"""B10 preflight. Can we exclude every nominated channel while matching all row inner products?"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from safetensors import safe_open
import torch

from . import inc_subspace_design as design, inc_lens
from .config import AD_DIR, QWEN_DIR, digest, load_pilot
from .inc_account import table
from .inc_fuse import cohort, read, require
from .runlog import write_json

PARAMS = ("input_layernorm", "self_attn.k_proj", "self_attn.v_proj")
WIDTH, K = 3584, 112
TOL = 1.e-10


def axes(model, folder, proof):
    meta = json.loads(inc_lens.checked(folder/"audit.json", inc_lens.PARAMS, proof).read_bytes())
    require(meta["revisions"] == load_pilot()["revisions"], "weight revisions")
    index = (AD_DIR if model == "ad" else QWEN_DIR)/"model.safetensors.index.json"
    require(str(index) == meta[model]["index"], "index identity")
    mapping = json.loads(inc_lens.checked(index, meta[model]["sha256"], proof).read_bytes())["weight_map"]
    with inc_lens.checked(folder/"parameters.csv", meta["sha"]["parameters.csv"], proof).open() as f:
        params = {z["key"]:z for z in csv.DictReader(f)}
    values, checks = [], {}
    for name in PARAMS:
        key = "model.layers.0."+name+".weight"
        path = index.parent/mapping[key]
        with safe_open(path, framework="pt", device="cpu") as sf:
            x = sf.get_tensor(key)
            require(x.dtype==torch.bfloat16 and x.is_contiguous(), "weights")
            sha = hashlib.sha256(memoryview(x.view(torch.uint8).numpy())).hexdigest()
            require(sha == params[key][model], "weight content")
            checks[key] = dict(path=str(path), sha256=sha)
            values.append(x.double().numpy())
    g,k,v = values
    require(g.shape==(WIDTH,) and k.shape==v.shape==(512,WIDTH), "K/V projection shape")
    gain = np.abs(g)*np.linalg.norm(np.concatenate([k,v]),axis=0)
    require(np.isfinite(gain).all(), "invalid gain")
    return np.argsort(-gain,kind="stable")[:K],gain,checks


def matrix(v,n,s,e):
    t = np.vstack([v,n,s])
    d = v-n
    z = d[:,e]
    h = np.delete(t,e,axis=1)
    # U has zeros off E. U T^T and U U^T therefore need only the columns in E.
    a = z@t[:,e].T
    g = z@z.T
    c = h@h.T
    w = np.linalg.eigvalsh(c)
    require(w[-1]>0 and w[0]>=-TOL*w[-1], "support Gram")
    rank = bool(w[0] > TOL*w[-1])
    b = np.linalg.solve(c,a.T).T@h if rank else None
    return g,a,h,b,w[0]/w[-1]


def feasible(v,n,s,e):
    g,a,h,b,ratio = matrix(v,n,s,e)
    energy = float(np.trace(g))
    norm2 = float(np.sum((v-n)**2))
    require(energy>0 and norm2>=energy, "zero or excessive dose")
    minimum = float(np.linalg.eigvalsh(g-b@b.T)[0]/np.linalg.eigvalsh(g)[-1]) if b is not None else None
    err = float(np.linalg.norm(b@h.T-a)/np.linalg.norm(a)) if b is not None else None
    require(err is None or err<TOL, "minimum solution")
    return dict(eligible=minimum is not None and minimum>=-TOL, minimum=minimum, ratio=float(ratio),
                err=err, share=energy/norm2, mandatory=float(np.sum(b*b)/energy) if b is not None else None)


def run(root,checkpoint,out):
    require(__debug__ and out==root/"summary/axes" and not out.exists(), "new output only")
    torch.set_num_threads(1)
    data,proof = root/"dataset/data",{}
    pairs,groups,h = cohort(data,proof)
    require(h==design.X_MANIFEST and len(groups)==720 and len(pairs)==360, "X")
    items = {r["view_id"]:r for r in map(json.loads,read(data/"items.jsonl",proof).splitlines())}
    records,refs,_ = design.parents(root,pairs,proof)
    chosen,weight,main,cases = [],{},[],[]
    for m in design.MODELS:
        e,gain,weight[m] = axes(m,checkpoint,proof)
        for j,i in enumerate(e):
            chosen.append(dict(model=m,rank=j+1,column=int(i),gain=float(gain[i])))
        for pid,p in sorted(pairs.items()):
            a,b = (p[role]["view_id"] for role in ("visible","normal"))
            v,n = (design.query(root,records[m,"R1",view],items[view],proof).double().numpy() for view in (a,b))
            for s in design.SUPPORTS:
                cells = records[m,s,a]["query_cells"]
                ref = refs[m,s,p["product"],p["camera"]].double().numpy()
                row = feasible(v[cells],n[cells],ref,e)
                cases.append(dict(model=m,support=s,pair_id=pid,product=p["product"],camera=p["camera"],**row))
        for s in design.SUPPORTS:
            sub = [z for z in cases if z["model"]==m and z["support"]==s]
            require(len(sub)==360, "test count")
            minimum = [z["minimum"] for z in sub if z["minimum"] is not None]
            main.append(dict(model=m,support=s,n=len(sub),ranked=len(minimum),
                             eligible=sum(z["eligible"] for z in sub),worst=min(minimum,default=None),
                             min_ratio=min(z["ratio"] for z in sub),
                             share=float(np.mean([z["share"] for z in sub]))))
    out.mkdir()
    for name,rows in (("main",main),("columns",chosen),("cases",cases)):
        table(out/(name+".csv"),rows)
    gate = {m:all(z["eligible"]==360 for z in main if z["model"]==m) for m in design.MODELS}
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=h,gate=gate,
        inputs=proof,weights=weight,columns=K,tol=TOL,module=digest(__file__),
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="Geometry only. V-selected positions on both V/N. No answer effect or calibration."))
    print(out,gate,main)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","checkpoint","out"):
        p.add_argument("--"+key,required=True,type=Path)
    run(**vars(p.parse_args()))
