"""N5. Seal all training maps before reading masks. Reuse the frozen N4 estimands."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import torch

from . import matched_drift as md, matched_drift_audit as ma
from .data import load_rows
from .locks import ROOT,digest
from .pixel_audit import save
from .routes import Routes
from .routes_map import spatial_evidence
from .routes_map_extract import load

OLD = ROOT/"scores/matched-drift-20261228T042703Z-gpu41-671c920e-d21a-41d9-9f6d-2e8249bf1fc1"
N4 = "98fb06928f5940d83160073cba34431a2c4c288a4c187f3ce3777b7bff9586f0"
PLAN = "f18e1abaf968e3450967f8b29cdbdbe50627a95d7852bff8bba5e26ebad02933"
MANIFESTS = dict(route=ma.SHA,warm="4556302aed5a38f9cdbd1a5b3267716c6e4ef7b5e4e697242a3dbd722f3c6632",
                 tune="05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d")
ARMS = ("wide","innovation","held","held_channel","fixed","fixed_channel","untrim","untrim_channel")
ORDER = ("upper-left","upper-right","lower-left","lower-right")
SEED,DRAWS = 20261228,10000


def prior():
    assert digest(OLD/"summary.json")==N4
    s = json.loads((OLD/"summary.json").read_bytes())
    assert digest(OLD/"lock.json")==s["lock"]
    assert all(digest(OLD/k)==v for k,v in s["outputs"].items())
    source = {**s["source"],**json.loads((OLD/"lock.json").read_bytes())["source"]}
    assert all(digest(Path(__file__).with_name(k+".py"))==v for k,v in source.items())
    return ma.verified(OLD)


def identity(parts):
    rows = sum(parts.values(),[])
    for k in ("group_id","object_id","view_id","image_sha256"):
        assert len({r[k] for r in rows})==len(rows),k
    for k,t in (("group_id","support_group_ids"),("view_id","support_view_ids"),("image_sha256","support_sha256s")):
        assert {r[k] for r in rows}.isdisjoint(j for r in rows for j in r[t])
    refs = {}
    sizes = {}
    for name,subset in parts.items():
        for r in subset:
            assert r["role"]==r["support_role"]=="train"
            key = r["category"],r["camera"]
            ref = tuple(r[f][0] for f in ("support_view_ids","support_group_ids","support_sha256s"))
            assert refs.setdefault(key,ref)==ref
        sizes[name] = len({r["support_view_ids"][0] for r in subset})
    return sizes,len(refs),len({ref[1] for ref in refs.values()})


def samples():
    parts = {}
    for k,h in MANIFESTS.items():
        f = ROOT/"manifests"/(k+".jsonl")
        assert digest(f)==h
        parts[k] = load_rows(f)
    assert list(map(len,parts.values()))==[768,768,384]
    assert identity(parts)==({"route":120,"warm":120,"tune":116},120,24)
    return parts["warm"]+parts["tune"]


def bases(center,risk,target):
    outside = torch.where(~target)[0]
    keep = outside[risk[outside].argsort(stable=True)[:144]]
    fixed = outside.reshape(-1,4)[:,:3].reshape(-1)
    return dict(held=center[keep],fixed=center[fixed],untrim=center[outside])


@torch.no_grad()
def predict(pair):
    q,r = md._input(pair)
    cosine,ref = (q@r.T).max(1)
    residual = (q-r[ref]).reshape(256,4,-1)
    gap = (1-cosine).reshape(256,4)
    center = residual.mean(1)
    risk = gap.amax(1)
    maps = {k:torch.empty_like(risk) for k in ARMS}
    maps["wide"],maps["innovation"] = risk,md.innovation_evidence(pair)[1]
    reg = []
    quadrant = md.quadrants(q.device)
    for i in range(4):
        test = quadrant==i
        x = residual[test].flatten(0,1)
        for name,b in bases(center,risk,test).items():
            lam = md.ridge(b)
            reg.append(float(lam))
            for k,mat in ((name,b),(name+"_channel",b.roll(b.shape[1]//2,-1))):
                dec = md.discount(x,mat,lam).reshape(-1,4)
                maps[k][test] = (gap[test]-dec).clamp_min(0).amax(1)
    assert all(torch.isfinite(v).all() and v.shape==(256,) for v in maps.values())
    return maps,reg


def plan():
    note = Path(__file__).resolve().parents[1]/"records/DRIFT-REPLICATION.md"
    content = note.read_bytes().split("\n## 复核结果".encode())[0]
    assert sha256(content).hexdigest()==PLAN
    return content


def extract(out):
    freeze = plan()
    prior()
    rows = samples()
    start = time.monotonic()
    refs = lru_cache(maxsize=120)(load)
    (out/"plan.md").write_bytes(freeze)
    code = digest(Path(__file__))
    with (out/"maps.jsonl").open("x") as f:
        for i,row in enumerate(rows):
            q,qid,qsha = load(row["view_id"],row["image_sha256"])
            r,rid,rsha = refs(row["support_view_ids"][0],row["support_sha256s"][0])
            pair = Routes(q,[r])
            maps,lam = predict(pair)
            if i%64==0:
                bench,_ = md.estimate(pair)
                assert torch.equal(maps["wide"],spatial_evidence(pair,"wide")[1])
                assert all(torch.equal(maps[k],bench["channel" if k=="held_channel" else k])
                           for k in ("wide","innovation","held","held_channel","untrim"))
                print(i,round(time.monotonic()-start,1),flush=True)
            entry = dict(group=row["group_id"],view=row["view_id"],query=qid,qsha=qsha,ref=rid,rsha=rsha,
                         ridge=lam,maps={k:v.tolist() for k,v in maps.items()})
            print(json.dumps(entry,allow_nan=False,separators=(",",":")),file=f)
    assert refs.cache_info().currsize==120 and digest(Path(__file__))==code
    spec = dict(plan=PLAN,maps=digest(out/"maps.jsonl"),code=code,prior=N4,panels=MANIFESTS,
                torch=str(torch.__version__),count=len(rows),seconds=time.monotonic()-start)
    with (out/"lock.json").open("x") as f:
        print(json.dumps(spec),file=f)
    print("locked",digest(out/"lock.json"),spec["seconds"],flush=True)


def verified(out):
    lock = json.loads((out/"lock.json").read_bytes())
    assert lock["maps"]==digest(out/"maps.jsonl") and lock["plan"]==digest(out/"plan.md")==PLAN
    assert lock["prior"]==N4 and lock["code"]==digest(Path(__file__)) and lock["panels"]==MANIFESTS
    assert lock["count"]==1152 and lock["torch"]==str(torch.__version__)
    rows = samples()
    keys,refs = set(),{}
    maps = {k:[] for k in ARMS}
    from .host import freeze_key
    with (out/"maps.jsonl").open() as f:
        for row,line in zip(rows,f,strict=True):
            item = json.loads(line)
            assert (item["group"],item["view"])==(row["group_id"],row["view_id"])
            assert list(item["maps"])==list(ARMS) and len(item["ridge"])==12
            assert np.isfinite(item["ridge"]).all() and min(item["ridge"])>0
            for tag,sha,vid,h in (("query","qsha",row["view_id"],row["image_sha256"]),
                    ("ref","rsha",row["support_view_ids"][0],row["support_sha256s"][0])):
                key = sha256(json.dumps(freeze_key(448,vid,h,(16,)),sort_keys=True).encode()).hexdigest()
                assert item[tag]==key and len(bytes.fromhex(item[sha]))==32
                if tag=="query":
                    keys.add(key)
                else:
                    assert refs.setdefault(key,item[sha])==item[sha]
            for k in maps:
                maps[k].append(item["maps"][k])
    assert len(keys)==1152 and len(refs)==120 and keys.isdisjoint(refs)
    data = {k:np.asarray(v) for k,v in maps.items()}
    assert all(v.shape==(1152,256) and np.isfinite(v).all() for v in data.values())
    return rows,data

def measure(rows,maps,masks,panel,tables):
    product = np.asarray([r["category"] for r in rows])
    camera = np.asarray([r["camera"] for r in rows])
    products,ids = np.unique(product,return_inverse=True)
    assert len(products)==24
    weights = np.random.default_rng(SEED).multinomial(24,[1/24]*24,size=DRAWS)
    weights = np.vstack([np.ones(24,dtype=int),weights])
    state = np.array([r["visibility"] for r in rows])
    p = state=="visible"
    area = np.array([r["mask_pixels"] for r in rows])
    tiny = p&(area*400<1024**2)
    assert np.array_equal(area>0,p) and np.allclose(masks.sum(1),p.astype(float))
    truth = np.array([ORDER.index(r["loc"]) if ok else -1 for r,ok in zip(rows,p)])
    stats,denom,values = {},{},{}
    for name,m in maps.items():
        order = np.argsort(-m,kind="stable",axis=1)
        loc,conf = ma.fields(m)
        mass = np.take_along_axis(masks,order[:,:16],1).sum(1)
        hit = loc==truth
        data = stats[name] = {}
        for subset in ("normal","invisible"):
            group = ma.compare_groups(p,state==subset,product,camera,conf["top"])
            for (cat,cam),v in group.items():
                tables["groups"].append(dict(panel=panel,arm=name,subset=subset,product=cat,camera=cam,**v))
            pi = np.searchsorted(products,[c for c,_ in group])
            data[subset] = ma.estimate([g["auc"] for g in group.values()],pi,weights)
            denom[subset] = len(group),sum(g["pairs"] for g in group.values()),len(set(pi))
        data["primary"] = (data["normal"]+data["invisible"])/2
        denom["primary"] = tuple(denom["normal"][i]+denom["invisible"][i] for i in (0,1))+(24,)
        for key,v,keep in (("k16_tiny",mass,tiny),("k16_all",mass,p),("touch_tiny",mass>0,tiny),
                           ("loc_all",hit,p),("loc_tiny",hit,tiny)):
            data[key] = ma.estimate(v[keep],ids[keep],weights)
            denom[key] = int(keep.sum()),0,len(set(ids[keep]))
            values[name,key] = v[keep]
        if panel=="pooled":
            for i,row in enumerate(rows):
                tables["pieces"].append(dict(arm=name,group=row["group_id"],panel="warm" if i<768 else "tune",
                    product=product[i],camera=camera[i],state=state[i],tiny=tiny[i],margin=conf["top"][i],
                    selected=" ".join(map(str,order[i,:16])),loc=ORDER[loc[i]],truth=row["loc"],
                    coverage=mass[i] if p[i] else None))
    comparisons = [("untrim",k) for k in maps if k!="untrim"]
    comparisons += [(k,v) for k,v in (("fixed","held"),("fixed","fixed_channel"),("held","held_channel"))
                    if k in maps and v in maps]
    for name,base in comparisons:
        for k,(n,pairs,prod) in denom.items():
            before,after = stats[base][k],stats[name][k]
            delta = after-before
            lo,hi = np.percentile(delta[1:],[2.5,97.5])
            up = down = None
            if (name,k) in values:
                a,b = values[base,k],values[name,k]
                up,down = int((b>a+1e-12).sum()),int((a>b+1e-12).sum())
            tables["effects"].append(dict(panel=panel,arm=name,base=base,metric=k,n=n,pairs=pairs,
                products=prod,value=after[0],baseline=before[0],delta=delta[0],lo=lo,hi=hi,up=up,down=down))
    return stats


def masks(rows):
    return np.stack([ma._mask(r) if r["visibility"]=="visible" else np.zeros(256) for r in rows])


def rule(stats):
    def difference(base,key):
        return float(stats["untrim"][key][0]-stats[base][key][0])
    return dict(coverage=difference("wide","k16_tiny")>=.02,
                matched_direction=difference("untrim_channel","k16_tiny")>0,
                ranking=difference("wide","primary")>=-.005,
                local=difference("innovation","k16_tiny")>0)


def score(out):
    rows,maps = verified(out)
    base_rows,old = prior()
    mask = masks(rows)
    tables = {k:[] for k in ("effects","groups","pieces")}
    gates = {}
    for panel,idx in (("pooled",slice(None)),("warm",slice(768)),("tune",slice(768,None))):
        data = measure(rows[idx],{k:v[idx] for k,v in maps.items()},mask[idx],panel,tables)
        gates[panel] = rule(data)
    # N4 verification uses the original 768 pieces only and never enters the N5 estimand.
    prior_tables = {k:[] for k in tables}
    prev = measure(base_rows,old,masks(base_rows),"route",prior_tables)
    with (OLD/"effects.csv").open() as stream:
        for r in csv.DictReader(stream):
            k = r["metric"]
            if k in prev["held"]:
                arm = prev[r["base"]][k]
                diff = prev["held"][k]-arm
                np.testing.assert_allclose([arm[0],diff[0],*np.percentile(diff[1:],[2.5,97.5])],
                      [float(r[t]) for t in ("base_value","delta","lo","hi")],rtol=0,atol=1e-12)
    tables["n4_effects"] = prior_tables["effects"]
    meta = dict(plan=PLAN,code=digest(Path(__file__)),args=sys.argv,seed=SEED,draws=DRAWS,
                prior=N4,lock=digest(out/"lock.json"),gates=gates)
    save(out,tables,meta)
    print(out,digest(out/"summary.json"),gates,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--replay",type=Path)
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("checks required")
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<=set(range(16,20))
    assert os.environ["TMPDIR"]==str(ROOT/"tmp")
    out = args.out
    prefix = "drift-replication-"
    assert out.resolve().parent==ROOT/"scores" and out.name==prefix+str(uuid.UUID(out.name.removeprefix(prefix)))
    out.mkdir(exist_ok=False)
    if args.replay is None:
        extract(out)
    else:
        source = args.replay
        assert source.resolve().parent==ROOT/"scores" and source.name.startswith(prefix)
        verified(source)
        for file in ("maps.jsonl","lock.json","plan.md"):
            (out/file).write_bytes((source/file).read_bytes())
    score(out)


if __name__=="__main__":
    main()
