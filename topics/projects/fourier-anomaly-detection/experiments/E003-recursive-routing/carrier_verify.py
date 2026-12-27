"""R110 / R111 independent audit of layouts, carriers, intervened tensors and LM scores."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import math
import re

from control import R, get, digest, sha
from mosaic_verify import LEVELS
from runio import rows, product, grouped, sha_tensor

MODES={"D{i}R":"R","D{i}M":"M","T{i}L":"L","T{i}H":"H","T{i}":"gate"}
ARMS=["c110_"+key.format(i=j) for j in (0,1) for key in MODES]
SCOPES=(("R","all"),("M","all"),("F","all"),("R","exclusive"),("M","exclusive"))
ALL=list(range(576))
STUDIES={"R110":ARMS,"R111":["offline_111"]}
INFO=("yes","no","score","position_hash","active_sha")
# Engineering rejection threshold for independently blocked FP32 cosine
# distances vs certified LOO, or FP64 reconstruction. Not a roundoff theorem.
DIST_ATOL=64*2.**-23
PROBES=(0,23,24,275,300,551,552,575)


def sample_names(study,level):
    assert study in STUDIES
    return ["A"] if study=="R111" and level=="complete" else LEVELS[level]


def validate(cfg):
    from launch import FROZEN
    study,level=cfg["round"],cfg["level"]
    assert cfg["stage"]=="carrier" and cfg["arms"]==STUDIES[study]
    assert cfg["samples"]==sample_names(study,level) and cfg["audit"]==(level!="complete")
    assert cfg["k"]==(192 if study=="R110" else 0) and cfg["size"]==672
    assert cfg["reference_run"]==get(FROZEN/"R01.json")["run_id"]
    assert not cfg["write_cache"] and cfg["cache_run"]==(cfg["reference_run"] if level=="complete" else None)
    assert not cfg.get("reuse_index") and cfg["max_workers"]<=(6 if level=="smoke" else 8)
    assert len(cfg["cpu_parents"])==1 and {cfg["ranks"],"manifests/support.jsonl"}<=set(cfg["assets"])
    assert {"carrier_source.py","carrier_verify.py","stage_carrier.py","test_carrier.py",
            "worker.py","study.py","partition_verify.py","directed_verify.py","swap_matched.py",
            "test_swap_matched.py","budget_source.py"}<=set(cfg["code"])
    prior=cfg["repeat_parent"]
    assert (prior is None)==(level=="smoke")
    assert cfg["requires"]==["R01","R69"]+([prior] if prior else [])
    parent=get(FROZEN/"R69.json")["config"]
    assert all(cfg[k]==parent[k] for k in ("tf32","backend","dtype","size","model","readout"))
    if prior:
        prev=get(FROZEN/(prior+".json"))["config"]
        assert prev["stage"]=="carrier" and prev["round"]==study and prev["ranks"]==cfg["ranks"]
        assert prev["level"]==("smoke" if level=="regression" else "regression")


def selection(ids):
    assert len(ids)==len(set(ids))==192 and all(type(i) is int and 0<=i<576 for i in ids)


def load_layouts(cfg,ids):
    from verify_run import readlines
    from study import path_for
    key=cfg["cpu_parents"][0]
    path=path_for(key,"out/layouts.jsonl")
    assert str(path.relative_to(R))==cfg["ranks"] and cfg["ranks"] in cfg["assets"]
    ids=set(ids)
    result={}
    for row in readlines(path):
        sid=row["id"]
        if sid in ids:
            assert sid not in result and row["branch"] in ("L","H")
            assert set(row)=={"id","sha256","role","branch","R","M"}
            for a in ("R","M"):
                selection(row[a])
                assert sorted(row[a])==row[a]
            result[sid]=row
    assert result.keys()==ids
    return result


def valid_hash(x):
    return re.fullmatch("[0-9a-f]{64}",x)


def probe_distances(y,keep):
    """FP64 raw-row cosine reference on eight predeclared rows, all n-1 images."""
    import numpy as np
    def unit(x):
        values=x.float().numpy().astype(np.float64)
        norm=np.sqrt(np.einsum("ij,ij->i",values,values))
        values/=np.maximum(norm[:,None],1e-8)
        return values
    q=unit(y[list(PROBES)])
    dots=np.concatenate([np.einsum("ik,jk->ij",q,unit(b),optimize=False)
                         for b in keep.split(512)],axis=1)
    return 1.-np.clip(dots,-1.,1.)


def check_neighbors(proof,n,certified,dist):
    """Validate local positions and sorted costs, allowing ties across precisions."""
    import numpy as np
    import torch
    i=proof["index"]
    assert n in (12,32) and i in (0,n-1)
    w=proof["witness"]
    a=np.asarray(w["a"],np.float32)
    nn=np.asarray(w["nn"])
    assert a.shape==(576,) and np.array_equal(a,w["a"]) and ((0<=a)&(a<=2)).all()
    assert nn.shape==(576,10) and nn.dtype==np.int64
    assert nn.min()>=0 and nn.max()<(n-1)*576 and (np.diff(np.sort(nn,axis=1),axis=1)>0).all()
    assert sha_tensor(torch.from_numpy(a))==proof["distance_sha"]
    assert sha_tensor(torch.from_numpy(nn))==proof["nn_sha"]
    for k in ("gram_sha","residual_sha"):
        assert valid_hash(w[k]) and proof[k]==w[k]
    assert type(w["fallback"]) is int and 0<=w["fallback"]<=576
    # The caller hashes the entire physical lookup against this support slice.
    original=nn+(nn>=576*i)*576
    assert np.all(original//576!=i) and original.max()<576*n
    assert certified.shape==(576,) and certified.dtype==np.float32
    assert ((0<=certified)&(certified<=2)).all()
    err=np.abs(a.astype(np.float64)-certified)
    assert err.max()<=DIST_ATOL,("certified LOO distance drift",i,err.max())
    assert dist.shape==(len(PROBES),(n-1)*576) and dist.dtype==np.float64
    assert ((0<=dist)&(dist<=2)).all()
    chosen=nn[list(PROBES)]
    order=np.argsort(dist,axis=1,kind="stable")[:,:10]
    ranked=np.take_along_axis(dist,order,axis=1)
    got=np.take_along_axis(dist,chosen,axis=1)
    first=np.abs(a[list(PROBES)]-ranked[:,0])
    gap=np.abs(got-ranked)
    # Different IDs are permissible only at indistinguishable rank costs.
    assert first.max()<=DIST_ATOL and gap.max()<=DIST_ATOL,("probe drift",i,first.max(),gap.max())
    return dict(index=i,loo_rows=len(a),loo_changed=int(np.count_nonzero(err)),
                loo_max=float(err.max()),loo_mean=float(err.mean()),fallback=w["fallback"],
                probe_slots=chosen.size,probe_first_max=float(first.max()),
                probe_rank_max=float(gap.max()),probe_id_changes=int((chosen!=order).sum()),
                probe_first_changes=int((chosen[:,0]!=order[:,0]).sum()),
                original_nn_sha=sha_tensor(torch.from_numpy(original)),witness_sha=digest(w),
                proof_sha=digest({k:x for k,x in proof.items() if k!="witness"}))


def donor_inputs(name,records,support,study,checks,witnesses):
    from safetensors import safe_open
    import torch
    folder=R/"bank"/name
    receipt=get(folder/"verified.json")
    refs=receipt["refs"]
    n=len(refs)
    assert receipt["product"]==name and n==len(support) and n in (12,32)
    assert [r["id"] for r in refs]==[r["id"] for r in support]
    assert support[0]["group_id"]!=support[-1]["group_id"] and len(records)==2
    if study=="R110":
        import numpy as np
        path=folder/"normal.npy"
        assert sha(path)==get(R/"bank/certified.json")["products"][name]
        normal=np.load(path,allow_pickle=False)
        assert normal.shape==(n,4,576)
    result=[]
    with safe_open(folder/"bank.safetensors",framework="pt",device="cpu") as bank:
        raw=bank.get_slice("merger")
        assert raw.get_shape()==[n*576,3584]
        for j,(i,proof) in enumerate(zip((0,n-1),records,strict=True)):
            ref=refs[i]
            assert support[i]["role"]=="support" and not support[i]["label"]
            assert proof["uid_hash"]==digest(ref["id"]) and ref["image"]==support[i]["sha256"]
            assert proof["source_sha"]==receipt["files"]["bank.safetensors"]["sha"] and proof["index"]==i
            y=raw[576*i:576*(i+1)].clone()
            assert y.dtype==torch.bfloat16 and y.shape==(576,3584)
            assert sha_tensor(y)==proof["visual_sha"]==ref["visual_hash"]
            result.append(y)
            if study=="R110":
                assert proof["lookup_rows"]==576*(n-1) and set(proof["templates"])=={"L","H"}
                assert valid_hash(proof["nn_sha"]) and valid_hash(proof["distance_sha"])
                keep=raw[576:] if i==0 else raw[:576*(n-1)]
                assert sha_tensor(keep)==proof["lookup_sha"]
                for order in proof["templates"].values():
                    selection(order)
                checks.append(check_neighbors(dict(proof,witness=witnesses[j]),n,normal[i,0],
                                               probe_distances(y,keep)))
            else:
                assert proof["templates"]=={} and "witness" not in proof
    return result


def comparable(obj):
    if isinstance(obj,list):
        return [comparable(v) for v in obj]
    if isinstance(obj,dict):
        return {k:comparable(v) for k,v in obj.items() if k not in ("check","readout_arm","primary")}
    return obj


class Reads:
    """Rebuild the active tensors independently of the GPU deduplication map."""
    def __init__(self,audit,pos,qpos):
        self.audit=audit
        self.pos,self.qpos=pos,qpos
        self.seen={}
        self.calls=self.checked=0

    def check(self,r,sel,name,tensor,original=None):
        from directed_verify import location
        assert all(math.isfinite(r[k]) for k in ("yes","no","score"))
        assert r["score"]==r["yes"]-r["no"] and max(r["yes"],r["no"])<=0
        assert valid_hash(r["active_sha"]) and location(self.pos,self.qpos,sel)==r["position_hash"]
        if tensor is not None:
            assert sha_tensor(tensor[sel])==r["active_sha"]
            self.checked+=1
        if original is not None:
            assert all(r[k]==original[k] for k in INFO[:-1])
        key=tuple(sel),r["active_sha"]
        if self.audit or key not in self.seen:
            self.calls+=1
            assert r["readout_arm"]==name
        value=tuple(r[k] for k in INFO)
        first,answer=self.seen.setdefault(key,(name,value))
        assert answer==value and (self.audit or r["readout_arm"]==first)


def check_transfer(records,s,g,rec,q,carriers,proof,replay,reading):
    from worker import mask_evidence
    from carrier_source import NAMES
    assert [r["arm"] for r in records]==ARMS
    if reading.audit:
        assert set(records[0]["check"])=={"R","M"}
        for a in ("R","M"):
            reading.check(records[0]["check"][a],g[a],"orig_"+a,q,replay[NAMES[a]])
    for z,r in enumerate(records):
        j=z//5
        spec,setting=list(MODES.items())[z%5]
        assert r["arm"]=="c110_"+spec.format(i=j)
        assert r["donor"]==j and r["source"]==setting and r["gate"]==g["branch"]
        assert r["original"]==rec["signature"]["visual_hash"] and r["k"]==192
        if not reading.audit or z:
            assert r["check"] is None
        if setting in ("R","M"):
            x,sel,side=carriers[j],g[setting],setting
            sig=dict(rec["signature"],visual_hash=proof[j]["visual_sha"])
        else:
            side=g["branch"] if setting=="gate" else setting
            x,sel,sig=q,sorted(proof[j]["templates"][side]),rec["signature"]
        assert r["selected"]==sel and r["branch"]==side and r["active_source"]==sig["visual_hash"]
        assert all(r[k]==v for k,v in sig.items())
        assert all(r[k]==v for k,v in mask_evidence(s,sel).items())
        reading.check(r,sel,r["arm"],x)


def check_swap(r,s,g,rec,q,carriers,replay,reading):
    import swap_matched
    from carrier_source import NAMES
    assert r["branch"]==g["branch"] and set(r["base"])==set(NAMES)
    assert all(r[k]==v for k,v in rec["signature"].items())
    grid=dict(R=g["R"],M=g["M"],F=ALL)
    for a,sel in grid.items():
        reading.check(r["base"][a],sel,a,q,replay[NAMES[a]])
    assert len(r["swap"])==(10 if s["label"] else 0)
    if s["label"]:
        assert s["role"]=="A" and s["target"][0]
        query=q.float().numpy()
        for j,y in enumerate(carriers):
            cost=swap_matched.cost(query,y.float().numpy())
            for k,(a,t) in enumerate(SCOPES):
                pair=r["swap"][j*5+k]
                assert (pair["donor"],pair["arm"],pair["scope"])==(j,a,t)
                sel=grid[a]
                ids=None if t=="all" else set(sel).difference(grid[{"R":"M","M":"R"}[a]])
                want=swap_matched.choose_cost(cost,sel,s["target"][0],exclusive=ids)
                assert all(pair[key]==v for key,v in want.items())
                for method in ("treated","control"):
                    ans=pair[method+"_evidence"]
                    if want["status"]!="ok":
                        assert pair[method+"_score"] is ans is None
                        continue
                    cells=want[method]
                    assert len(cells)==want["hit_n"]>0 and set(cells)<=set(sel)
                    assert len(set(cells)&set(s["target"][0]))==(len(cells) if method=="treated" else 0)
                    x=q.clone()
                    x[cells]=y[cells]
                    assert pair[method+"_score"]==ans["score"]
                    reading.check(ans,sel,f"{j}/{a}/{t}/{method}",x)
    assert r["primary"]==reading.calls


def check(root,f):
    from partition_verify import load_prompt
    from study import select_paths
    from carrier_source import originals,NAMES
    from verify_run import readlines
    from worker import get_cache
    cfg=f["config"]
    validate(cfg)
    study,audit=cfg["round"],cfg["audit"]
    data=rows(cfg["samples"])
    layouts=load_layouts(cfg,[s["id"] for s in data])
    support=grouped(rows(["support"]))
    cache=get_cache(cfg["reference_run"])
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    prior={}
    old={}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for r in readlines(path):
                key=r["id"],r.get("arm")
                assert key not in prior
                prior[key]=r
            extra=Path(path).parent/"donors.jsonl"
            assert sha(extra)==get(extra.parent/"done.json")["files"][str(extra)]["sha256"]
            for row in readlines(extra):
                assert old.setdefault(row["product"],row["donors"])==row["donors"]
    original=originals(data)
    width=len(cfg["arms"])
    meta,donors={},{}
    checks,shard_hashes={},[]
    tested=set()
    primary=checked=images=count=repeated=0
    statuses=Counter()
    for i,path in enumerate(files):
        subset=sorted(data[i::len(files)],key=product)
        done=get(path.parent/"done.json")
        other=path.parent/"donors.jsonl"
        assert set(done["files"])=={str(path),str(other)}
        assert done["audit"]==audit and done["study"]==study and done["images"]==len(subset)
        assert done["rows"]==len(subset)*width and done["id_hash"]==digest([s["id"] for s in subset])
        order,owners=[],[]
        for row in readlines(other):
            key,proof=row["product"],row["donors"]
            order.append(key)
            assert all("witness" not in p for p in proof)
            cross=study=="R110" and key not in meta
            assert len(row["witnesses"])==(2 if cross else 0)
            if cross:
                owners.append(key)
            if key not in meta:
                checks[key]=[]
                donors[key]=donor_inputs(key,proof,support[key],study,checks[key],row["witnesses"])
                meta[key]=proof
            assert meta[key]==proof==old.get(key,proof)
        assert order==list(grouped(subset))
        shard_hashes.append(dict(shard=i,products=len(order),cross_checked=owners,sha256=sha(other),
                                 common_sha=digest({key:meta[key] for key in order})))
        stream=readlines(path)
        calls=0
        for s in subset:
            sid,name=s["id"],product(s)
            g=layouts.pop(sid)
            assert g["branch"]==original[sid][NAMES["R"]]["branch"]
            assert all(g[a]==original[sid][NAMES[a]]["selected"] for a in ("R","M"))
            rec=cache[sid]
            assert s["sha256"]==rec["image"]==g["sha256"] and s["role"]==g["role"]
            cell=i,name,s["role"]
            q,pos,qpos=load_prompt(sid,rec)
            assert pos.shape==(3,1,613) and qpos.shape==(576,)
            tested.add(cell)
            images+=1
            reading=Reads(audit,pos,qpos)
            records=[next(stream) for _ in range(width)]
            for r in records:
                assert all(r[k]==s[k] for k in ("id","sha256","role"))
                key=sid,r.get("arm")
                if key in prior:
                    assert comparable(prior.pop(key))==comparable(r)
                    repeated+=1
            if study=="R110":
                check_transfer(records,s,g,rec,q,donors[name],meta[name],original.pop(sid,None),reading)
            else:
                check_swap(records[0],s,g,rec,q,donors[name],original.pop(sid),reading)
                statuses.update(v["status"] for v in records[0]["swap"])
            calls+=reading.calls
            checked+=reading.checked
            count+=len(records)
        assert next(stream,None) is None and calls==done["primary_forwards"]
        primary+=calls
    assert not layouts and not original and not prior and set(old)<=set(meta)
    assert repeated==width*dict(smoke=0,regression=6,complete=72)[cfg["level"]]
    assert len(meta)==len(grouped(data)) and (audit or len(meta)==27)
    extra={}
    if study=="R110":
        assert all(len(row)==2 for row in checks.values())
        extra=dict(donor_checks=checks,donor_atol=DIST_ATOL,donor_probes=list(PROBES))
    return dict(images=len(data),predictions=count,primary_forwards=primary,repeated=repeated,
                cpu_images=images,active_checked=checked,support_pairs=len(meta),grids=len(tested),
                donor_hash=digest(meta),donor_shards=shard_hashes,swap_status=dict(statuses),**extra)
