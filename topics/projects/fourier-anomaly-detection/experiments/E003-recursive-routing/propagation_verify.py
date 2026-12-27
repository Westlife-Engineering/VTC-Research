"""CPU verification of the RGB intervention, fixed layouts and readout identities."""
from __future__ import annotations

import base64
from collections import Counter
from pathlib import Path

from control import get, sha, digest
from carrier_verify import ALL, Reads, comparable, load_layouts, donor_inputs, valid_hash
from runio import rows, product, grouped, rgb, sha_tensor

ORDER=("R","M","F")
SIDES=("treated","control")
MODES=("local","far","both","common")
COUNTS=[2304]*34+[576]


def validate(cfg):
    from launch import FROZEN
    assert cfg["round"]=="R114" and cfg["stage"]=="propagation"
    assert cfg["arms"]==["offline_114"] and cfg["k"]==0 and cfg["size"]==672
    level=cfg["level"]
    assert level in ("smoke","regression","complete")
    assert cfg["samples"]==["A" if level=="complete" else level]
    assert cfg["audit"]==(level!="complete") and cfg["max_workers"]<=(6 if level=="smoke" else 8)
    assert not cfg.get("cache_run") and not cfg.get("write_cache") and not cfg.get("reuse_index")
    assert cfg["reference_run"]==get(FROZEN/"R01.json")["run_id"]
    assert len(cfg["cpu_parents"])==1 and {cfg["ranks"],"manifests/support.jsonl"}<=set(cfg["assets"])
    assert {"propagation_worker.py","propagation_input.py","propagation_verify.py","stage_propagation.py",
            "test_propagation_input.py","test_propagation_verify.py","carrier_worker.py","carrier_verify.py",
            "carrier_source.py","swap_matched.py","partition_verify.py","directed_verify.py","worker.py",
            "study.py"}<=set(cfg["code"])
    prev=cfg["repeat_parent"]
    assert (prev is None)==(level=="smoke")
    assert cfg["requires"]==["R01","R69"]+([prev] if prev else [])
    parent=get(FROZEN/"R69.json")["config"]
    assert all(cfg[k]==parent[k] for k in ("tf32","backend","dtype","size","model","readout"))
    if prev:
        other=get(FROZEN/(prev+".json"))["config"]
        assert other["level"]==("smoke" if level=="regression" else "regression")
        assert other["stage"]=="propagation" and other["ranks"]==cfg["ranks"]


def tower(t,visual=None):
    assert t["physical"]==COUNTS
    assert valid_hash(t["pixels_sha"]) and valid_hash(t["visual_sha"])
    if visual is not None:
        assert visual==t["visual_sha"]


def cpu_pixels(processor,s):
    import torch
    from PIL import Image
    with rgb(s) as source:
        im=source.resize((672,672),Image.Resampling.BICUBIC)
    out=processor(images=[im],videos=None,return_tensors="pt")
    assert out["image_grid_thw"].tolist()==[[1,48,48]]
    px=out["pixel_values"]
    assert px.device.type=="cpu" and px.dtype==torch.float32 and px.shape==(2304,1176)
    return px.to(torch.bfloat16).reshape(576,4,1176)


def accepted_pair(w,rr,mm,target):
    """Check hierarchy and conservation independently of the solver."""
    from collections import defaultdict
    bucket=defaultdict(set)
    for i in range(576):
        bucket[(i in rr,i in mm)].add(i)
    assert w["treated"]==sorted(target) and target and len(w["strata"])==4
    feasible=all(len(t)>=2*len(t&target) for t in bucket.values())
    assert w["status"]==("ok" if feasible else "insufficient_controls")
    if not feasible:
        assert not w["pairs"] and not w["control"]
        assert all(w[k] is None for k in ("control_sq","max_gap","mismatch_sq"))
        return False
    ctrl=set(w["control"])
    assert len(ctrl)==len(target) and sorted(ctrl)==w["control"] and not (ctrl&target)
    assert all(len(t&ctrl)==len(t&target) for t in bucket.values())
    assert sorted(i for i,j in w["pairs"])==sorted(target)
    assert sorted(j for i,j in w["pairs"])==sorted(ctrl)
    assert all((i in rr)==(j in rr) and (i in mm)==(j in mm) for i,j in w["pairs"])
    return True


def local_tensor(t,cells,q):
    import torch
    raw=base64.b64decode(t["local_b64"],validate=True)
    assert len(raw)==len(cells)*q.shape[1]*2 and cells
    z=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(len(cells),q.shape[1])
    assert sha_tensor(z)==t["local_sha"] and torch.isfinite(z).all()
    assert set(i for i in t["changed"] if i in set(cells))=={
        i for i,v in zip(cells,z,strict=True) if not torch.equal(q[i].view(torch.uint8),v.view(torch.uint8))}
    local=q.clone()
    local[cells]=z
    return local


def verify_swap(w,j,g,target,pixels,donor,q,reading,base):
    import numpy as np
    import torch
    from propagation_input import choose_cost
    assert w["donor"]==j
    v=np.asarray(w["cost_sq"],dtype=np.float64)
    # Independently widen exact BF16 pixel values. FP64 accumulation is
    # compared across different summation orders before replaying the matcher.
    diff=(pixels.double()-donor.double()).reshape(576,-1)
    actual=torch.sum(diff.square(),dim=1).numpy()
    assert v.shape==(576,) and np.allclose(v,actual,rtol=1.e-12,atol=1.e-12)
    want=choose_cost(v,g["R"],g["M"],sorted(target))
    assert all(w[k]==x for k,x in want.items())
    if not accepted_pair(w,set(g["R"]),set(g["M"]),target):
        assert all(w[k+ext] is None for k in SIDES for ext in ("_scores","_tower"))
        assert w["drop"] is None
        return False
    union=set(w["treated"])|set(w["control"])
    assert len(union)==2*len(w["treated"])
    assert set(w["drop"])==set(ORDER)
    retained={}
    for a in ORDER:
        sel=ALL if a=="F" else g[a]
        ids=retained[a]=sorted(set(sel)-union)
        d=w["drop"][a]
        assert set(d)=={"k","base",*SIDES} and d["k"]==len(ids)
        if not ids:
            assert all(d[h] is None for h in ("base",*SIDES))
        else:
            reading.check(d["base"],ids,f"{j}/drop/{a}/base",q)
            assert (base[a]["position_hash"]==d["base"]["position_hash"])==(ids==sel)
    for side in SIDES:
        cells=w[side]
        t=w[side+"_tower"]
        tower(t)
        x=pixels.clone()
        x[cells]=donor[cells]
        assert sha_tensor(x)==t["pixels_sha"]
        changed=set(t["changed"])
        assert sorted(changed)==t["changed"] and changed<=set(ALL)
        local=local_tensor(t,cells,q)
        assert (sha_tensor(q)==t["visual_sha"])==(not changed)
        outputs=w[side+"_scores"]
        assert set(outputs)==set(ORDER)
        for a in ORDER:
            sel=ALL if a=="F" else g[a]
            ans=outputs[a]
            assert set(ans)==set(MODES)
            if a=="F":
                assert ans["both"]["active_sha"]==t["visual_sha"]
            active=set(sel)&changed
            used=set(cells)
            moves={"local":active&used,"far":active-used,"both":active,"common":active-union}
            for mode in MODES:
                ref=local if mode=="local" else None
                reading.check(ans[mode],sel,f"{j}/{side}/{a}/{mode}",ref)
                assert (ans[mode]["active_sha"]!=base[a]["active_sha"])==bool(moves[mode])
                # Each view uses exactly the same two candidate rows at each index.
                # Equal active bytes require identical sets of actually changed rows.
                for other in MODES[:MODES.index(mode)]:
                    assert (ans[mode]["active_sha"]==ans[other]["active_sha"])==(moves[mode]==moves[other])
        for a,ids in retained.items():
            if not ids:
                continue
            d=w["drop"][a]
            v=d[side]
            ref=ALL if a=="F" else g[a]
            reading.check(v,ids,f"{j}/drop/{a}/{side}",None)
            assert v["position_hash"]==d["base"]["position_hash"]
            assert (v["active_sha"]!=d["base"]["active_sha"])==bool(changed & set(ids))
            if ids==ref:
                assert v["active_sha"]==outputs[a]["common"]["active_sha"]
    return True


def repeat(new,old,level,s):
    # Prechecks also exercise larger defects. Those interventions are absent
    # from the complete tiny-only evaluation by construction.
    if level=="complete" and not s["tiny"]:
        old=dict(old,swaps=[])
    assert comparable(new)==comparable(old)


def check(root,f):
    from transformers import Qwen2VLImageProcessor
    from ivt.spec import MODEL
    from carrier_source import originals,NAMES
    from partition_verify import load_prompt
    from study import select_paths
    from verify_run import readlines
    from worker import get_cache
    cfg=f["config"]
    validate(cfg)
    audit=cfg["audit"]
    data=rows(cfg["samples"])
    assert all(s["role"]=="A" for s in data)
    raw=originals(data)
    layouts=load_layouts(cfg,[s["id"] for s in data])
    support=grouped(rows(["support"]))
    cache=get_cache(cfg["reference_run"])
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    processor=Qwen2VLImageProcessor.from_pretrained(str(MODEL),local_files_only=True)
    prior,old={},{}
    if cfg["repeat_parent"]:
        for filename in select_paths([cfg["repeat_parent"]]):
            for row in readlines(filename):
                assert row["id"] not in prior
                prior[row["id"]]=row
            path=Path(filename).parent/"donors.jsonl"
            assert get(path.parent/"done.json")["files"][str(path)]["sha256"]==sha(path)
            for item in readlines(path):
                assert old.setdefault(item["product"],item)==item
    meta,donors={},{}
    counts=Counter()
    primary=repeated=checked=images=shapes=0
    for i,path in enumerate(files):
        subset=sorted(data[i::len(files)],key=product)
        done=get(path.parent/"done.json")
        other=path.parent/"donors.jsonl"
        assert set(done["files"])=={str(path),str(other)}
        assert done["study"]=="R114" and done["audit"]==audit
        assert done["images"]==done["rows"]==len(subset)
        assert done["id_hash"]==digest([s["id"] for s in subset])
        order=[]
        for item in readlines(other):
            k,proof=item["product"],item["donors"]
            order.append(k)
            if k not in meta:
                donor_inputs(k,proof,support[k],"R111",[],[])
                donors[k]=[]
                for rec,t in zip(proof,(support[k][0],support[k][-1]),strict=True):
                    tower(rec["tower"],rec["visual_sha"])
                    px=cpu_pixels(processor,t)
                    assert sha_tensor(px)==rec["tower"]["pixels_sha"]
                    donors[k].append(px)
                meta[k]=item
            assert old.get(k,item)==item==meta[k]
        assert order==list(grouped(subset))
        stream=readlines(path)
        calls=interventions=0
        for s in subset:
            sid,k=s["id"],product(s)
            observed=next(stream)
            assert observed["arm"]=="offline_114"
            assert all(observed[t]==s[t] for t in ("id","role","sha256"))
            history=raw.pop(sid)
            g=layouts.pop(sid)
            assert g["branch"]==history[NAMES["R"]]["branch"]==observed["branch"]
            assert all(g[a]==history[NAMES[a]]["selected"] for a in ("R","M"))
            rec=cache[sid]
            assert s["sha256"]==rec["image"]==g["sha256"] and s["role"]==g["role"]
            assert all(observed[t]==v for t,v in rec["signature"].items())
            q,pos,qpos=load_prompt(sid,rec)
            reading=Reads(audit,pos,qpos)
            tower(observed["tower"],observed["visual_hash"])
            base=observed["base"]
            assert set(base)==set(ORDER)
            for a in ORDER:
                reading.check(base[a],ALL if a=="F" else g[a],a,q,history[NAMES[a]])
            if sid in prior:
                repeat(observed,prior.pop(sid),cfg["level"],s)
                repeated+=1
            swaps=observed["swaps"]
            apply=bool(s["label"] if audit else s["tiny"])
            assert len(swaps)==(2 if apply else 0)
            if audit or apply:
                px=cpu_pixels(processor,s)
                assert sha_tensor(px)==observed["tower"]["pixels_sha"]
                shapes+=1
            if apply:
                target=set(s["target"][0])
                for j,w in enumerate(swaps):
                    ok=verify_swap(w,j,g,target,px,donors[k][j],q,reading,base)
                    counts[w["status"]]+=1
                    interventions+=2*int(ok)
            assert observed["primary"]==reading.calls
            calls+=reading.calls
            checked+=reading.checked
            images+=1
        assert next(stream,None) is None
        assert calls==done["primary_forwards"] and interventions==done["interventions"]
        primary+=calls
    assert not raw and not layouts and not prior and set(old)<=set(meta)
    assert len(meta)==len(grouped(data)) and (audit or len(meta)==27)
    assert repeated==dict(smoke=0,regression=6,complete=72)[cfg["level"]]
    if not audit:
        assert images==2381 and sum(counts.values())==2*566
    return dict(images=images,predictions=images,primary_forwards=primary,repeated=repeated,
                cpu_images=images,active_checked=checked,support_pairs=len(meta),cpu_pixels=shapes,
                donor_hash=digest(meta),swap_status=dict(counts),interventions=2*counts["ok"])
