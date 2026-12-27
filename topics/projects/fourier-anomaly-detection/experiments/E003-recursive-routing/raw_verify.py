"""Readout diagnostic verification, independent of the GPU projection hook."""
from __future__ import annotations
from collections import Counter
import math
from pathlib import Path
import struct

from control import E, R, digest, get, put, sha
from exact_inputs import Reader
from runio import product, rows
from study import info, path_for
from verify_run import state_for, readlines


INPUTS="logits.jsonl"
STAGES=(["smoke"],["regression"],["A","calibration"])


def reader_for(cfg):
    return Reader(cfg["input_index"], cfg["index_sha"], source_run=cfg["prompt_source"])


def partition(samples,reader,i,n):
    # Balance unique LM evaluations, using only counts. Keep product-local read order.
    assert 0<=i<n<=len(samples)
    load=[0]*n
    split=[[] for _ in range(n)]
    for v in sorted(samples,key=lambda r:(-reader.count(r["id"]),r["id"])):
        index=min(range(n),key=load.__getitem__)
        count=reader.count(v["id"])
        assert count>=1
        load[index]+=count
        split[index].append(v)
    return sorted(split[i],key=lambda r:(product(r),r["id"]))


def validate(cfg):
    stage=STAGES.index(cfg["samples"])
    assert cfg["stage"]=="readout_audit" and cfg["audit"]==(stage!=2) and cfg["k"]==192
    assert not any(cfg.get(k) for k in ("cache_run","write_cache","reuse_index"))
    assert cfg["cpu_parents"]==["D91"] and "R01" in cfg["requires"]
    src,original,where=state_for("R01")
    assert cfg["prompt_source"]==src.name and where["status"]=="verified"
    assert all(original["config"][k]==cfg[k] for k in ("k","size","model","backend","dtype","readout","tf32"))
    assert original["code"]["frontend.py"]==sha(E/"frontend.py")
    assert {"exact_inputs.py","reuse.py","stage_raw.py","raw_verify.py","worker.py","test_raw_logits.py",
            "study.py","frontend.py","route_arms.py"}<=set(cfg["code"])
    p=path_for("D91","out/index.json")
    parent=get(path_for("D91","out/summary.json"))
    assert str(p.relative_to(R))==cfg["input_index"] and sha(p)==parent["index_sha"]==cfg["index_sha"]
    assert {cfg["input_index"],str((p.parent/"inputs.jsonl").relative_to(R))}<=set(cfg["assets"])
    assert parent["arms"]==cfg["arms"] and len(parent["arms"])==28
    assert parent["sha256"]==sha(p.parent/"inputs.jsonl")
    with reader_for(cfg) as reader:
        assert len(reader)==12221 and reader.meta["predictions"]==342188
        assert set(reader.ids)=={r["id"] for r in rows(["A","calibration"])}
    if stage:
        before=cfg["repeat_parent"]
        assert before in cfg["requires"]
        old=state_for(before)[1]["config"]
        assert old["stage"]==cfg["stage"] and old["samples"]==STAGES[stage-1]
        assert old["index_sha"]==cfg["index_sha"] and old["arms"]==cfg["arms"]
    else:
        assert cfg["repeat_parent"] is None


def is_bf16(x):
    if type(x) is not float or not math.isfinite(x):
        return False
    try:
        data=struct.pack(">f",x)
    except OverflowError:
        return False
    return data[-2:]==b"\0\0" and struct.unpack(">f",data)[0]==x


def check_record(x,r,item,arms):
    assert x["id"]==r["id"]==item["id"] and x["role"]==r["role"]==item["role"]
    assert x["sha256"]==r["sha256"]==item["sha256"]
    assert x["signature"]==r["signature"] and x["cache_sha"]==r["cache_sha"]
    seen=set()
    for y,z in zip(x["groups"],r["groups"],strict=True):
        assert y["selection"]==digest(z["selected"]) and len(z["selected"])==192
        assert z["selected"]==sorted(set(z["selected"])) and 0<=z["selected"][0]<=z["selected"][-1]<576
        assert all(y[k]==z[k] for k in ("yes","no","score","position_hash","arms"))
        assert y["score"]==y["yes"]-y["no"] and math.isfinite(y["score"])
        assert all(is_bf16(y[k]) for k in ("raw_yes","raw_no"))
        assert y["raw"]==y["raw_yes"]-y["raw_no"]
        for a in y["arms"]:
            assert a not in seen
            seen.add(a)
    assert set(arms)==seen


def blocks(root):
    files=sorted(root.glob("attempt-001/shard-*/done.json"))
    for path in files:
        data=get(path)
        p=path.parent/INPUTS
        assert list(data["files"])==[str(p)] and data["files"][str(p)]["sha256"]==sha(p)
        yield data,p


def check(root,f):
    cfg=f["config"]
    validate(cfg)
    data=rows(cfg["samples"])
    previous={}
    if cfg["repeat_parent"]:
        parent,_,s,_=info(cfg["repeat_parent"])
        assert s["status"]=="verified" and parent.name in f["parent_run_ids"]
        assert sha(parent/"review.json")==s["receipt"]
        checks=get(parent/"audit_files.json")
        assert sha(parent/"audit_files.json")==get(parent/"review.json")["details"]["files_hash"]
        for _,p in blocks(parent):
            done=p.parent/"done.json"
            assert sha(done)==checks[str(done.relative_to(parent))]
            for x in readlines(p):
                assert x["id"] not in previous
                previous[x["id"]]=x
    seen=set()
    counts=Counter()
    with reader_for(cfg) as reader:
        files=list(blocks(root))
        for j,(done,p) in enumerate(files):
            phase=partition(data,reader,j,len(files))
            assert done["id_hash"]==digest([v["id"] for v in phase])
            assert done["images"]==len(phase) and done["audit"]==cfg["audit"] and done["arms"]==cfg["arms"]
            n=0
            for r,item in zip(readlines(p),phase,strict=True):
                sid=item["id"]
                assert sid not in seen
                seen.add(sid)
                check_record(r,reader[sid],item,cfg["arms"])
                if sid in previous:
                    assert previous.pop(sid)==r
                    counts["repeated"]+=len(r["groups"])
                n+=len(r["groups"])
                for g in r["groups"]:
                    counts["arm_rows"]+=len(g["arms"])
                    counts["nonexact_inputs"]+=int(g["raw"]!=g["score"])
                    counts["grid_disagreements"]+=int(g["raw"]!=round(g["score"]*65536)/65536)
            assert done["rows"]==done["primary_forwards"]==n
            counts["primary_forwards"]+=n
        assert not previous and len(seen)==len(data)
        assert counts["arm_rows"]==len(data)*len(cfg["arms"])
        if not cfg["audit"]:
            assert counts["primary_forwards"]==reader.meta["unique"]
    return dict(images=len(data),**counts)
