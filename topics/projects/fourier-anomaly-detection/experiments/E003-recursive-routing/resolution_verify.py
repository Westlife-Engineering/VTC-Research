"""R122 independent evidence checks, including original R69 and 616 whole-image probes."""
import math
import re
from collections import Counter

from budget_verify import locked_parent
from control import R,get,sha,digest
from mosaic_verify import LEVELS
import resolution_assets as lib
from runio import rows,product

LEGACY="r69_mad"
MATCH,FRACTION,CROSS,LOW,HIGH,STATIC=("r122_"+x for x in ("match","fraction","cross","L","H","A"))
SPECS={MATCH:("auto",192),FRACTION:("auto",161),CROSS:("auto",192),
       LOW:("L",192),HIGH:("H",192),STATIC:("A",192)}
ACTIONS={"L":"X_RO_2_FO","H":"X_OO_8_FO","single":"A192"}
PROMPT=("visual_hash","position_hash_full","ids_hash","mask_hash","n","text_rows","grid")
READOUT=("score","yes","no","position_hash","active_sha")
CODES=["resolution_path.py","RESOLUTION_PATH.md","test_resolution_path.py","resolution_worker.py",
       "resolution_verify.py","test_resolution_verify.py","budget_verify.py","budget_source.py","budget_anchors.py",
       "mosaic_verify.py","worker.py","paired.py","binary_gate.py","gate_replay.py","simple_medoid.py"]
FIELDS=["merger","layer8","layer16","layer24"]


def validate(cfg,frozen=None):
    from launch import FROZEN
    assert cfg["stage"]=="resolution" and cfg["decision"]==lib.DOC and cfg["round"]=="R122"
    assert cfg["size"]==616 and cfg["arms"]==list(SPECS) and cfg["k"]==0
    level=cfg["level"]
    assert cfg["samples"]==LEVELS[level] and cfg["audit"]==(level!="complete")
    assert cfg["max_workers"]<=(6 if level=="smoke" else 8)
    assert not cfg["cache_run"] and not cfg["write_cache"] and not cfg.get("reuse_index")
    src=locked_parent(frozen)
    assert set(src["code"]+lib.CODES+CODES)<=set(cfg["code"])
    assert all(cfg[k]==src[k] for k in ("tf32","backend","dtype","model","readout","cpu_parents","assets"))
    prev=cfg["repeat_parent"]
    assert (prev is None)==(level=="smoke")
    trial,rest=cfg["library_parents"]
    assert cfg["requires"]==["R01","R69","V00",trial,rest]+([prev] if prev else [])
    assert cfg["library"]==lib.origins(trial,rest)
    lib.verify_origin(cfg,trial,frozen)
    if prev:
        earlier=get(FROZEN/(prev+".json"))["config"]
        assert earlier["level"]==("smoke" if level=="regression" else "regression")
        assert all(earlier[k]==cfg[k] for k in ("library","stage","arms","cpu_parents","assets"))


def hash_ok(x):
    assert isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x)


def verify_maps(info,n,foreign):
    assert info["query_cells"]==484 and info["loaded"]==FIELDS
    m=n*(576 if foreign else 484)
    assert info["reference_rows"]==m and info["merger_bytes"]==m*3584*2
    assert info["middle_bytes"]==m*3*1280*2 and info["bank_bytes"]==m*7424*2
    assert set(info["layer_sha"])==set(FIELDS) and info["layer_sha"]["merger"]==info["merger_sha"]
    for h in [info["merger_sha"],info["gram_sha"],info["maps_sha"],*info["layer_sha"].values()]:
        hash_ok(h)
    x,y=info["peak_cells"]
    a,b=info["peak_values"]
    assert type(x) is type(y) is int and 0<=x<484 and 0<=y<484 and x!=y and 8>=a>=b>=0
    assert a>b or x<y
    assert info["pool"]==a+b and math.isfinite(info["cut"])
    assert info["gate"]==("H" if a+b>=info["cut"] else "L")
    assert info["residual_used"] is (not foreign or info["gate"]=="L")
    for k in ("nn_sha","residual_sha"):
        if info["residual_used"]:
            hash_ok(info[k])
        else:
            assert info[k] is None


def verify_row(row,a,info):
    policy,k=SPECS[a]
    assert row["arm"]==a and row["policy"]==policy and row["k"]==k
    assert row["n"]==484 and row["grid"]==[22,22] and row["text_rows"]==37
    assert row["hit"] is row["defect"] is row["coverage"] is None
    assert (row["gate"],row["gate_pool"],row["gate_cut"])==(info["gate"],info["pool"],info["cut"])
    b=info["gate"] if policy=="auto" else "single" if policy=="A" else policy
    assert row["branch"]==b and row["action"]==ACTIONS[b]
    if policy=="auto":
        assert row["signals"]==dict(cut=info["cut"]*8,pool=info["pool"]*8)
    else:
        assert "signals" not in row
    assert row["bank_bytes"]==info["bank_bytes" if policy=="auto" else "merger_bytes"]
    assert row["residual_used"] is (b=="L") and row["dual"] is row["local_used"] is False
    assert row["steps"]==(0 if policy=="A" else k) and row["tracks"]==({} if policy=="A" else {ACTIONS[b]:k})
    ids=row["order"]
    assert type(ids) is list and all(type(i) is int and 0<=i<484 for i in ids)
    assert len(ids)==len(set(ids))==k and row["selected"]==sorted(ids)
    assert math.isfinite(row["score"]) and row["score"]==row["yes"]-row["no"] and max(row["yes"],row["no"])<=0
    hash_ok(row["position_hash"])
    hash_ok(row["active_sha"])


def index(tag,arms,ids,keys=None):
    from study import select_paths
    from verify_run import readlines
    values={}
    for file in select_paths([tag]):
        for row in readlines(file):
            if row["arm"] in arms and row["id"] in ids:
                k=row["id"],row["arm"]
                assert k not in values
                values[k]={j:row[j] for j in keys} if keys else row
    assert len(values)==len(arms)*len(ids)
    return values


def inspect_one(s,records,book,original,scaled,meta,audit):
    assert book["id"]==s["id"] and book["product"]==product(s)
    assert book["certificate"]==meta["signature"] and book["matched"]["cut"]==meta["cut"]
    assert book["bank672"]==original["bank_signature"] and book["cross"]["cut"]*8==original["signals"]["cut"]
    assert book["matched"]["gram_sha"]==book["cross"]["gram_sha"]
    assert meta["n"]==original["references"] and meta["product"]==product(s)
    for source in (original,scaled):
        assert source["role"]==s["role"] and source["sha256"]==s["sha256"]
    if audit:
        for k,v in book["original"].items():
            if k in ("policy","active_sha"):
                continue
            assert v==original[k],(s["id"],k)
        assert all(k in book["original"] for k in (*PROMPT,*READOUT,"order","signals","gram_sha","merger_sha","maps_sha"))
        assert book["full"]=={k:scaled[k] for k in READOUT[:-1]}
        assert len(book["single"])==len(SPECS)
    else:
        assert not set(book)&{"original","full","single"}
    for key in ("matched","cross"):
        verify_maps(book[key],meta["n"],key=="cross")
    sources={}
    for j,(a,t) in enumerate(zip(SPECS,records,strict=True)):
        assert all(t[k]==s[k] for k in ("id","role","sha256"))
        assert all(t[k]==scaled[k] for k in PROMPT)
        info=book["cross" if a==CROSS else "matched"]
        verify_row(t,a,info)
        same=sources.setdefault(tuple(t["selected"]),t)
        assert t["readout_arm"]==same["arm"] and all(t[k]==same[k] for k in READOUT)
        if audit:
            trace={k:t[k] for k in ("steps","action","tracks","x","branch","policy","k","residual_used",
                                       "local_used","bank_bytes","dual","signals") if k in t}
            assert book["single"][j]==digest([a,t["order"],trace,{k:t[k] for k in READOUT}])
    a,b,_,low,high,_=records
    assert b["order"]==a["order"][:161] and a["order"]==(low if a["gate"]=="L" else high)["order"]
    return len(sources)


def check(root,f):
    from verify_run import readlines
    from worker import balanced
    from study import select_paths
    cfg=f["config"]
    validate(cfg,f)
    data=rows(cfg["samples"])
    ids={s["id"] for s in data}
    assert len(ids)==len(data)==dict(smoke=6,regression=72,complete=12221)[cfg["level"]]
    audit=cfg["audit"]
    full=index("V00",["resize616"],ids)
    parent=index("R69",[LEGACY],ids,None if audit else ("sha256","role","bank_signature","signals","references"))
    old={}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for r in readlines(path):
                k=r["id"],r["arm"]
                assert k not in old
                old[k]=r
    assets={}
    for key,entry in cfg["library"].items():
        path=R/entry["meta"]
        assert sha(path)==entry["meta_sha"]
        assets[key]=get(path)
    matches=len(old)
    checked=0
    counts=Counter()
    paths=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(paths)==len(get(root/"state.json")["workers"])
    for i,path in enumerate(paths):
        done=get(path.parent/"done.json")
        subset=balanced(data,i,len(paths))
        assert done["images"]==len(subset) and done["rows"]==len(subset)*len(SPECS)
        assert done["id_hash"]==digest([s["id"] for s in subset]) and done["arms"]==list(SPECS)
        log=readlines(path)
        ledgers=readlines(path.parent/"libraries.jsonl")
        issued=0
        for s in subset:
            sid=s["id"]
            t=[next(log) for _ in SPECS]
            ledger=next(ledgers)
            issued+=inspect_one(s,t,ledger,parent.pop((sid,LEGACY)),full.pop((sid,"resize616")),assets[product(s)],audit)
            for row in t:
                p=old.pop((sid,row["arm"]),None)
                if p is not None:
                    assert p==row
            counts[ledger["matched"]["gate"]+ledger["cross"]["gate"]]+=1
        assert next(log,None) is next(ledgers,None) is None
        assert issued==done["primary_forwards"]
        checked+=issued
    assert not old and not parent and not full
    return dict(images=len(data),predictions=len(data)*len(SPECS),primary_forwards=checked,repeated=matches,
                whole_signatures=len(data),original_replayed=len(data) if audit else 0,
                single_checked=len(data)*len(SPECS) if audit else 0,groups=dict(counts),edge=616)
