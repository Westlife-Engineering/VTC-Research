"""R122. Pin one scale-specific library to signed support records, separately from R69."""
from pathlib import Path
from collections import Counter

from control import R, E, get, sha, digest
from runio import grouped, rows
from verify_run import state_for

DOC="records/R122.md"
BANK="resolution_bank"
SAMPLES=["support"]
EDGE=616
GRID=22
CELLS=GRID**2
MIDS=("layer8","layer16","layer24")
ITEM_BYTES=dict(merger=CELLS*3584*2,**{k:CELLS*1280*2 for k in MIDS})
SHORTLIST=("MVTec/toothbrush","VisA/candle")
CODES=["resolution_assets.py","resolution_bank.py","test_resolution_bank.py","RESOLUTION_BANK.md",
       "resolution_bank_worker.py","test_resolution_assets.py","row_subset.py","support.py",
       "stage_resolution.py","verify_run.py","study.py","configure.py","designs.py"]


def files(base, name):
    assert name.count("/")==1
    left,right=name.split("/")
    assert left in ("MVTec","VisA") and right and right.replace("_","").isalnum()
    prefix=Path(base)/(left+"__"+right)
    return prefix.with_suffix(".safetensors"), prefix.with_suffix(".json")


def sets(pool,level):
    assert len(pool)==27 and sum(map(len,pool.values()))==844
    assert all(len(pool[k])==(12 if k==SHORTLIST[0] else 32) for k in pool)
    assert level in ("trial","rest")
    return sorted(SHORTLIST if level=="trial" else set(pool)-set(SHORTLIST))


def verify_origin(cfg, parent, frozen=None):
    root,f,s=state_for(parent)
    assert s["status"]=="verified" and sha(root/"review.json")==s["receipt"]
    assert f["config"]["stage"]==BANK and f["config"]["level"]=="trial"
    assert parent in cfg["requires"]
    for name in ("resolution_bank.py","row_subset.py","support.py","frontend.py","runio.py"):
        assert f["code"][name]==(frozen["code"][name] if frozen is not None else sha(E/name))


def validate(cfg, frozen=None):
    assert cfg["stage"]==BANK and cfg["size"]==EDGE and cfg["round"]=="R122" and cfg["decision"]==DOC
    assert cfg["arms"]==["bank616"] and cfg["samples"]==SAMPLES and cfg["k"]==0
    assert not cfg["cache_run"] and not cfg["write_cache"] and cfg["audit"]
    assert {"V00","R00a1"}<=set(cfg["requires"]) and set(CODES)<=set(cfg["code"])
    refs=grouped(rows(SAMPLES))
    products=sets(refs,cfg["level"])
    assert cfg["bank_products"]==products and 1<=cfg["max_workers"]<=min(8,len(products))
    assert cfg["reserve_bytes"]>=sum(ITEM_BYTES.values())*sum(len(refs[k]) for k in products)+20_000_000
    assert cfg["samples"]==["support"] and cfg["scheme"]=="typical_MAD_22"
    if cfg["level"]=="rest":
        verify_origin(cfg,cfg["probe"],frozen)
    else:
        assert cfg["probe"] is None
    return products


def check(root, f):
    from safetensors.torch import load_file
    from resolution_bank import validate as check_product
    from support import check_refs
    cfg=f["config"]
    products=validate(cfg,f)
    refs=check_refs()
    paths=sorted(root.glob("attempt-001/shard-*/done.json"))
    out={}
    for i,p in enumerate(paths):
        done=get(p)
        names=products[i::len(paths)]
        assert done["products"]==names and done["images"]==sum(len(refs[k]) for k in names)
        assert set(done["files"])=={str(v) for k in names for v in files(p.parent,k)}
        for name in names:
            assert name not in out
            tensor,meta=files(p.parent,name)
            raw=load_file(str(tensor))
            data=get(meta)
            check_product(raw,data,name,refs[name])
            assert all(raw[k].nbytes==len(refs[name])*size for k,size in ITEM_BYTES.items())
            assert data["n"]==len(refs[name]) and data["ids"]==[r["id"] for r in refs[name]]
            out[name]=dict(bytes=sum(v.nbytes for v in raw.values()),cut=data["cut"],
                           certificate=data["signature"],n=len(refs[name]))
            del raw
    assert set(out)==set(products)
    return dict(images=sum(v["n"] for v in out.values()),products=len(out),
                bytes=sum(v["bytes"] for v in out.values()),library=digest(out),side=GRID)


def origins(trial, rest):
    """Resolve immutable per-product tensors only through the signed worker receipts."""
    records={}
    pool=grouped(rows(SAMPLES))
    for tag,label in zip((trial,rest),("trial","rest"),strict=True):
        root,f,s=state_for(tag)
        assert s["status"]=="verified" and sha(root/"review.json")==s["receipt"]
        assert f["config"]["stage"]==BANK and f["config"]["level"]==label
        if label=="rest":
            assert f["config"]["probe"]==trial
        report=get(root/"review.json")["details"]
        assert report["files_hash"]==sha(root/"audit_files.json")
        audit=get(root/"audit_files.json")
        for w,h in audit.items():
            if not w.endswith("/done.json"):
                continue
            file=root/w
            assert sha(file)==h
            done=get(file)
            assert done["run_id"]==root.name
            for name in done["products"]:
                assert name in sets(pool,label) and name not in records
                tensor,meta=files(file.parent,name)
                entries=done["files"]
                records[name]=dict(tensor=str(tensor.relative_to(R)),meta=str(meta.relative_to(R)),
                                   tensor_sha=entries[str(tensor)]["sha256"],meta_sha=entries[str(meta)]["sha256"])
    assert set(records)==set(pool)
    return records


def load(entry,name,refs):
    from safetensors.torch import load_file
    from resolution_bank import validate as verify
    tensor=R/entry["tensor"]
    meta=R/entry["meta"]
    assert sha(tensor)==entry["tensor_sha"] and sha(meta)==entry["meta_sha"]
    raw=load_file(str(tensor))
    info=get(meta)
    verify(raw,info,name,refs)
    return {k:v.pin_memory() for k,v in raw.items()},info
