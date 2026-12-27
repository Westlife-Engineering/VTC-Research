"""Q56. Match raw measured channels to Q22 and the frozen 4-way projections."""
from __future__ import annotations
from collections import Counter
import numpy as np
from control import R,sha,put,get,digest
from runio import rows,product
from study import info
from verify_run import state_for,readlines
import map_store as maps
import row_verify as rv
import width_features as wf

FILES=("width.f32","width.jsonl","banks.jsonl")
FIELDS=tuple(f"layer{j}" for j in maps.TAPS)
SHAPE=(1+3*len(wf.ALL),576)
MIRROR={"small":"Q22s","validation":"Q22v","full":"Q22"}
COLUMNS=("id","role","key","n","support_index","image","visual","signature","query","merger")


def queries(cfg):
    assert cfg["stage"]=="width_audit" and cfg["focus"]=="width" and cfg["arms"]==list(wf.ALL)
    assert cfg["basis"]==wf.fingerprint() and cfg["maps"]==MIRROR[cfg["map_pool"]]
    return maps.choose(dict(stage="audit",focus="references",samples=cfg["samples"],
                            map_pool=cfg["map_pool"],auxiliary=list(maps.FEATURES)))


def validate(cfg):
    pool=cfg["map_pool"]
    j=list(maps.STAGES).index(pool)
    assert cfg["audit"]==(j<2) and not any(cfg.get(k) for k in ("cache_run","write_cache","reuse_index"))
    assert cfg["prompt_source"]==state_for("R01")[0].name
    assert {"R00a1","R01",cfg["maps"]}<=set(cfg["requires"])
    assert {"width_features.py","width_verify.py","width_probe.py","worker.py","study.py","frontend.py",
            "map_store.py","row_verify.py","audit_gpu.py","test_width_features.py","stage_width.py"}<=set(cfg["code"])
    assert len(queries(cfg))>=cfg["max_workers"]
    prior=cfg["repeat_parent"]
    if j:
        assert prior in cfg["requires"]
        old=state_for(prior)[1]["config"]
        assert old["stage"]==cfg["stage"] and old["map_pool"]==list(maps.STAGES)[j-1]
        assert old["basis"]==cfg["basis"] and old["arms"]==cfg["arms"]
    else:assert prior is None


def four(d,mode):
    if mode not in wf.ALL or d.shape!=SHAPE or d.dtype!=np.float32:raise ValueError("invalid width evidence")
    start=1+3*wf.ALL.index(mode)
    return np.vstack([d[0],d[start:start+3]])


def valid_sha(s):
    return isinstance(s,str) and len(s)==64 and bytes.fromhex(s).hex()==s


def bank_record(r,audit):
    assert r["n"]==(12 if r["key"]=="MVTec/toothbrush" else 32)
    assert r["bank"]==digest([(s["layer"],s["bank"]) for s in r["layers"]])
    assert [s["layer"] for s in r["layers"]]==list(maps.TAPS)
    for v in r["layers"]:
        assert valid_sha(v["bank"]) and 0<=v["rounded"]<=wf.D*wf.N*r["n"]
        assert np.isfinite(v["max_round"]) and v["max_round"]>=0.
        if not audit:assert v["max_round"]==v["rounded"]==0
    return r["bank"]


def check_row(row,rec,basis,bank,d,audit):
    assert row["id"]==rec["id"] and row["image"]==rec["sha256"] and row["key"]==product(rec)
    assert row["role"]==rec["role"] and row["bank"]==bank and valid_sha(bank)
    assert all(row[k]==basis[k] for k in COLUMNS)
    assert len(row["query"])==3 and all(valid_sha(s) for s in row["query"])
    assert (row["support_index"] is not None)==(rec["role"]=="support")
    assert d.shape==SHAPE and d.dtype==np.float32 and 0<=d.min()<=d.max()<=2
    assert rv.sha_array(d[0])==row["merger"]
    assert len(row["checks"])==3
    for check in row["checks"]:
        assert check["masks"]==(8 if audit else 0)
        assert 0<=check["masked_changes"]<=check["masks"]*576
        assert 0<=check["masked_gap"]<=1.e-5
        if audit:
            assert 0<=check["full_changes"]<=576 and 0<=check["full_gap"]<=1.e-5
            if rec["role"]!="support":assert check["full_changes"]==check["full_gap"]==0
            assert 0<=check["rounded"]<=wf.N*wf.D
            assert np.isfinite(check["max_round"]) and check["max_round"]>=0.
        else:
            assert "full_gap" not in check and check["masked_gap"]==0.


def previous(tag):
    root,f,s,_=info(tag)
    assert f["config"]["stage"]=="width_audit" and s["status"]=="verified"
    assert f["config"]["basis"]==wf.fingerprint()
    path=root/"width.json"
    assert sha(path)==get(root/"review.json")["details"]["width_index"]
    return root,get(path)


def check(root,f):
    cfg=f["config"]
    validate(cfg)
    source,old=rv.previous(cfg["maps"])
    assert source.name in f["parent_run_ids"]
    data=queries(cfg)
    assert set(old)=={r["id"] for r in data}
    prior=previous(cfg["repeat_parent"])[1] if cfg["repeat_parent"] else {}
    size=len(get(root/"state.json")["workers"])
    counts=Counter()
    peaks=Counter()
    seen={}
    banks={}
    for i in range(size):
        folder=maps.folder(root,i)
        done=get(folder/"done.json")
        items=maps.part(data,i,size)
        assert done["images"]==done["rows"]==len(items)>0
        assert done["id_hash"]==digest([r["id"] for r in items]) and done["arms"]==cfg["arms"]
        assert done["basis"]==cfg["basis"] and done["map_pool"]==cfg["map_pool"]
        assert {str(folder/name) for name in FILES}==set(done["files"])
        bank={}
        for b in readlines(folder/FILES[2]):
            key=b["key"]
            assert key not in bank and banks.setdefault(key,b)==b
            bank[key]=bank_record(b,cfg["audit"])
        assert set(bank)=={product(r) for r in items}
        with (folder/FILES[0]).open("rb") as raw:
            for rec,row in zip(items,readlines(folder/FILES[1]),strict=True):
                sid=rec["id"]
                assert sid not in seen and row["shard"]==i and row["distances"]["offset"]==raw.tell()
                d=maps.unpack(raw,row["distances"],SHAPE)
                check_row(row,rec,old[sid],bank[product(rec)],d,cfg["audit"])
                counts[rec["role"]]+=1
                for c in row["checks"]:
                    counts.update(masks=c["masks"],masked_changes=c["masked_changes"],
                                  full_changes=c.get("full_changes",0),queries_rounded=c.get("rounded",0))
                    for k in ("masked_gap","full_gap","max_round"):peaks[k]=max(peaks[k],c.get(k,0.))
                if sid in prior:
                    before=prior[sid]
                    assert all(before[k]==row[k] for k in (*COLUMNS,"bank"))
                    assert row["distances"]["sha256"]==before["distances"]["sha256"]
                    counts["repeated"]+=1
                seen[sid]=row
            assert raw.read(1)==b""
    assert len(seen)==len(data) and counts["repeated"]==len(prior)
    if cfg["map_pool"]=="full":
        assert len(banks)==27 and len(seen)==844+12221
        assert sum(b["n"] for b in banks.values())==844
    put(root/"width.json",seen)
    put(root/"width_banks.json",banks)
    return dict(images=len(seen),products=len(banks),width_index=sha(root/"width.json"),
                width_banks=sha(root/"width_banks.json"),query_pool=cfg["map_pool"],basis=cfg["basis"],
                counts=dict(counts),peaks=dict(peaks),source=cfg["maps"],methods=cfg["arms"])


class WidthEvidence:
    def __init__(self,tag):
        self.root,self.index=previous(tag)
        assert set(self.index)=={r["id"] for r in rows(["support","A","calibration"])}
        self.handles={}

    def __enter__(self):return self

    def __exit__(self,*_):
        for f in self.handles.values():f.close()
        self.handles.clear()

    def read(self,r):
        rec=self.index[r["id"]]
        assert (rec["key"],rec["role"],rec["image"])==(product(r),r["role"],r["sha256"])
        ix=rec["shard"]
        if ix not in self.handles:
            self.handles[ix]=(maps.folder(self.root,ix)/FILES[0]).open("rb")
        return maps.unpack(self.handles[ix],rec["distances"],SHAPE)
