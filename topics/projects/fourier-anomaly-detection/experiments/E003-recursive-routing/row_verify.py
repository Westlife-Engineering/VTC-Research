"""Verify Q22 data and direct whole-prefix agreement against Q09 and D09."""
from __future__ import annotations
from collections import Counter
import hashlib
import numpy as np
from control import R,sha,put,get,digest
from runio import rows,product
from study import path_for,info
from verify_run import state_for,readlines
import map_store as maps
import row_memory as mem
from spatial_mean import MODES

ALL=mem.POLICIES+MODES

FILES=("rows.f32","rows.jsonl")
SHAPE=(1+3*len(ALL),mem.CELLS)
MIRROR={"small":"Q09s1","validation":"Q09v","full":"Q09"}


def queries(cfg):
    assert cfg["stage"]=="row_audit" and cfg["focus"]=="row_subset"
    assert cfg["arms"]==list(ALL) and cfg["maps"]==MIRROR[cfg["map_pool"]]
    # Reuse the declared support probes, sample order and grouping verbatim from Q09.
    return maps.choose(dict(stage="audit",focus="references",samples=cfg["samples"],
                            map_pool=cfg["map_pool"],auxiliary=list(maps.FEATURES)))


def validate(cfg):
    pos=list(maps.STAGES).index(cfg["map_pool"])
    assert cfg["audit"]==(pos<2) and not any(cfg.get(k) for k in ("cache_run","write_cache","reuse_index"))
    assert set(cfg["cpu_parents"])=={"D01","D09","D22"}
    assert cfg["prompt_source"]==state_for("R01")[0].name
    assert {"R00a1","R01",cfg["maps"]}<=set(cfg["requires"])
    assert R/cfg["row_directory"]/"summary.json"==path_for("D22","out/summary.json")
    assert str(path_for("D22","out/summary.json").relative_to(R)) in cfg["assets"]
    assert {"study.py","worker.py","audit_gpu.py","map_store.py","row_memory.py","row_subset.py",
            "row_verify.py","support_pairs.py","row_probe.py","spatial_mean.py","records/R24.md"}<=set(cfg["code"])
    assert len(queries(cfg))>=cfg["max_workers"]
    prior=cfg["repeat_parent"]
    if not pos:
        assert prior is None
    else:
        assert prior and prior in cfg["requires"]
        assert state_for(prior)[1]["config"]["map_pool"]==list(maps.STAGES)[pos-1]


def sha_array(data):
    return hashlib.sha256(data.tobytes()).hexdigest()


def four(data,mode):
    assert data.shape==SHAPE and mode in ALL
    j=1+ALL.index(mode)*3
    return np.vstack([data[0],data[j:j+3]])


def normal_whole(key,stats,d09):
    from support_pairs import pool
    n=stats["n"];chosen=stats["whole"]
    p=R/"bank"/key/"normal.npy"
    assert sha(p)==stats["normal"]==d09["normal"]
    x=np.load(p,allow_pickle=False)
    assert x.shape==(n,4,576) and x.dtype==np.float32
    for layer,tap in enumerate(maps.TAPS,1):
        path=path_for("D09",f"out/{key}/tap{tap}.npy")
        assert sha(path)==d09["taps"][str(tap)]["sha"]
        pairs=np.load(path,allow_pickle=False)
        assert pairs.shape==(n,n,2304) and np.isposinf(pairs[np.arange(n),np.arange(n)]).all()
        x[:,layer]=pool(pairs,np.arange(n),chosen)
    return x


def check_row(r,row,original,d,product_stats,*,audit):
    sid=r["id"];n=product_stats["n"]
    assert row["role"]==r["role"] and row["image"]==r["sha256"]
    assert row["n"]==n and row["key"]==product(r) and sid==row["id"]
    assert all(row[k]==original[k] for k in ("id","image","n","key","support_index","visual","signature","role"))
    assert len(row["query"])==3 and all(len(s)==64 and int(s,16)>=0 for s in row["query"])
    assert (row["support_index"] is not None)==(r["role"]=="support")
    assert row["row_counts"]==mem.sizes(n,product_stats["whole"],row["support_index"])
    assert len(row["checks"])==3
    for v in row["checks"]:
        assert v["checks"]==(len(mem.POLICIES) if audit else 0)
        assert 0<=v["peak"]<=1.e-5 and 0<=v["changed"]<=v["checks"]*576
        if audit:
            assert 0<=v["spatial_gap"]<=1.e-5 and 0<=v["spatial_changes"]<=len(MODES)*576
            assert 0<=v["full_gap"]<=1.e-5 and 0<=v["full_changes"]<=576
            if r["role"]!="support":
                assert v["full_gap"]==0 and v["full_changes"]==0
    assert d.shape==SHAPE and d.dtype==np.float32 and 0<=d.min() and d.max()<=2
    assert sha_array(d[0])==row["merger"]


def compare(observed,expected):
    assert observed.shape==expected.shape==(4,576) and np.array_equal(observed[0],expected[0])
    diff=np.abs(observed-expected)
    assert diff.max()<=1.e-5
    return int((diff!=0).sum()),float(diff.max())


def previous(tag):
    root,f,s,_=info(tag)
    assert f["config"]["stage"]=="row_audit" and s["status"]=="verified"
    p=root/"rows.json"
    assert sha(p)==get(root/"review.json")["details"]["row_index"]
    return root,get(p)


def check(root,f):
    cfg=f["config"];validate(cfg)
    data=queries(cfg);catalog=get(path_for("D22","out/summary.json"))["products"]
    d09=get(path_for("D09","out/summary.json"))["products"]
    orders=get(path_for("D01","out/orders.json"))
    assert set(catalog)==set(d09)==set(orders) and len(catalog)==27
    for k,v in catalog.items():
        assert v["ids"]==orders[k]["ordered_id_hash"]
        assert v["whole"]==mem.whole_ids(orders[k]["methods"]["random"]["order"])
    normal={};prior=cfg["repeat_parent"]
    earlier=previous(prior)[1] if prior else {}
    size=len(get(root/"state.json")["workers"])
    seen={};counts=Counter()
    peaks=dict(support=0.,query=0.,masked=0.,full=0.,spatial=0.)
    with maps.Evidence(cfg["maps"],full=False) as evidence:
        assert set(evidence.index)=={s["id"] for s in data}
        for i in range(size):
            w=maps.folder(root,i)
            items=maps.part(data,i,size)
            done=get(w/"done.json")
            assert done["images"]==done["rows"]==len(items)>0
            assert done["id_hash"]==digest([r["id"] for r in items]) and done["arms"]==cfg["arms"]
            assert {str(w/name) for name in FILES}==set(done["files"])
            with (w/FILES[0]).open("rb") as raw:
                for r,row in zip(items,readlines(w/FILES[1]),strict=True):
                    sid=r["id"];key=product(r);stats=catalog[key]
                    assert sid not in seen and row["shard"]==i and row["distances"]["offset"]==raw.tell()
                    d=maps.unpack(raw,row["distances"],SHAPE)
                    check_row(r,row,evidence.index[sid],d,stats,audit=cfg["audit"])
                    if r["role"]=="support":
                        if key not in normal:
                            normal[key]=normal_whole(key,stats,d09[key])
                        expected=normal[key][row["support_index"]];kind="support"
                    else:
                        expected=maps.middle_only(evidence.read(r,full=True)["maxima"],stats["whole"])
                        kind="query"
                    changes,gap=compare(four(d,"whole"),expected)
                    counts[kind]+=1;counts[kind+"_changed"]+=changes
                    peaks[kind]=max(peaks[kind],gap)
                    for rec in row["checks"]:
                        counts.update(masked=rec["checks"],masked_changed=rec["changed"],
                                      full_changed=rec.get("full_changes",0),spatial_changed=rec.get("spatial_changes",0))
                        peaks["spatial"]=max(peaks["spatial"],rec.get("spatial_gap",0.))
                        peaks["masked"]=max(peaks["masked"],rec["peak"])
                        peaks["full"]=max(peaks["full"],rec.get("full_gap",0.))
                    if sid in earlier:
                        prev=earlier[sid]
                        for k in row.keys()-{"shard","distances","checks"}:
                            assert row[k]==prev[k],(sid,k)
                        assert row["distances"]["sha256"]==prev["distances"]["sha256"]
                        counts["repeated"]+=1
                    seen[sid]=row
                assert raw.read(1)==b""
    assert len(seen)==len(data) and counts["repeated"]==len(earlier)
    put(root/"rows.json",seen)
    return dict(images=len(seen),query_pool=cfg["map_pool"],row_index=sha(root/"rows.json"),
                counts=dict(counts),max_abs=peaks,source=cfg["maps"],methods=cfg["arms"])


class RowEvidence:
    def __init__(self,tag):
        self.root,self.index=previous(tag)
        assert set(self.index)=={r["id"] for r in rows(["support","A","calibration"])}
        self.handles={}

    def __enter__(self):
        return self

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
