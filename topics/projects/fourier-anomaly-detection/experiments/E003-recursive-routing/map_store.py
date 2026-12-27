"""R09/R10 distance records. Separate immutable query/reference arrays and shortlists."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from control import R,sha,digest,get,put
from runio import rows,product
from verify_run import state_for,readlines
from study import path_for

TAPS=(8,16,24)
DIMS=(576,2304,2304,2304)
WIDTH=sum(DIMS)
FILES=("maxima.f32","control.f32","maps.jsonl")
LOCAL=("near","roll","within","self","grid_shift","image_shift","both_shift")
FEATURES=tuple(f"{key}_{layer}" for key in LOCAL for layer in TAPS)+("gradient","adjacent")
FIELDS=len(FEATURES)
STAGES={"small":("smoke",), "validation":("regression",), "full":("A","calibration")}


def choose(cfg):
    pool=cfg["map_pool"]
    assert cfg["stage"]=="audit" and cfg["focus"]=="references"
    assert ["support",*STAGES[pool]]==cfg["samples"]
    assert cfg["auxiliary"]==list(FEATURES)
    questions=rows(STAGES[pool])
    products={product(q) for q in questions}
    items=rows(["support"])
    counts=Counter(product(r) for r in items)
    assert len(counts)==27 and sum(counts.values())==844
    seen=Counter();support=[]
    for r in items:
        key=product(r); n=counts[key]; j=seen[key]
        assert r["label"]==0 and r["role"]=="support"
        if key in products and (pool=="full" or j==0 or (j==n-1 and pool=="validation")):
            support.append(r)
        seen[key]+=1
    if pool=="full":
        assert products==set(counts) and (len(questions),len(support))==(12221,844)
    elif pool=="validation":
        assert products==set(counts) and (len(questions),len(support))==(72,54)
    else:
        assert len(questions)==6 and len(support)==len(products)
    combined=support+questions
    assert len({s["id"] for s in combined})==len(combined)
    assert all(s["role"] in ("A","support","calibration") for s in combined)
    return combined


def part(data,shard,total):
    return sorted(data[shard::total],key=product)


def save_block(file,x):
    assert x.dtype==np.dtype("<f4") and x.flags.c_contiguous and np.isfinite(x).all()
    payload=memoryview(x).cast("B")
    entry=dict(offset=file.tell(),length=len(payload),sha256=hashlib.sha256(payload).hexdigest())
    assert file.write(payload)==entry["length"]
    return entry


def unpack(file,meta,shape):
    offset,size=meta["offset"],meta["length"]
    assert offset%4==0 and offset>=0 and size==int(np.prod(shape))*4
    file.seek(offset)
    payload=file.read(size)
    assert len(payload)==size and hashlib.sha256(payload).hexdigest()==meta["sha256"]
    result=np.frombuffer(payload,dtype="<f4").reshape(shape)
    assert np.isfinite(result).all()
    return result


def expand(sim,selected=None):
    """Numpy reimplementation of the physical library reduction on this four-field cache."""
    assert sim.ndim==2 and sim.shape[1]==WIDTH and sim.dtype==np.float32
    assert len(sim)>0 and np.isfinite(sim).all()
    if selected is not None:
        cols=np.asarray(selected)
        assert cols.dtype.kind in "iu" and cols.ndim==1 and len(cols)>0
        assert len(np.unique(cols))==len(cols) and cols.min()>=0 and cols.max()<len(sim)
        sim=sim[cols]
    d=np.float32(1.)-np.clip(sim.max(axis=0),-1.,1.)
    out=np.empty((4,576),dtype=np.float32)
    out[0]=d[:576]
    out[1:]=d[576:].reshape(3,576,4).max(axis=2)
    return out


def middle_only(sim,selected):
    """R09 shrinks only the three taps. The merger always searches the whole bank."""
    out=expand(sim,selected)
    out[0]=np.float32(1.)-np.clip(sim[:,:576].max(0),-1.,1.)
    return out


def folder(root,i):
    return root/f"attempt-001/shard-{i:02d}"


def merger_witness(cfg):
    from study import select_paths
    origin={"small":"R03s","validation":"R03v","full":None}[cfg["map_pool"]]
    assert cfg["merger_witness"]==origin
    if not origin:
        return {}
    assert origin in cfg["requires"]
    checks={}
    arms={f"ag_{kind}_{cap}" for kind in ("random","cover") for cap in (4,8,16)}
    for path in select_paths([origin]):
        for v in readlines(path):
            if v["arm"] in arms:
                assert (v["id"],v["arm"][3:]) not in checks
                checks[v["id"],v["arm"][3:]]=(v["maps_sha"],v["visual_hash"])
    return checks


def merger_difference(values,signature,masked):
    physical=np.asarray(values,dtype=np.float32)
    assert physical.shape==(576,) and np.isfinite(physical).all()
    assert hashlib.sha256(physical.tobytes()).hexdigest()==signature
    return int((physical!=masked).sum()),float(np.abs(physical-masked).max())


def verify_maps(root,f):
    from worker import get_cache
    cfg=f["config"]
    data=choose(cfg)
    witnesses=merger_witness(cfg)
    worst=0.;diag={}
    index=get_cache(cfg["prompt_source"])
    assert path_for("D01","out/orders.json")==R/cfg["orders"]
    orders=get(R/cfg["orders"])
    assert cfg["prompt_source"]==state_for("R01")[0].name and cfg["cache_run"] is None
    size=len(list(root.glob("attempt-001/shard-*/done.json")))
    seen={}; earlier={}
    last=cfg.get("repeat_parent")
    if last:
        parent,previous,state=state_for(last)
        assert state["status"]=="verified" and last in cfg["requires"]
        p=parent/"maps.json"
        assert sha(p)==get(parent/"review.json")["details"]["map_index"]
        earlier=get(p)
    counts=Counter()
    for i in range(size):
        w=folder(root,i)
        tasks=part(data,i,size)
        entries=list(readlines(w/"maps.jsonl"))
        done=get(w/"done.json")
        assert len(tasks)==len(entries)==done["images"]
        assert done["id_hash"]==digest([r["id"] for r in tasks])
        assert {str(w/name) for name in FILES}==set(done["files"])
        offsets=[0,0]
        with (w/FILES[0]).open("rb") as full,(w/FILES[1]).open("rb") as aux:
            for r,row in zip(tasks,entries,strict=True):
                sid=r["id"];key=product(r);n=orders[key]["n"]
                assert (row["id"],row["image"],row["key"],row["role"],row["n"])==(sid,r["sha256"],key,r["role"],n)
                assert sid not in seen and row["shard"]==i and row["aux"]["offset"]==offsets[1]
                b=unpack(aux,row["aux"],(FIELDS,576))
                assert np.all(b>=0) and np.all(b[:-2]<=2) and (b[-2]<=255).all() and (b[-1]<=2).all()
                offsets[1]=aux.tell()
                is_support=r["role"]=="support"
                assert set(row["merger_check"])==set(row["subsets"])
                assert 0<=row["roll_changed"]<=576 and row["roll_changed"]%2==0
                if is_support:
                    assert row["maxima"] is None and row["physical"]==0 and not row["subsets"]
                    cert=get(R/"bank"/key/"verified.json")
                    assert row["visual"]==cert["refs"][row["support_index"]]["visual_hash"]
                    assert cert["refs"][row["support_index"]]["id"]==sid
                    assert row["maps"] is None and row["template"] is None
                else:
                    assert row["maxima"]["offset"]==offsets[0]
                    a=unpack(full,row["maxima"],(n,WIDTH))
                    assert np.abs(a).max()<=1.001
                    all_maps=expand(a)
                    assert hashlib.sha256(all_maps.tobytes()).hexdigest()==row["maps"]
                    first=np.clip(a[0,2880:5184].reshape(576,4).max(1),-1.,1.)
                    assert hashlib.sha256(first.tobytes()).hexdigest()==row["template"]
                    assert row["visual"]==index[sid]["signature"]["visual_hash"] and row["support_index"] is None
                    assert row["cached"]==index[sid]["file"] and row["signature"]==digest(index[sid]["signature"])
                    assert row["physical"]==(0 if cfg["map_pool"]=="full" else 6*4)
                    assert 4*len(row["subsets"])==row["physical"]
                    if row["physical"]:
                        for kind in ("random","cover"):
                            order=orders[key]["methods"][kind]["order"]
                            for cap in (4,8,16):
                                ids=sorted(order[:cap])
                                sub=expand(a,ids)
                                mixed=middle_only(a,ids)
                                assert np.array_equal(mixed[0],all_maps[0]) and np.array_equal(mixed[1:],sub[1:])
                                name=f"{kind}_{cap}"
                                assert hashlib.sha256(mixed.tobytes()).hexdigest()==row["subsets"][name]
                                signature,visual=witnesses.pop((sid,name))
                                assert visual==row["visual"]
                                delta,peak=merger_difference(row["merger_check"][name],signature,sub[0])
                                worst=max(worst,peak)
                                counts.update(witnessed=1,merger_changed=delta,merger_cells=576)
                                values=diag.setdefault(name,dict(images=0,different=0,cells=0,changed=0,max_abs=0.))
                                values["images"]+=1
                                values["different"]+=int(delta>0)
                                values["cells"]+=576
                                values["changed"]+=delta
                                values["max_abs"]=max(values["max_abs"],peak)
                    offsets[0]=full.tell()
                assert row["short_checks"]==(0 if cfg["map_pool"]=="full" else 18)
                counts.update(physical=row["physical"],roll_changed=row["roll_changed"],short=row["short_checks"],support=int(is_support),
                              questions=int(not is_support))
                if sid in earlier:
                    old=earlier[sid]
                    for name in ("image","visual","maps","template","signature","nearest","roll_changed","n","key","role","support_index"):
                        assert old[name]==row[name],(sid,name)
                    if row["subsets"]:
                        assert old["subsets"]==row["subsets"]
                        assert old["merger_check"]==row["merger_check"]
                    for name in ("aux","maxima"):
                        if row[name] is not None:
                            assert old[name]["sha256"]==row[name]["sha256"],(sid,name)
                    counts.update(repeated=1)
                seen[sid]=row
        assert offsets==[(w/file).stat().st_size for file in FILES[:2]]
    assert set(seen)=={s["id"] for s in data} and counts["repeated"]==len(earlier)
    assert not witnesses and counts["witnessed"]*4==counts["physical"]
    put(root/"maps.json",seen)
    return dict(images=len(seen),map_index=sha(root/"maps.json"),map_checks=dict(counts),
                auxiliary=list(FEATURES),query_pool=cfg["map_pool"],merger_gap=worst,merger_control=diag)


class Evidence:
    def __init__(self,tag,*,full=True):
        from study import info
        self.root,f,s,_=info(tag)
        assert f["config"]["focus"]=="references" and (not full or f["config"]["map_pool"]=="full")
        path=self.root/"maps.json"
        assert sha(path)==get(self.root/"review.json")["details"]["map_index"]
        self.index=get(path)
        assert set(self.index)=={r["id"] for r in choose(f["config"])}
        self.handles={}

    def __enter__(self):
        return self

    def __exit__(self,*_):
        for f in self.handles.values():
            f.close()
        self.handles.clear()

    def read(self,record,*,full=False,shortcut=False):
        sid=record["id"]
        row=self.index[sid]
        assert (row["image"],row["role"],row["key"])==(record["sha256"],record["role"],product(record))
        assert full or shortcut
        results={}
        for k,needed,name,shape in ((0,full,"maxima",(row["n"],WIDTH)),(1,shortcut,"aux",(FIELDS,576))):
            if needed:
                path=folder(self.root,row["shard"])/FILES[k]
                if path not in self.handles:
                    self.handles[path]=path.open("rb")
                results[name]=unpack(self.handles[path],row[name],shape)
        return results
