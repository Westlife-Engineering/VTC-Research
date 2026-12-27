"""R138 and TA11. Match the original intervention and the actual packed clock path."""
import math

from control import E, get, sha, digest
from runio import product, rows
from verify_run import state_for, readlines
from timing_verify import match
import mask_checks
import packed_checks as pc
import packed_plan as p
from stage_packed import PRIOR, SHARED, CLOCK, WORKER, STAGE, LEVELS


def validate(cfg,frozen=None):
    clock = cfg["stage"]=="latency"
    prev,level = cfg["repeat_parent"],cfg["level"]
    assert clock == (level=="latency")
    assert cfg["stage"] == ("latency" if clock else STAGE)
    assert cfg["k"]==192 and cfg["size"]==672 and not cfg["extension"] and cfg["extensions"]==p.EXT
    assert not any(cfg.get(k) for k in ("cache_run","write_cache","reuse_index"))
    assert cfg["requires"]==PRIOR+([prev] if prev else []) and bool(prev)==(level!="smoke")
    assert set(SHARED+(CLOCK if clock else WORKER))<=set(cfg["code"])
    assert not {"mask_clock.py","budget_clock.py"}.intersection(cfg["code"])
    if clock:
        assert cfg["samples"]==["latency_warm","latency_A"] and cfg["pool"]=="latency_A"
        assert cfg["arms"]==p.ARMS and cfg["decision"]==p.CLOCK and cfg["quality"]==p.parents(prev)
        assert not cfg["audit"] and cfg["cache"]=="pinned_host" and cfg["max_workers"]==1
        assert cfg["passes"]==2 and cfg["warmup"]==10 and not cfg.get("rejected_devices")
        assert cfg["health_policy"]=="paired-events-v1" and len(set(cfg["device_priority"]))==8
        assert cfg["device_priority"]==state_for("TA10")[1]["config"]["device_priority"]
        assert not cfg["frozen_scales"] and not cfg["targets"] and cfg["cpu_parents"]==p.CPU+["S138","D138j"]
        from study import info
        for key in ("S138","D138j"):
            _,meta,_,_=info(key)
            assert prev in meta["config"]["parents"]
    else:
        assert cfg["samples"]==LEVELS[level] and cfg["round"]=="R138" and cfg["decision"]==p.DOC
        assert cfg["arms"]==p.QUALITY and cfg["quality"]==p.NATIVE and cfg["cpu_parents"]==p.CPU
        assert cfg["audit"]==(level!="complete") and 1<=cfg["max_workers"]<=(6 if level=="smoke" else 8)
    for name in cfg["requires"]:
        root,f,s=state_for(name)
        assert s["status"]=="verified" and sha(root/"review.json")==s["receipt"]
        src=f["config"]
        assert all(src[k]==cfg[k] for k in ("model","backend","size","k","readout","dtype","tf32"))
        if name==prev:
            assert src["stage"]==STAGE and src["level"]==dict(regression="smoke",complete="regression",
                                                              latency="complete")[level]
            n = dict(regression=6,complete=72,latency=12221)[level]
            proof=get(root/"review.json")["details"]
            assert proof["images"]==n and proof["predictions"]==n*len(p.BASE)
            assert proof["local_checks"]==(0 if clock else 28*n*len(p.BASE))
            for k in SHARED+([] if clock else WORKER):
                assert f["code"][k]==(frozen["code"][k] if frozen else sha(E/k)),k
        elif name=="TA10":
            assert src["stage"]=="latency" and src["pool"]=="latency_A"
            for k in ("mask_reuse.py","mask_checks.py","online.py","overlap_path.py","reduced.py","frontend.py"):
                assert f["code"][k]==(frozen["code"][k] if frozen else sha(E/k)),k
        else:
            assert src["samples"]==LEVELS["complete"] and not src["audit"]
            assert {a for a,t in p.NATIVE.items() if t==name}<=set(src["arms"])


def controls(ids):
    """Historical dense implementations verified against TA10 reuse."""
    from study import select_paths
    out = {}
    for name in PRIOR[:3]:
        for path in select_paths([name]):
            for r in readlines(path):
                a,sid=r["arm"],r["id"]
                if p.NATIVE.get(a)==name and sid in ids:
                    assert (sid,a) not in out
                    out[sid,a]=r
    assert len(out)==len(ids)*len(p.BASE)
    return out


def drift(info):
    from packed_window import check_receipt
    check_receipt(info,audit=True)
    result=[]
    for r in info["drift"]:
        for pair,item in (("packed_dense",r),("packed_fp64",r["packed_fp64"]),("dense_fp64",r["dense_fp64"])):
            if item is not None:
                assert item["finite"] and 0 <= item["l2_relative"] <= .02, (r["layer"],pair,item)
                result.append((pair,item["l2_relative"],item["max_abs"],item["n_changed"]))
    assert len(result)==32
    return result


def audit_row(row,meta,ref,key):
    a,name = row["arm"],p.base(row["arm"])
    z = row["check"]
    assert set(z)=={"parent","parent_hidden","restored","audited","audited_hidden","attention"}
    t = {k:row[k] for k in ("id","role","sha256")}
    dense = dict(z["parent"])
    mask_checks.check_receipt(dense.pop("mask_record"),"reuse")
    assert z["restored"]==digest(dense)
    old = dict(dense,arm=name,**t)
    match(old,ref)
    pc.full.check_request(old,meta,product=key)
    pc.full.match_path(old,ref)
    assert len(z["parent_hidden"])==64
    if name=="Full":
        assert z["parent_hidden"]==old["visual_hash"]
    q = pc.unwrap(pc.quality_view(row))
    assert q.pop("arm")==name and a==p.packed(name)
    for key in t:
        assert q.pop(key)==t[key]
    assert z["audited"]==digest(q) and z["audited_hidden"]==row["active_sha"]
    return drift(z["attention"])


def check_image(s,group,library,truth,previous,audit,errors,changed):
    from worker import mask_evidence
    assert [r["arm"] for r in group]==p.QUALITY
    assert len({r["visual_hash"] for r in group})==1
    for r in group:
        a,sid = r["arm"],s["id"]
        name = p.base(a)
        meta = library[name]
        old=truth.pop((sid,name))
        assert all(s[k]==r[k] for k in ("sha256","id","role"))
        assert all(r[k]==old[k] for k in pc.INPUT)
        assert r["grid"]==[24,24] and r["n"]==576 and r["text_rows"]==37
        assert r["score"]==r["yes"]-r["no"] and math.isfinite(r["score"]) and max(r["yes"],r["no"])<=0
        assert r["k"]==(576 if name=="Full" else 192)
        assert len(r["selected"])==(0 if name=="Full" else 192)
        assert r["selected"]==sorted(set(r["selected"])) and all(type(j) is int and 0<=j<576 for j in r["selected"])
        assert all(r[k]==v for k,v in mask_evidence(s,r["selected"]).items())
        for k in ("position_hash","visual_hash","active_sha"):
            assert len(r[k])==64 and int(r[k],16)>=0
        if name=="Full":
            assert r["position_hash"]==r["position_hash_full"] and r["bank_bytes"]==0
            assert r["active_sha"]==r["visual_hash"]
        if r["selected"]==old["selected"]:
            assert r["position_hash"]==old["position_hash"]
        pc.check_request(pc.quality_view(r),meta,product=product(s))
        changed[name]+=int(r["visual_hash"]!=old["visual_hash"])
        if (sid,a) in previous:
            before=previous.pop((sid,a))
            assert digest(dict(before,check=None))==digest(dict(r,check=None))
        if audit:
            for pair,rel,abs_,n in audit_row(r,meta,old,product(s)):
                d=errors.setdefault(pair,dict(count=0,relative=0.,absolute=0.,changed=0))
                d.update(count=d["count"]+1,relative=max(rel,d["relative"]),
                         absolute=max(abs_,d["absolute"]),changed=d["changed"]+n)
        else:
            assert r["check"] is None


def check(root,f):
    from study import select_paths
    cfg=f["config"]
    validate(cfg,f)
    data=rows(cfg["samples"])
    n=len(data)
    assert n==dict(smoke=6,regression=72,complete=12221)[cfg["level"]]
    truth=controls({s["id"] for s in data})
    previous={}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for r in readlines(path):
                k=r["id"],r["arm"]
                assert k not in previous
                previous[k]=r
    repeat=len(previous)
    assert repeat=={"smoke":0,"regression":6,"complete":72}[cfg["level"]]*3
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    meta,errors,changed={},{},{a:0 for a in p.BASE}
    calls=0
    for i,path in enumerate(files):
        part=sorted(data[i::len(files)],key=product)
        m=path.parent/"products.jsonl"
        d=get(path.parent/"done.json")
        assert set(d["files"])=={str(m),str(path)} and d["arms"]==p.QUALITY
        assert d["images"]==len(part) and d["rows"]==3*len(part)
        assert d["primary_forwards"]==d["rows"]*(4 if cfg["audit"] else 1)
        assert d["id_hash"]==digest([r["id"] for r in part])
        seen=[]
        for z in readlines(m):
            name=z["product"]
            seen.append(name)
            assert meta.setdefault(name,z)==z
            mask_checks.preflight_evidence(z["identity"])
            assert set(z["library"])==set(p.BASE)
            for a,q in z["library"].items():
                pc.check_library(p.packed(a),name,q)
            assert z["execution_payload_bytes"]>=max(q["resident_bytes"] for q in z["library"].values())>0
        assert seen==sorted({product(s) for s in part})
        stream=readlines(path)
        for s in part:
            check_image(s,[next(stream) for _ in p.QUALITY],meta[product(s)]["library"],truth,
                        previous,cfg["audit"],errors,changed)
        assert next(stream,None) is None
        calls+=d["primary_forwards"]
    assert not truth and not previous and len(set(changed.values()))==1
    local=errors.get("packed_dense",{}).get("count",0)
    assert local==n*3*28*int(cfg["audit"])
    return dict(images=n,products=len(meta),predictions=3*n,primary_forwards=calls,repeated=repeat,
                visual_changed=changed,local_checks=local,numeric=errors)
