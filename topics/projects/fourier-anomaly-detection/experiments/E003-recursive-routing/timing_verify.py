"""Check actual order, fields, paired outputs, independent predictions and device provenance."""
from __future__ import annotations
from collections import defaultdict,Counter
import math
import statistics
from pathlib import Path
from control import E,R,sha,get,digest,put
from verify_run import readlines,state_for
from runio import rows,product
from health import verify
from timing_schedule import SIZES,edge,sequence,choose_scale
from timing_paths import match_path
import cadence

COMPARE=("sha256","visual_hash","position_hash_full","ids_hash","mask_hash","grid","n","text_rows",
         "k","selected","position_hash","yes","no","score","branch","action","x","steps")
OPTIONAL=("signals","r","original_r","tracks","prefix","search_n","risk_n","bank_signature")


def match(a,b):
    for key in COMPARE+OPTIONAL:
        if key in COMPARE or key in a or key in b:
            assert a[key]==b[key],(a["arm"],a["id"],key)


def check_row(r,source,j,arm,k):
    assert (r["arm"],r["pass_id"],r["id"])==(arm,j,source["id"])
    assert (r["sha256"],r["role"])==(source["sha256"],source["role"])
    assert math.isfinite(r["score"]) and r["score"]==r["yes"]-r["no"]
    size=edge(arm)//28
    assert r["grid"]==[size,size] and r["n"]==size*size and r["text_rows"]==37
    idx=r["selected"]
    assert (arm in SIZES)==(not idx) and r["k"]==(k if idx else size*size)
    if idx:
        assert len(idx)==k and idx==sorted(set(idx)) and 0<=idx[0]<=idx[-1]<r["n"]
    else:
        assert r["bank_bytes"]==0 and r["position_hash"]==r["position_hash_full"]
    for key in ("position_hash_full","ids_hash","mask_hash","visual_hash","position_hash"):
        assert len(r[key])==64 and int(r[key],16)>=0
    assert isinstance(r["branch"],str) and r["action"] and not r.get("search_reused",False)
    assert 0<r["ms"]==(r["end_ns"]-r["start_ns"])/1_000_000
    assert 0<r["peak_bytes"]<=r["reserved_bytes"] and 0<=r["bank_bytes"]<=r["all_products_bytes"]


def match_quality(cfg,bykey,matcher=match_path):
    """Strictly post-hoc. The timing worker cannot see any image prediction."""
    from study import select_paths
    sources=cfg["quality"]
    assert set(sources)==set(cfg["arms"]) and set(sources.values())<=set(cfg["requires"])
    verified=set()
    for name in sorted(set(sources.values())):
        files=select_paths([name],scope=cfg) if cfg["pool"]=="latency_B" else select_paths([name])
        for file in files:
            for r in readlines(file):
                key=(r["id"],r["arm"])
                if sources.get(r["arm"])!=name or key not in bykey:
                    continue
                assert key not in verified
                match(r,bykey[key])
                if cfg["pool"]=="latency_B":
                    from confirmation_verify import match_timing
                    match_timing(bykey[key],r)
                else:
                    assert r["role"]=="A"
                    matcher(bykey[key],r)
                verified.add(key)
    assert verified==set(bykey)
    return len(verified)


def scale_gaps(links,times):
    results={}
    for method,ref in links.items():
        neighbor=ref["chosen"]
        target=statistics.median(times[method])
        other=statistics.median(times[neighbor])
        close=abs(other/target-1)<=.05+1e-12
        results[method]=dict(frozen=ref,actual_relative=other/target,within_five_percent=close,
                             matched=bool(close and ref["matched"]))
    return results


def check_timing(root,f):
    cfg=f["config"]
    assert all(sha(E/s)==h for s,h in f["code"].items())
    assert cfg["max_workers"]==1 and cfg["stage"]=="latency" and cfg["cache"]=="pinned_host"
    assert not (root/"interference.jsonl").exists()
    split="B" if cfg["pool"]=="latency_B" else "A"
    if split=="B":
        from confirmation_gate import verified_rows,sequence as plan_order
        data=verified_rows("latency_B",cfg)
    else:
        plan_order=sequence
        data=rows([cfg["pool"]])
    warm=rows(["latency_warm"])
    arms=cfg["arms"]
    items={s["id"]:s for s in warm+data}
    order=list(plan_order(arms,warm,data,cfg["pool"]))
    plan=[(j,sid,arm) for j,sid,cycle in order for arm in cycle]
    work=root/"attempt-001/shard-00"
    setup=get(work/"setup.json"); done=get(work/"done.json")
    assert done["plan"]==setup["plan"]==digest(plan)
    assert done["id_hash"]==digest([s["id"] for s in data])
    assert done["warm"]==10*len(arms) and done["images"]==len(data) and done["arms"]==arms
    assert done["rows"]==2*len(data)*len(arms)
    meta=get(work/"launch.json"); uid=meta["card"]["uuid"];pid=get(work/"pid.json")["pid"]
    assert setup["pid"]==pid and setup["uuid"]==uid and "RTX 3090" in setup["device"]
    assert set(setup["library"])==set(arms) and len(setup["cpu"])==8
    more = None
    overlap="timing_path_overlap.py" in cfg["code"] and cfg.get("development")!="TA03"
    variable="budget_clock.py" in cfg["code"]
    packed="packed_clock.py" in cfg["code"]
    masked=packed or "mask_clock.py" in cfg["code"]
    depth = "depth_clock.py" in cfg["code"]
    specialized = masked or depth
    if depth:
        assert overlap and not (variable or masked) and split=="A" and cfg["pool"]=="latency_A"
        from stage_depth_clock import validate as validate_depth_clock
        import depth_timing as more
        validate_depth_clock(cfg)
        more.check_setup(setup,arms)
    elif packed:
        assert overlap and not variable and split=="A" and cfg["pool"]=="latency_A"
        from packed_verify import validate as validate_packed
        import packed_checks as more
        validate_packed(cfg,f)
        more.check_setup(setup)
    elif masked:
        assert overlap and not variable and split=="A" and cfg["pool"]=="latency_A"
        from mask_audit_verify import validate as validate_mask
        import mask_checks as more
        validate_mask(cfg,f)
        more.check_setup(setup)
    elif variable:
        assert overlap and "timing_budget_evidence.py" in cfg["code"]
        import timing_budget_evidence as more
    elif overlap:
        import timing_path_overlap as more
    elif "timing_path_more.py" in cfg["code"]:
        import timing_path_more as more
    matcher = more.match_path if more else match_path
    for arm,v in setup["library"].items():
        assert set(v)=={product(s) for s in items.values()}
        if more:
            for name,metadata in v.items():
                more.check_library(arm,name,metadata)
        assert setup["resident_bytes"][arm]==sum(u["resident_bytes"] for u in v.values())
        assert all(u["resident_bytes"]==u["tensor_bytes"]+u["statistic_bytes"] for u in v.values())
    readings=list(readlines(work/"health.jsonl"))
    health=verify(readings,uid,pid,expected_requests=len(plan),policy=cfg.get('health_policy'))
    pacing=cadence.verify(readings,cfg)
    assert health==get(work/"health.json") and done["health"]==sha(work/"health.json")
    assert health["index"]==meta["card"]["index"]
    records=list(readlines(work/"warm.jsonl"))
    assert len(records)==done["warm"]
    records.extend(readlines(work/"timings.jsonl"))
    bykey={};warmkey={};prompt={}; times=defaultdict(list); transfers=defaultdict(list); peak=defaultdict(int)
    for i,(r,(j,sid,arm)) in enumerate(zip(records,plan,strict=True)):
        assert r["request"]==i and r["pid"]==pid and r["uuid"]==uid
        assert (r["before"],r["after"])==(2*i+1,2*i+2)
        assert readings[2*i+1]["mono_ns"]<=r["start_ns"]<r["end_ns"]<=readings[2*i+2]["mono_ns"]
        k=more.expected_k(arm,r["branch"],cfg["k"]) if variable else cfg["k"]
        (more.check_row if specialized else check_row)(r,items[sid],j,arm,k)
        assert r["all_products_bytes"]==setup["resident_bytes"][arm]
        live=setup["library"][arm][product(items[sid])]
        assert r["bank_bytes"]<=live["tensor_bytes"]
        if overlap:
            more.check_request(r,live,product=product(items[sid]),split=split)
        elif more:
            more.check_request(r,live)
        if live["tensor_bytes"]:
            assert r["bank_bytes"]>0
        sig=[r[x] for x in ("visual_hash","position_hash_full","ids_hash","mask_hash")]
        if packed:
            assert prompt.setdefault((sid,edge(arm)),sig[1:])==sig[1:]
            assert prompt.setdefault((sid,edge(arm),arm.split("__")[0]),sig)==sig
        else:
            assert prompt.setdefault((sid,edge(arm)),sig)==sig
        if j<0:
            assert (sid,arm) not in warmkey
            warmkey[sid,arm]=r
            continue
        key=(sid,arm)
        if j==0:
            assert key not in bykey
            bykey[key]=r
        else:
            match(r,bykey[key])
            if overlap:
                matcher(r,bykey[key],repeat=True,split=split)
            else:
                matcher(r,bykey[key],repeat=True)
            assert bykey[key]["bank_bytes"]==r["bank_bytes"]
        times[arm].append(r["ms"])
        transfers[arm].append(r["bank_bytes"])
        peak[arm]=max(peak[arm],r["peak_bytes"])
    assert len(bykey)==len(data)*len(arms)
    if variable or specialized:
        assert len(warmkey)==len(warm)*len(arms)
        more.check_same(warmkey,arms)
    if overlap:
        more.check_same(bykey,arms)
    verified=0
    if cfg["pool"]=="scale":
        selection=choose_scale(times,cfg["targets"])
    else:
        assert cfg["pool"]=="latency_"+split
        verified=more.match_quality(cfg,bykey) if specialized else match_quality(cfg,bykey,matcher)
        selection=scale_gaps(cfg.get("frozen_scales",{}),times)
    summary=dict(scale=selection,health=health,cadence=pacing,products=len(set(product(s) for s in data)),
                 peak=dict(peak),paired=len(bykey),quality_matches=verified,
                 resident=setup["resident_bytes"],physical_payload_bytes=setup["execution_payload_bytes"],
                 timings={a:dict(p50=statistics.median(t),ms_min=min(t),ms_max=max(t),observed=len(t),
                                 transfer_min=min(transfers[a]),transfer_max=max(transfers[a]),
                                 transfer_mean=statistics.mean(transfers[a])) for a,t in times.items()})
    put(root/"summary.json",summary)
    return dict(images=len(data),per_arm=len(data)*2,warm=done["warm"],quality_matches=verified,
                responses=done["rows"],request_peak_bytes=max(peak.values()),health=done["health"],
                time_summary=sha(root/"summary.json"),timing_pool=cfg["pool"],paired_repeat_matches=len(bykey))
