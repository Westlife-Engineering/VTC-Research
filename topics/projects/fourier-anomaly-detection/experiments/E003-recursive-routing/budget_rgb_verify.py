"""R123. Bind independent requested-length calls to the R94 timeline and R109 task inputs."""
from collections import Counter

from control import R,E,sha,get,digest
from runio import product,rows,sha_tensor
from mosaic_verify import LEVELS
from budget_source import COMMON,SAME
from timing_budget_evidence import SMALL,check_library,check_request,match_path
from timing_path_budget import ARMS,FULL,check_quality,check_prefix,check_fit,expected_k
from verify_run import state_for,readlines


STAGE="budget_rgb"
DOC="records/R123.md"
PRIOR=["R01","R03","R69","R94","R109"]
CODE=["budget_rgb_worker.py","budget_rgb_verify.py","test_budget_rgb.py","stage_budget_online.py",
      "budget_online.py","BUDGET_ONLINE.md","test_budget_online.py","budget_clock.py","budget_source.py",
      "timing_path_budget.py","test_timing_path_budget.py","TIMING_PATH_BUDGET.md","timing_budget_evidence.py",
      "timing_path_overlap.py","timing_path_more.py","timing_paths.py","partition_verify.py","partition_check.py",
      "worker.py","reduced.py","refs.py","overlap_check.py","timing_schedule.py","overlap_path.py","online.py"]
COMMON_CODE=("frontend.py","simple_medoid.py","minimal.py","minimal.cpp","medoid_router.py",
             "route_arms.py","binary_gate.py","row_memory.py","row_subset.py")


def validate(cfg,frozen=None):
    assert cfg["stage"]==STAGE and cfg["round"]=="R123" and cfg["decision"]==DOC
    assert cfg["arms"]==ARMS and cfg["k"]==192 and cfg["size"]==672
    assert cfg["extension"]=="budget_online" and cfg["extensions"]==dict(dict.fromkeys(ARMS,"budget_online"),**{SMALL:"reduced"})
    assert cfg["cpu_parents"]==["D01","D22","G66","S109","D109j"] and set(CODE)<=set(cfg["code"])
    assert not any(cfg.get(k) for k in ("cache_run","write_cache","reuse_index"))
    prev,level=cfg["repeat_parent"],cfg["level"]
    assert (prev is None)==(level=="smoke") and cfg["requires"]==PRIOR+([prev] if prev else [])
    assert cfg["samples"]==LEVELS[level] and cfg["audit"]==(level!="complete")
    assert 1<=cfg["max_workers"]<=(6 if level=="smoke" else 8)
    check={"R94":(*COMMON_CODE,"overlap_path.py","online.py","mosaic_worker.py","overlap_verify.py","overlap_check.py"),
           "R109":(*COMMON_CODE,"budget_source.py"),"R03":("reduced.py","refs.py","route_arms.py","frontend.py")}
    if prev:
        check[prev]=(*CODE,*COMMON_CODE)
    for tag,files in check.items():
        root,f,s=state_for(tag)
        assert s["status"]=="verified" and sha(root/"review.json")==s["receipt"]
        ref=f["config"]
        assert all(cfg[k]==ref[k] for k in ("model","size","tf32","dtype","backend","readout"))
        if tag==prev:
            assert ref["level"]==("smoke" if level=="regression" else "regression")
            assert all(cfg[k]==ref[k] for k in ("stage","assets","decision","extensions","cpu_parents","arms"))
        if tag!="R109":
            assert set(ref["assets"])<=set(cfg["assets"])
        for key in files:
            assert f["code"][key]==(sha(E/key) if frozen is None else frozen["code"][key]),key


def target(arm,b):
    k=expected_k(arm,b)
    return FULL if k==192 else "b109_"+b+"72" if k==72 else arm


def compare(x,ref):
    assert x["branch"]==ref["branch"]
    assert all(x[k]==ref[k] for k in (*COMMON,*SAME,"id","yes","no"))
    if ref["arm"]!=FULL:
        assert ref["gate"]==x["branch"] and x["active_sha"]==ref["active_sha"]


def reference(tag,arms,ids):
    from study import select_paths
    result={}
    for path in select_paths([tag]):
        for r in readlines(path):
            if r["id"] in ids and r["arm"] in arms:
                k=(r["id"],r["arm"])
                assert k not in result
                result[k]=r
    assert len(result)==len(ids)*len(arms)
    return result


def check_product(record,audit):
    entries=record["library"]
    assert set(entries)==set(ARMS+([SMALL] if audit else []))
    for a,m in entries.items():
        check_library(a,record["product"],m)
    m=entries[ARMS[0]]
    assert all(entries[k]==m for k in ARMS)
    cold=m["cold"]
    base=m["resident_bytes"]+sum(cold[k] for k in ("normal","dist","legacy_stats"))
    assert record["execution_payload_bytes"]==base+(entries[SMALL]["resident_bytes"] if audit else 0)


def check(root,f):
    from partition_verify import load_prompt
    from worker import get_cache
    from study import select_paths
    cfg=f["config"]
    validate(cfg,f)
    audit=cfg["audit"]
    data=rows(cfg["samples"])
    ids={s["id"] for s in data}
    n=len(data)
    assert len(ids)==n==dict(smoke=6,regression=72,complete=12221)[cfg["level"]]
    cache=get_cache(state_for("R01")[0].name)
    truth=reference("R94",[FULL],ids)
    direct=reference("R109",["b109_H72","b109_L72","b109_Hnormal","b109_Lnormal"],ids)
    static=reference("R03",[SMALL],ids) if audit else {}
    prev={}
    if cfg["repeat_parent"]:
        for p in select_paths([cfg["repeat_parent"]]):
            for r in readlines(p):
                key=r["id"],r["arm"]
                assert key not in prev
                prev[key]=r
    repeats=len(prev)
    assert repeats==dict(smoke=0,regression=6,complete=72)[cfg["level"]]*len(ARMS)
    products={}
    counts=Counter()
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    seen=set()
    for i,file in enumerate(files):
        subset=sorted(data[i::len(files)],key=product)
        done=get(file.parent/"done.json")
        meta=file.parent/"products.jsonl"
        extra=file.parent/"static.jsonl"
        assert set(done["files"])=={str(file),str(meta)}|({str(extra)} if audit else set())
        assert done["arms"]==ARMS and done["images"]==len(subset) and done["audit"]==audit
        assert done["rows"]==done["primary_forwards"]==len(subset)*len(ARMS)
        assert done["audited_online"]==int(audit)*done["rows"] and done["static"]==int(audit)*len(subset)
        assert done["id_hash"]==digest([s["id"] for s in subset])
        keys=[]
        for record in readlines(meta):
            key=record["product"]
            keys.append(key)
            assert products.setdefault(key,record)==record
            check_product(record,audit)
        assert keys==sorted({product(s) for s in subset})
        log=readlines(file)
        extra_log=readlines(extra) if audit else iter(())
        for s in subset:
            sid,key=s["id"],product(s)
            assert sid not in seen
            seen.add(sid)
            metadata=products[key]["library"]
            full=truth.pop((sid,FULL))
            assert all(s[k]==full[k] for k in ("id","role","sha256"))
            assert cache[sid]["image"]==s["sha256"] and all(full[k]==v for k,v in cache[sid]["signature"].items())
            # One of the two dynamic policies must use all 192 rows on this image.
            q,_,_=load_prompt(sid,cache[sid])
            active=sha_tensor(q[full["selected"]])
            if audit:
                rr=next(extra_log)
                assert rr["arm"]==SMALL and rr["id"]==sid
                check_request(rr,metadata[SMALL],product=key)
                match_path(rr,static.pop((sid,SMALL)))
            outcomes={}
            for a in ARMS:
                r=next(log)
                assert r["arm"]==a and r["id"]==sid
                check_quality(r,metadata[a],audit=audit)
                check_fit(key,r,metadata[a])
                check_prefix(r,full)
                t=target(a,full["branch"])
                compare(r,full if t==FULL else direct[sid,t])
                if t==FULL:
                    assert r["active_sha"]==active
                point=(r["score"],r["position_hash"],r["active_sha"])
                assert outcomes.setdefault(r["k"],point)==point
                before=prev.pop((sid,a),None)
                assert before is None or before==r
                counts[r["k"]]+=1
            assert set(outcomes)=={72,84,180,192}
            for a in ("b109_L72","b109_H72","b109_Hnormal","b109_Lnormal"):
                del direct[sid,a]
        assert next(log,None) is next(extra_log,None) is None
    assert not (truth or static or direct or prev) and seen==ids
    assert counts=={72:2*n,84:n,180:n,192:n}
    return dict(images=n,predictions=5*n,primary_forwards=5*n,repeated=repeats,online_matches=5*n if audit else 0,
                parent_matches=5*n,active_checked=5*n,r03_direct=n if audit else 0,
                products=len(products),budgets={str(k):v for k,v in counts.items()})
