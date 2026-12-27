"""CPU acceptance on closed attempts. A sealed confirmation has one guarded read."""
from __future__ import annotations
from collections import Counter,defaultdict
import gzip
import json
import math
from pathlib import Path
import subprocess as sp
import sys
import time

from control import E,R,ROOT,sha,get,put,now,append,digest,disks,lock,holding,occupied
from launch import TASKS,FROZEN,TOOLPY,BASE
from runio import rows,grouped,product


def state_for(name):
    f=get(FROZEN/(name+".json")); root=TASKS/f["run_id"]
    assert f==get(root/"frozen.json") and sha(root/"sources.tar.gz")==f["snapshot"]
    return root,f,get(root/"state.json")


def readlines(p):
    with Path(p).open("rb") as lines:
        for line in lines:
            yield json.loads(line)


def inspect_run(root,f,st):
    assert st["status"] in ("needs-review","verified")
    if st["status"]=="needs-review":
        assert all(sha(E/s)==h for s,h in f["code"].items()),"code drift before acceptance"
    shards=sorted(root.glob("attempt-001/shard-*/done.json"))
    assert len(shards)==len(st["workers"]) and 0<len(shards)<=f["config"]["max_workers"]
    assert len({w["card"]["uuid"] for w in st["workers"]})==len(shards)
    logs={}
    for i,path in enumerate(shards):
        a=get(path); worker=st["workers"][i]
        assert (a["run_id"],a["shard"],a["n"])==(root.name,i,len(shards))
        assert worker["rc"]==0 and a["peak_bytes"]>0 and worker["seconds"]>0
        assert get(path.parent/"pid.json")["pid"]==worker["pid"]
        assert get(path.parent/"launch.json")["card"]["uuid"]==worker["card"]["uuid"]
        assert get(path.parent/"first.json")["count"]==1
        for name,meta in a["files"].items():
            file=Path(name)
            assert R in file.resolve().parents and meta["bytes"]==file.stat().st_size and meta["sha256"]==sha(file)
        for key in ("done.json","first.json","progress.json","stdout.log","pid.json","launch.json"):
            log=path.parent/key
            logs[str(log.relative_to(root))]=sha(log)
    put(root/"audit_files.json",logs)
    return dict(shards=len(shards),peak_bytes=max(get(p).get("peak_run_bytes",get(p)["peak_bytes"]) for p in shards),
                files_hash=sha(root/"audit_files.json"),telemetry=sha(root/"telemetry.jsonl")
                if (root/"telemetry.jsonl").exists() else None,workers=[w["card"]["index"] for w in st["workers"]],
                gpu_hours=st["gpu_hours"],interference=(root/"interference.jsonl").exists())


def check_banks(root,f):
    from support import check_refs, validate,receipt
    from bank.assets import legacy_constants
    group=check_refs()
    cpu=get(R/"bank/certified.json")
    assert set(cpu["products"])==set(group)
    assert get(TASKS/cpu["run_id"]/"frozen.json")["parent"]==root.name
    outputs={}
    for key,refs in group.items():
        v=validate(key)
        assert [x["id"] for x in v["refs"]]==[x["id"] for x in refs]
        assert [x["image"] for x in v["refs"]]==[x["sha256"] for x in refs]
        folder=receipt(key).parent
        normal=sha(folder/"normal.npy")
        assert normal==cpu["products"][key]==legacy_constants()[key]["normal_sha"]
        outputs[key]=dict(stamp=sha(receipt(key)),normal=normal,images=len(refs),fields=len(v["fields"]),
                          bytes=sum(x["size"] for x in v["files"].values()),files=v["files"])
    got=[p for file in root.glob("attempt-001/*/done.json") for p in get(file)["products"]]
    assert sorted(got)==sorted(outputs)
    put(root/"products.json",outputs)
    return dict(products=len(outputs),images=sum(x["images"] for x in outputs.values()),
                verified_fields=sum(x["fields"] for x in outputs.values()), normal_sha_matches=len(outputs),
                bytes=sum(x["bytes"] for x in outputs.values()), banks=sha(root/"products.json"),cpu=cpu["run_id"])


def check_quality(root,f):
    from historical import compare,ARMS
    from worker import balanced,mask_evidence
    from frontend import cache_path
    samples=rows(f["config"]["samples"])
    cfg=f["config"]; arms=cfg["arms"]
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    historical=[];seen=set();traces=defaultdict(Counter)
    reuse=Counter(); cache={}; counts=Counter(); totals=0; primary=0
    indexed=None; imported=Counter()
    if cfg.get("reuse_index"):
        from reuse import Reader
        from study import path_for
        db=cfg["reuse_index"]
        assert path_for(db["tag"],"out/readouts.sqlite")==R/db["path"]
        indexed=Reader(db["path"],db["sha"],source_run=db["source"])
    for i,file in enumerate(files):
        subset=balanced(samples,i,len(files))
        done=get(file.parent/"done.json")
        assert done["id_hash"]==digest([s["id"] for s in subset]) and done["images"]==len(subset)
        assert done["rows"]==len(subset)*len(arms) and done["arms"]==arms
        assert done["audit"]==cfg["audit"] and done["cache"]==cfg["write_cache"]
        predictions=readlines(file)
        for s in subset:
            sid=s["id"]
            assert sid not in seen
            seen.add(sid)
            same_input={}; found={}
            for arm in arms:
                p=next(predictions)
                assert (p["id"],p["arm"],p["role"],p["sha256"])==(sid,arm,s["role"],s["sha256"])
                assert p["n"]==576 and p["grid"]==[24,24] and p["text_rows"]==37
                assert p["score"]==p["yes"]-p["no"] and math.isfinite(p["score"])
                if arm in ("P61-160510","merger-only"):
                    assert p["branch"] in ("L","B","U")
                    assert (p["branch"]=="U")==(p["x"] is not None)
                k=0 if arm=="Full" else cfg["k"]
                selected=p["selected"]
                assert selected==sorted(set(p["order"])) and len(selected)==len(p["order"])==k
                assert p["k"]==(k or 576) and (not k or 0<=selected[0]<=selected[-1]<576)
                assert all(p[k]==v for k,v in mask_evidence(s,selected).items())
                sig={key:p[key] for key in ("visual_hash","position_hash_full","ids_hash","mask_hash")}
                if not same_input:
                    same_input=sig
                assert same_input==sig
                for k1 in (*sig,"position_hash"):
                    assert len(p[k1])==64
                eq=(p["score"],p["yes"],p["no"],p["position_hash"],tuple(selected))
                source=p["readout_arm"]
                if source.startswith("@R01/"):
                    assert indexed is not None and cfg["cache_run"]==db["source"]
                    signature={k:p[k] for k in (*sig,"n","text_rows","grid")}
                    parent,answer=indexed.lookup(sid,signature,selected)
                    assert source=="@R01/"+parent and all(p[k]==v for k,v in answer.items())
                    imported[arm]+=1
                elif source!=arm:
                    assert source in found and found[source]==eq
                    reuse[arm]+=1
                else:
                    primary+=1
                found[arm]=eq
                if arm in ARMS and (cfg["k"]==192 or arm=="Full"):
                    historical.append({k:p[k] for k in ("id","arm","score","action","x","branch","maps_sha") if k in p})
                traces[arm][f'{p["branch"]}/{p["action"]}']+=1
                counts[arm]+=1
                totals+=1
        assert next(predictions,None) is None
        if cfg["write_cache"]:
            lines=readlines(file.parent/"cache.jsonl")
            for s,cc in zip(subset,lines,strict=True):
                assert s["id"]==cc["id"] and s["sha256"]==cc["image"]
                assert sha(cache_path(cc["id"]))==cc["file"]
                cache[cc["id"]]=cc
    checks={}
    if indexed is not None:
        indexed.close()
        checks["reused_parent"]=dict(imported)
    if cfg.get("check_arms"):
        from arm_checks import audit
        checks.update(audit(root,f))
    assert set(counts.values())=={len(samples)} and seen=={s["id"] for s in samples}
    assert primary==sum(get(file.parent/"done.json")["primary_forwards"] for file in files)
    reg=compare(samples,historical) if historical else None
    if reg:
        put(root/"historical.json",reg)
        assert reg["ok"],str(reg)[:2500]
    if cache:
        assert set(cache)==seen
        put(root/"cache_index.json",cache)
    return dict(images=len(seen),predictions=totals,primary_forwards=primary,
                history_match=reg["checked"] if reg else 0,history_sha=sha(root/"historical.json") if reg else None,
                branches=traces,reused=reuse,**checks,cache_index=sha(root/"cache_index.json") if cache else None)


def closed_review(name,root,f,st):
    assert st["status"]=="verified" and st["receipt"]==sha(root/"review.json")
    doc=get(root/"review.json")
    v=doc["details"]
    assert doc["verifier"]==f["code"]["verify_run.py"]
    assert v["name"]==name and v["run_id"]==root.name==st["run_id"]==f["run_id"]
    assert v["hash"]==f["config_hash"] and v["files_hash"]==sha(root/"audit_files.json")
    return v


def accept(name):
    root,f,st=state_for(name)
    with lock("timing",shared=True), lock("review-"+name):
        if name in ("CB01q","CB01t","CB01tr"):
            # Recover a completed acceptance after a registration interruption without
            # re-opening an input or looking at the actual predictions a second time.
            import confirmation_gate as gate
            root,f,st=state_for(name)
            seal=gate.bundle()
            gate.member(seal,f["config"])
            assert f["config_hash"]==digest(f["config"])==seal["configs"][name]
            assert f["assets"]==seal["assets"] and f["environment"]==seal["environment"]
            if st["status"]=="verified":
                return closed_review(name,root,f,st)
            gate.check(f["config"])
        details=inspect_run(root,f,st)
        kind=f["config"]["stage"]
        if kind=="support":
            result=check_banks(root,f)
        elif kind=="inference":
            result=check_quality(root,f)
        elif kind=="audit":
            from map_store import verify_maps
            result=verify_maps(root,f)
        elif kind=="row_audit":
            from row_verify import check as check_rows
            result=check_rows(root,f)
        elif kind=="width_audit":
            from width_verify import check as check_width
            result=check_width(root,f)
        elif kind=="corner_audit":
            from corner_verify import check as check_corner
            result=check_corner(root,f)
        elif kind=="mosaic":
            from mosaic_verify import check as check_mosaic
            result=check_mosaic(root,f)
        elif kind=="partition":
            from partition_verify import check as check_partition
            result=check_partition(root,f)
        elif kind=="directed":
            from directed_verify import check as check_directed
            result=check_directed(root,f)
        elif kind=="origin":
            from origin_verify import check as check_origin
            result=check_origin(root,f)
        elif kind=="geometry":
            from geometry_verify import check as check_geometry
            result=check_geometry(root,f)
        elif kind=="overlap":
            from overlap_check import check as check_overlap
            result=check_overlap(root,f)
        elif kind=="budget":
            from budget_verify import check as check_budget
            result=check_budget(root,f)
        elif kind=="budget_rgb":
            from budget_rgb_verify import check as check_budget_rgb
            result=check_budget_rgb(root,f)
        elif kind=="mask_audit":
            from mask_audit_verify import check as check_mask
            result=check_mask(root,f)
        elif kind=="carrier":
            from carrier_verify import check as check_carrier
            result=check_carrier(root,f)
        elif kind=="resolution_bank":
            from resolution_assets import check as check_bank
            result=check_bank(root,f)
        elif kind=="resolution":
            from resolution_verify import check as check_resolution
            result=check_resolution(root,f)
        elif kind=="angular":
            from angular_verify import check as check_angular
            result=check_angular(root,f)
        elif kind=="propagation":
            from propagation_verify import check as check_propagation
            result=check_propagation(root,f)
        elif kind=="anchor_mix":
            from anchor_mix_verify import check as check_mix
            result=check_mix(root,f)
        elif kind=="anchor_dose":
            from anchor_dose_verify import check as check_dose
            result=check_dose(root,f)
        elif kind=="depth":
            from depth_verify import check as check_depth
            result=check_depth(root,f)
        elif kind=="packed_exchange":
            from packed_swap_verify import check as check_packed_swap
            result=check_packed_swap(root,f)
        elif kind=="phase_grid":
            from phase_verify import check as check_phase
            result=check_phase(root,f)
        elif kind=="packed_query":
            from packed_verify import check as check_packed
            result=check_packed(root,f)
        elif kind=="confirmation":
            from confirmation_verify import check as check_confirmation
            result=check_confirmation(root,f)
        elif kind=="resize":
            from resize_worker import check_resize
            result=check_resize(root,f)
        elif kind=="latency":
            from timing_verify import check_timing
            result=check_timing(root,f)
        else:
            raise KeyError(kind)
        v=dict(**details,**result,name=name,run_id=root.name,hash=f["config_hash"])
        if st["status"]=="verified":
            assert get(root/"review.json")["details"]==v
        else:
            put(root/"review.json",dict(utc=now(),details=v,verifier=sha(__file__),cache_index=v.get("cache_index")))
            st.update(status="verified",receipt=sha(root/"review.json"),reviewed=now())
            put(root/"state.json",st)
            with lock("registration",wait=True):
                if get(R/"state/active.json")["run_id"]==root.name:
                    put(R/"state/active.json",st)
        print(name,"verified",json.dumps(v,ensure_ascii=False)[:1350],flush=True)
    return v


def uri(path):
    return "ssh://gpu41"+str(path)


def register_record(root,record):
    file=root/"register.json"
    if file.exists():
        assert get(file)==record
    else:
        put(file,record,new=True)
    sp.run([TOOLPY,"-B",str(ROOT/"tools/register_run.py"),"--topic","fourier-anomaly-detection",
            "--experiment","E003","--record",str(file)],check=True,cwd=ROOT)


def common(f,root):
    split=get(E/"configs/split/lock.json")
    return dict(run_id=root.name,experiment_id="E003",artifact_uri=uri(root),git_commit=f["head"],
                model_revision=BASE,environment=dict(assets=f["environment"],packages=sha(R/"provenance/pip.freeze"),
                path=uri(R/"provenance"),python="3.10.18",torch="2.4.1+cu121",transformers="4.49.0"),
                dataset_revision={k:v["input_sha256"] for k,v in split["datasets"].items()})


def register(name):
    root,f,s=state_for(name)
    cfg=f["config"]
    status={"verified":"passed","failed":"failed","incomplete":"incomplete"}[s["status"]]
    files=["frozen.json","state.json","sources.tar.gz","worktree.patch","git.txt"]
    if status=="passed":
        assert s["receipt"]==sha(root/"review.json")
        files.extend(["review.json","audit_files.json"])
    if name=="CB01t" and (root/"attempt-001/shard-00/error.json").exists():
        files.append("attempt-001/shard-00/error.json")
    if (root/"telemetry.jsonl").exists():
        files.append("telemetry.jsonl")
    evidence=[dict(uri=uri(root/file),retention="key",state="available",
                   sha256=sha(root/file),size_bytes=(root/file).stat().st_size) for file in files]
    review=get(root/"review.json")["details"] if status=="passed" else {}
    record=dict(**common(f,root),parent_run_ids=f["parent_run_ids"],kind="evaluation" if cfg["stage"]=="latency" else "inference",
                config_hash=f["config_hash"],command=f["command"],working_tree_hash=f["snapshot"],
                snapshot_uri=uri(root/"sources.tar.gz"),hardware=dict(host="gpu41",model="RTX 3090",
                devices=[w["card"]["uuid"] for w in s["workers"]]),gpu_hours=s["gpu_hours"],
                evaluator_revision=digest(f["code"]),split=cfg["samples"],samples=f["samples"],
                status=status,evidence=evidence,phase=name,stage=cfg["stage"],attempt_uri=uri(root/"attempt-001") if s["workers"] else None,
                acceptance={**{k:v for k,v in review.items() if k not in ("branches","reused")},
                            "reason":s.get("reason",s.get("detail")),"state":s["status"]})
    register_record(root,record)


def register_cpu():
    receipt=get(R/"bank/certified.json"); root=TASKS/receipt["run_id"]
    cpu=get(root/"frozen.json");par=get(TASKS/cpu["parent"]/"frozen.json")
    assert sha(root/"results.jsonl")==receipt["sha"] and digest(cpu)==receipt["config_hash"]
    snapshot=sha(root/"sources.tar.gz")
    item=dict(**common(par,root),kind="analysis",status="passed",parent_run_ids=[cpu["parent"]],
              command="source env.sh && \"$PY\" -B -u "+" ".join(cpu["command"]),
              working_tree_hash=snapshot,snapshot_uri=uri(root/"sources.tar.gz"),
              config_hash=digest(cpu),evaluator_revision=digest(cpu["sources"]),
              hardware="gpu41 CPU EPYC 7742, 12 processes x 4 threads",gpu_hours=0,
              split=["support"],samples=cpu["hash"],phase="R00cpu",
              acceptance=dict(matched_products=len(receipt["products"]),result_hash=receipt["sha"],
                              seconds=receipt["seconds"],review_sha=sha(root/"review.json")))
    register_record(root,item)


if __name__=="__main__":
    for name in sys.argv[1:]:
        if name=="R00cpu":
            register_cpu()
            continue
        root,f,st=state_for(name)
        if st["status"] in ("verified","needs-review"):
            accept(name)
        register(name)
