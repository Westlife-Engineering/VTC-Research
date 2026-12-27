"""R142. Verify the four BF16 anchor blocks and bind exterior bytes to R114 and R137."""
from math import isclose

import anchor_mix_verify as mix
from carrier_verify import Reads, donor_inputs, load_layouts, valid_hash
from control import E, digest, get, sha
from propagation_verify import accepted_pair
from runio import grouped, product, rows, sha_tensor
from stage_anchor_dose import ARM, CODE, FRESH, HISTORY, MIX, STAGE, DOC


KEYS = tuple(a+b for a in "QTtCc" for b in "QCT")


def validate(cfg):
    from launch import FROZEN
    from verify_run import state_for
    from study import info
    assert cfg["round"]=="R142" and cfg["stage"]==STAGE and cfg["decision"]==DOC
    assert cfg["arms"]==[ARM] and cfg["k"]==0 and cfg["size"]==672
    level, prev = cfg["level"],cfg["repeat_parent"]
    assert cfg["samples"]==["A" if level=="complete" else level] and (prev is None)==(level=="smoke")
    assert cfg["audit"]==(level!="complete") and 1<=cfg["max_workers"]<=(6 if level=="smoke" else 8)
    assert not any(cfg.get(k) for k in ("cache_run","write_cache","reuse_index"))
    assert cfg["reference_run"]==get(FROZEN/"R01.json")["run_id"]
    assert cfg["cpu_parents"]==["D110i","D137j"] and {cfg["ranks"],"manifests/support.jsonl"}<=set(cfg["assets"])
    assert info("D137j")[1]["config"]["mix"]=="R137"
    assert set(CODE)<=set(cfg["code"])
    assert cfg["requires"]==["R01","R69",HISTORY[level],MIX[level]]+([prev] if prev else [])
    for tag,stage in ((HISTORY[level],"propagation"),(MIX[level],"anchor_mix"),(prev,STAGE)):
        if tag is None:
            continue
        root,f,s=state_for(tag)
        other=f["config"]
        assert s["status"]=="verified" and s["receipt"]==sha(root/"review.json")
        assert all(other[k]==cfg[k] for k in ("tf32","backend","dtype","size","model","readout",
                                               "reference_run","ranks"))
        assert other["stage"]==stage
        assert other["level"]==({"regression":"smoke","complete":"regression"}[level] if tag==prev else level)


def check_blocks(new, anchors, inner, outer, old, prior):
    """No equality can depend solely on the new receipts agreeing with one another."""
    w, scores = new["blocks"],new["scores"]
    assert set(w)==set(scores)==set(KEYS)
    assert len(inner)+len(outer)==192 and not set(inner).intersection(outer)
    mix.bind_outer(w,old["drop"]["R"],len(outer))
    seen={}
    for key in KEYS:
        a,b=key
        x=w[key]
        assert set(x)=={"active","inner","outer"} and valid_hash(x["active"])
        assert x["active"]==scores[key]["active_sha"]
        assert x["outer"]==prior["blocks"]["Q"+b]["outer"]
        assert x["inner"]==mix.part(anchors[a],inner)
        if b=="Q":
            assert x["outer"]==mix.part(anchors["Q"],outer)
        if a=="Q" or not inner:
            assert x==prior["blocks"]["Q"+b]
        assert seen.setdefault((x["inner"],x["outer"]),x["active"])==x["active"]
        if not outer:
            assert x["outer"] is None and x["active"]==w[a+"Q"]["active"]
    assert len(seen)==len({x["active"] for x in w.values()})


def one(new, old, prior, j, base, ids, q, normal, reading):
    from anchor_dose import rebuild
    assert new["donor"]==old["donor"]==prior["donor"]==j
    assert new["status"]==old["status"]==prior["status"]
    assert new["reference"]==prior["reference"]==digest(old)
    if new["status"]!="ok":
        assert new["status"]=="insufficient_controls" and set(new)=={"donor","status","reference"}
        return None
    assert q.shape==normal.shape==(576,3584) and len(ids)==192
    assert new["normal"]==1-j and new["normal_sha"]==sha_tensor(normal)
    assert new["towers"]==prior["towers"]=={a:digest(old[s+"_tower"]) for a,s in mix.SIDES.items()}
    anchors,energy,errors=rebuild(q,normal,old["pairs"],ids)
    anchors["Q"]=q
    for field,values in (("energy",energy),("errors",errors)):
        assert set(values)==set(new[field])
        assert all(isclose(new[field][k],v,rel_tol=1e-12,abs_tol=0.) for k,v in values.items())
    union=set(old["treated"])|set(old["control"])
    inner,outer=([i for i in ids if (i in union)==inside] for inside in (True,False))
    assert len(inner)==2*len(set(ids)&set(old["treated"]))
    check_blocks(new,anchors,inner,outer,old,prior)
    assert new["scores"]["QQ"]==base
    for key in KEYS:
        a,b=key
        score=new["scores"][key]
        if key!="QQ":
            reading.check(score,ids,f"{j}/{key}",anchors[a] if b=="Q" else None)
        if a=="Q":
            assert all(score[k]==prior["scores"][key][k] for k in
                       ("yes","no","score","position_hash","active_sha"))
    return errors


def index(tag,need):
    from study import select_paths
    from verify_run import readlines
    found={}
    for path in select_paths([tag]):
        for row in readlines(path):
            if row["id"] in need:
                assert row["id"] not in found
                found[row["id"]]=row
    return found


def source_donors(level,f):
    from verify_run import state_for, readlines
    from study import info
    meta={}
    for name in (HISTORY[level],MIX[level]):
        root,previous,_=state_for(name)
        assert info(name)[0]==root
        required=["propagation_worker.py","propagation_input.py","propagation_verify.py",
                  "carrier_worker.py","carrier_verify.py","swap_matched.py"]
        if name==MIX[level]:
            required+=["anchor_mix_verify.py","records/R137.md"]
        for k in required:
            assert previous["code"][k]==f["code"][k]==sha(E/k)
        for log in sorted(root.glob("attempt-001/shard-*/donors.jsonl")):
            assert sha(log)==get(log.parent/"done.json")["files"][str(log)]["sha256"]
            for item in readlines(log):
                assert meta.setdefault(item["product"],item)==item
    return meta


def check(root,f):
    from partition_verify import load_prompt
    from verify_run import state_for, readlines
    from worker import get_cache
    cfg=f["config"]
    validate(cfg)
    level,prev=cfg["level"],cfg["repeat_parent"]
    if prev:
        other=state_for(prev)[1]
        for k in FRESH:
            assert other["code"][k]==f["code"][k]
    data=mix.records(cfg)
    ids=[s["id"] for s in data]
    ref=mix.history(cfg,ids)
    sources=index(MIX[level],ref)
    assert sources.keys()==ref.keys()
    layouts=load_layouts(cfg,ids)
    prompt=get_cache(cfg["reference_run"])
    support=grouped(rows(["support"]))
    prior=index(prev,ref) if prev else {}
    repeated=len(prior)
    if prev:
        assert set(prior)==set(ids).intersection(s["id"] for s in rows(
            ["smoke" if level=="regression" else "regression"]))
    source_meta=source_donors(level,f)
    assert set(grouped(data))<=source_meta.keys()
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    calls=pairs=skips=0
    maxima=dict.fromkeys("TtCc",0.)
    for i,path in enumerate(files):
        subset=sorted(data[i::len(files)],key=product)
        log,metadata=get(path.parent/"done.json"),path.parent/"donors.jsonl"
        assert set(log["files"])=={str(path),str(metadata)}
        assert log["study"]=="R142" and log["audit"]==cfg["audit"]
        assert log["images"]==log["rows"]==len(subset)
        assert log["id_hash"]==digest([s["id"] for s in subset])
        order=[]
        for record in readlines(metadata):
            name=record["product"]
            order.append(name)
            assert record==source_meta[name]
        assert order==list(grouped(subset))
        current=None
        count=interventions=0
        for s,row in zip(subset,readlines(path),strict=True):
            sid=s["id"]
            old,baseline,g=ref.pop(sid),sources.pop(sid),layouts.pop(sid)
            name=product(s)
            if current!=name:
                normals=donor_inputs(name,source_meta[name]["donors"],support[name],"R111",[],[])
                current=name
            assert row["arm"]==ARM and baseline["arm"]==mix.ARM
            assert row["reference"]==baseline["reference"]==digest(old)
            assert all(row[k]==baseline[k]==old[k]==s[k] for k in ("id","role","sha256"))
            assert row["branch"]==baseline["branch"]==old["branch"]==g["branch"]
            assert g["sha256"]==prompt[sid]["image"]==row["sha256"]
            q,pos,qpos=load_prompt(sid,prompt[sid])
            reading=Reads(cfg["audit"],pos,qpos)
            grid=g["R"]
            reading.check(row["base"],grid,"R",q)
            assert row["base"]==baseline["base"]
            active=s["label"] if cfg["audit"] else s["tiny"]
            assert len(row["swaps"])==len(old["swaps"])==len(baseline["swaps"])==2*int(active)
            for j,rec in enumerate(row["swaps"]):
                src=old["swaps"][j]
                ok=accepted_pair(src,set(grid),set(g["M"]),set(s["target"][0]))
                errors=one(rec,src,baseline["swaps"][j],j,row["base"],grid,q,normals[1-j],reading)
                assert ok==(errors is not None)
                if ok:
                    for k,v in errors.items():
                        maxima[k]=max(maxima[k],v)
                    interventions+=2
                else:
                    skips+=1
            if sid in prior:
                assert mix.signature(prior.pop(sid))==mix.signature(row)
            assert row["primary"]==reading.calls
            count+=reading.calls
        assert count==log["primary_forwards"] and interventions==log["interventions"]
        calls+=count
        pairs+=interventions//2
    assert not ref and not sources and not layouts and not prior
    if not cfg["audit"]:
        assert (len(data),pairs,skips)==(566,1130,2)
    return dict(images=len(data),repeated=repeated,products=len(grouped(data)),primary_forwards=calls,
                interventions=2*pairs,original_matches=len(data),source_replays=len(data)+2*pairs,
                crossed_readouts=12*pairs,insufficient_controls=skips,block_checks=15*pairs,
                max_pair_relative_error=maxima)
