"""Acceptance of the R94 complete equivalence chain, per arm and per request."""
from __future__ import annotations

from collections import Counter

from control import digest,get,sha
from mosaic_verify import LEVELS
from overlap_verify import ARMS,PARENT,check_fit,check_group,check_library
from runio import rows,product


def validate(cfg):
    assert cfg["stage"]=="overlap" and cfg["round"]=="R94"
    assert cfg["arms"]==ARMS and cfg["k"]==192 and cfg["size"]==672
    assert cfg["model"]=="cc594898137f460bfe9f0759e9844b3ce807cfb5"
    assert cfg["dtype"]=="BF16" and cfg["backend"]=="sdpa" and cfg["tf32"] is False
    assert cfg["readout"]=="all; FP32 log_softmax Yes 9454 - No 2753"
    assert cfg["extension"]=="overlap_path" and cfg["extensions"]==dict.fromkeys(ARMS,cfg["extension"])
    assert not any(cfg.get(k) for k in ("cache_run","write_cache","reuse_index"))
    lvl=cfg["level"]
    assert cfg["samples"]==LEVELS[lvl] and cfg["audit"]==(lvl!="complete")
    assert cfg["max_workers"]<=(6 if lvl=="smoke" else 8)
    assert cfg["cpu_parents"]==["D22","G66"]
    assert {"overlap_check.py","overlap_path.py","overlap_verify.py","test_overlap_verify.py",
            "test_overlap_path.py","online.py","timing_schedule.py","stage_overlap.py","simple_medoid.py",
            "mosaic_worker.py","mosaic_verify.py","mosaic_tower.py","mosaic_cues.py"}<=set(cfg["code"])
    prev=cfg["repeat_parent"]
    assert (prev is None)==(lvl=="smoke") and cfg["requires"]==["R69"]+([prev] if prev else [])
    if prev:
        from launch import FROZEN
        from control import E,R
        saved=get(FROZEN/(prev+".json"))
        z=saved["config"]
        assert z["decision"]==cfg["decision"] and saved["decision_hash"]==sha(E/cfg["decision"])
        assert z["assets"]==cfg["assets"] and z["cpu_parents"]==cfg["cpu_parents"]
        assert all(sha(R/k)==saved["assets"][str(R/k)] for k in cfg["assets"])
        for key in ("overlap_path.py","overlap_worker.py","online.py","frontend.py","simple_medoid.py",
                    "medoid_router.py","route_arms.py","timing_schedule.py","minimal.py","joint.py"):
            assert sha(E/key)==saved["code"][key],key
        assert z["stage"]=="overlap" and z["arms"]==ARMS
        assert z["level"]==("smoke" if lvl=="regression" else "regression")


def source_receipts():
    from study import path_for
    banks=get(path_for("D22","out/summary.json"))["products"]
    path=path_for("G66","out/fits.json")
    fits=get(path)
    assert set(banks)==set(fits) and len(banks)==27
    return banks,fits,sha(path)


def source_check(k,m,receipts):
    banks,fits,fit_sha=receipts
    d=banks[k]
    g=fits[k]["typical"]
    assert d["bank"]==m["source"] and d["n"]==m["references"]==g["n"]
    assert m["normal"]==g["normal"] and m["fits_sha"]==fit_sha
    assert m["bank_signature"]==digest(dict(source=d["bank"],normal=d["normal"],ids=d["ids"],
            local=d["local_sha"],typical=[d["fields"][name]["methods"]["typical"]
                                           for name in ("layer8","layer16","layer24")]))


def check(root,f):
    from study import select_paths
    from verify_run import readlines
    cfg=f["config"]
    validate(cfg)
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])
    inputs=rows(cfg["samples"])
    receipts=source_receipts()
    ids={s["id"] for s in inputs}
    truth={}
    for src in select_paths(["R69"]):
        for r in readlines(src):
            if r["arm"]==PARENT and r["id"] in ids:
                assert r["id"] not in truth
                truth[r["id"]]=r
    assert set(truth)==ids
    parent={}
    if cfg["repeat_parent"]:
        for src in select_paths([cfg["repeat_parent"]]):
            for r in readlines(src):
                key=r["id"],r["arm"]
                assert key not in parent
                parent[key]=r
    n=len(inputs)
    repeated=len(parent)
    assert repeated=={"smoke":0,"regression":6,"complete":72}[cfg["level"]]*len(ARMS)
    products={}
    branches=Counter()
    for i,path in enumerate(files):
        subset=sorted(inputs[i::len(files)],key=product)
        done=get(path.parent/"done.json")
        assert done["images"]==len(subset) and done["rows"]==done["primary_forwards"]==len(subset)*len(ARMS)
        assert done["audit"]==cfg["audit"] and done["audited_online"]==done["rows"]*int(cfg["audit"])
        assert done["arms"]==ARMS and done["id_hash"]==digest([s["id"] for s in subset])
        lib=path.parent/"products.jsonl"
        assert set(done["files"])=={str(lib),str(path)}
        active=[]
        for item in readlines(lib):
            k=item["product"]
            assert products.setdefault(k,item)==item
            active.append(k)
            assert set(item["library"])==set(ARMS)
            for a,m in item["library"].items():
                check_library(a,k,m)
                source_check(k,m,receipts)
                c=m["cold"]
                # One pinned product, one set of compact maps, reused host statistics.
                assert item["execution_payload_bytes"]==m["resident_bytes"]+c["normal"]+c["dist"]+c["legacy_stats"]
        assert active==sorted({product(s) for s in subset})
        output=readlines(path)
        for s in subset:
            k=product(s)
            sid=s["id"]
            ids.remove(sid)
            group={}
            meta=products[k]["library"]
            for a in ARMS:
                v=next(output)
                assert v["arm"]==a and all(v[key]==s[key] for key in ("id","sha256","role"))
                check_fit(k,v,meta[a])
                assert v['signals']['cut']==receipts[1][k]['typical']['rules']['uen']['mad']['cut']
                key=sid,a
                if key in parent:
                    assert parent.pop(key)==v,key
                group[a]=v
            check_group(group,truth.pop(sid),meta,audit=cfg["audit"])
            branches[group[ARMS[0]]["branch"]]+=1
        assert next(output,None) is None
    assert not ids and not parent and not truth and sum(branches.values())==n
    return dict(images=n,predictions=n*4,primary_forwards=n*4,products=len(products),branches=dict(branches),
                repeated=repeated,parent_matches=n*4,online_matches=n*4 if cfg["audit"] else 0,
                product_hash=digest(products))
