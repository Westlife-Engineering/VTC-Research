"""U09: strict comparison with the complete R06 readout and Q09 prefix witnesses."""
from collections import defaultdict,Counter
import numpy as np
import prefix_router as router
import map_store as maps
from arm_checks import VISUAL,EVIDENCE,same
from runio import rows,product
from verify_run import readlines
from study import select_paths,path_for
from control import R,digest,sha,get,put

TRACE=(*VISUAL,*EVIDENCE,"action","branch","steps","tracks","local_used","residual_used","x","dual")
PARENT=router.PARENT
MERGER=576*3584*2
MIDDLE=2304*1280*2*3


def anchors(dataset):
    target={PARENT,"b6_m_bin"}
    originals={sid:{} for sid in dataset}
    for file in select_paths(["G06"]):
        for row in readlines(file):
            if row["id"] in dataset and row["arm"] in target:
                group=originals[row["id"]]
                assert row["arm"] not in group
                group[row["arm"]]=row
    assert all(set(v)==target for v in originals.values())
    return originals


def references():
    result={}
    for key,order in get(path_for("D01","out/orders.json")).items():
        folder=R/"bank"/key
        stamp=get(folder/"verified.json")
        ids=digest([r["id"] for r in stamp["refs"]])
        assert ids==order["ordered_id_hash"]
        name=order["methods"]["random"]["order"]
        n=order["n"];assert sorted(name)==list(range(n))
        left,right=sorted(name[:8]),sorted(name[8:])
        shared=dict(source=stamp["files"]["bank.safetensors"]["sha"],normal=sha(folder/"normal.npy"),ids=ids)
        a=digest(dict(**shared,prefix=[],suffix=[]))
        b=digest(dict(**shared,prefix=left,suffix=right))
        normal=np.load(folder/"normal.npy",allow_pickle=False)
        fit=router.bg.g.stats(normal,(0,1,2,3))
        result[key]=(left,n,a,b,fit)
    return result


def one(rec,group,truth,left,n,a,b,fit,sim):
    full,staged,early=[group[k] for k in router.ARMS]
    original=truth[PARENT]
    partial=maps.middle_only(sim,left)
    assert router.row_signature(maps.expand(sim))==original["maps_sha"]
    sig=router.row_signature(partial)
    bound=router.bg.classify(PARENT,partial,fit)[2]["PKB0131"]
    assert bound+router.GAP>=original["signals"]["PKB0131"]
    eligible=bool(bound<router.THRESHOLD-router.GAP)
    for x in (full,staged,early):
        same(x,original,TRACE)
        assert x["merger_sha"]==truth["b6_m_bin"]["maps_sha"]
        assert x["bank_signature"]==(a if x is full else b)
        skip=eligible and x is early
        if x is full:
            assert x["prefix_n"]==x["suffix_n"]==0 and not x["eligible"]
            assert x["bound"] is None and x["margin"] is None and x["prefix_maps_sha"] is None
            assert not x["near_cutoff"]
        else:
            assert x["prefix_n"]==len(left)==8 and x["suffix_n"]==n-8
            assert x["eligible"]==eligible and x["bound"]==bound and x["margin"]==router.THRESHOLD-bound
            assert x["prefix_maps_sha"]==sig and x["near_cutoff"]==(abs(router.THRESHOLD-bound)<=router.GAP)
        assert x["early_exit"]==skip and x["loaded_n"]==(8 if skip else n)
        assert x["signal_scope"]==("prefix" if skip else "full")
        if skip:
            assert x["signals"]==dict(PKB0131=bound) and x["maps_sha"]==sig
            assert x["branch"]=="L"
        else:
            same(x,original,("maps_sha","signals"))
        assert x["whole_bytes"]==(MIDDLE*n if x is full else 0)
        assert x["prefix_bytes"]==(0 if x is full else MIDDLE*8)
        assert x["suffix_bytes"]==(0 if x is full or skip else MIDDLE*(n-8))
        assert x["merger_bytes"]==MERGER*n
        assert x["bank_bytes"]==MERGER*n+x["loaded_n"]*MIDDLE
        assert x["saved_bytes"]==(MERGER+MIDDLE)*n-x["bank_bytes"]
    return eligible


def audit(root,f):
    cfg=f["config"]
    assert cfg["arms"]==router.ARMS and cfg["extension"]=="prefix_router"
    assert cfg["support_plan"]==router.config() and not cfg.get("cache_run") and not cfg["write_cache"]
    dataset={r["id"]:r for r in rows(cfg["samples"])}
    original=anchors(dataset);parts=references()
    seen=set();totals=defaultdict(Counter)
    with maps.Evidence("Q09") as evidence:
        for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
            stream=iter(readlines(path))
            for first in stream:
                group={a:(first if not i else next(stream)) for i,a in enumerate(router.ARMS)}
                sid=first["id"];rec=dataset[sid]
                assert sid not in seen and all((v["id"],v["arm"])==(sid,a) for a,v in group.items())
                seen.add(sid)
                assert first["visual_hash"]==evidence.index[sid]["visual"]
                sim=evidence.read(rec,full=True)["maxima"]
                eligible=one(rec,group,original[sid],*parts[product(rec)],sim)
                e=group["u09_early"]
                totals[rec["dataset"],rec["role"]].update(images=1,eligible=int(eligible),
                    total=len(sim),saved=len(sim)-e["loaded_n"],saved_bytes=e["saved_bytes"])
    assert seen==dataset.keys()
    if not cfg["audit"]:
        import csv
        expected=defaultdict(Counter)
        for r in csv.DictReader(path_for("G09","out/analysis.csv").open()):
            if r["method"]=="random" and r["cap"]=="8":
                expected[r["dataset"],r["role"]].update(images=int(r["images"]),eligible=int(r["eligible"]),
                         total=int(r["full"]),saved=int(r["saved"]),saved_bytes=MIDDLE*int(r["saved"]))
        assert totals==expected
    file=root/"arm_checks.json"
    put(file,dict(images=len(seen),totals=[dict(dataset=d,role=t,**v) for (d,t),v in sorted(totals.items())]))
    return dict(arm_rows=len(seen)*3,arm_checks=sha(file))
