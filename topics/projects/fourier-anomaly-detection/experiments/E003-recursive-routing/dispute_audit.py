"""D28p. Precompute high-branch checksums and exposure, without changing or scoring any output."""
from __future__ import annotations
from collections import Counter,defaultdict
import hashlib
import sys
from pathlib import Path
import numpy as np
from arm_checks import EVIDENCE,VISUAL,same
from control import put,get,sha
from disputed import PARENT,STATIC,ARMS,pool,pick,describe
from test_disputed import oracle
from paired import label
from runio import rows
from study import info,check_stop
from map_store import expand,Evidence
from verify_run import readlines
from tables import output


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def anchors(data,state):
    target=defaultdict(dict)
    for tag in ("G18","R19"):
        root,_,st,files=info(tag)
        assert root.name in state["parents"] and st["receipt"]==state["receipts"][tag]
        for path in files:
            for r in readlines(path):
                arm=r["arm"]
                if arm not in (PARENT,STATIC):continue
                sid=r["id"]
                assert r["role"]==data[sid]["role"] and r["sha256"]==data[sid]["sha256"]
                if tag=="G18":
                    assert arm not in target[sid]
                else:
                    assert arm==PARENT and "gram_sha" not in target[sid][arm]
                    same(r,target[sid][arm],(*VISUAL,*EVIDENCE,"signals","maps_sha","branch"))
                target[sid][arm]=r
    assert set(target)==set(data)
    for block in target.values():
        assert set(block)=={PARENT,STATIC} and "gram_sha" in block[PARENT]
        same(block[PARENT],block[STATIC],(*VISUAL,"branch","signals","maps_sha"))
    return target


def witness(s,control,evidence):
    # Hash the old paths before computing interventions. No target or role is used in pool/pick.
    j,t=control[PARENT],control[STATIC]
    old_j=np.asarray(j["order"],dtype=np.int64)
    old_s=np.asarray(t["order"],dtype=np.int64)
    record=dict(branch=j["branch"],signals=j["signals"],maps_sha=j["maps_sha"],gram_sha=j["gram_sha"],
                visual_hash=j["visual_hash"],j_sha=signature(old_j),s_sha=signature(old_s))
    if j["branch"]=="L":
        same(j,t,EVIDENCE)
        return record,None
    assert j["branch"]=="H"
    maps=expand(evidence.read(s,full=True)["maxima"])
    a=maps[0]
    assert signature(maps)==j["maps_sha"] and signature(a)==j["merger_sha"]
    p=pool(a,old_j,j["visual_hash"])
    assert np.array_equal(p["static"],old_s)
    results={}
    for arm in ARMS:
        got=pick(p,arm)
        assert got.tolist()==oracle(a,old_j,j["visual_hash"],arm)
        results[arm]=dict(order_sha=signature(got),**describe(p,arm))
    record["results"]=results
    return record,p


def main(path):
    st=get(path);cfg=st["config"]
    assert cfg["parents"]==["R19","G18","Q09"] and cfg["samples"]==["A","calibration"]
    data={r["id"]:r for r in rows(cfg["samples"])}
    controls=anchors(data,st)
    out=path.parent/"out";out.mkdir()
    records={};numbers=defaultdict(Counter);moved=defaultdict(list)
    with Evidence("Q09") as e:
        assert e.root.name in st["parents"]
        for i,(sid,rec) in enumerate(data.items()):
            if i%100==0:check_stop()
            records[sid],p=witness(rec,controls.pop(sid),e)
            if p is None:continue
            size="calibration" if rec["role"]=="calibration" else label(rec)
            keys=[(rec["dataset"],size)]
            if rec["role"]=="A":keys.append((rec["dataset"],"all"))
            for key in keys:
                c=numbers[key]
                c.update(images=1,common=192-p["m"],disputed=p["m"],same=int(p["m"]==0),
                         paired=int(p["m"]>=2),changed_rows=p["m"]//2,
                         active_s=int(p["meta"]["S"]["changed"]>0),active_j=int(p["meta"]["J"]["changed"]>0),
                         s_diff=p["meta"]["S"]["changed"],j_diff=p["meta"]["J"]["changed"],
                         active_both=int(min(p["meta"][k]["changed"] for k in ("S","J"))>0),
                         peak_hit=int(bool(rec["label"]) and int(p["chosen"][0]) in rec["target"][0]))
                moved[key].append(p["m"])
    assert len(records)==12221 and not controls
    high=sum(r["branch"]=="H" for r in records.values())
    assert high==2922
    put(out/"witness.json",records)
    reports=[]
    for key,c in sorted(numbers.items()):
        v=moved[key]
        assert c["images"]==len(v) and sum(v)==c["disputed"]
        reports.append(dict(dataset=key[0],size=key[1],**c,
                            median_m=float(np.median(v)),max_m=max(v),mean_m=sum(v)/len(v)))
    output(out,"exposure",reports)
    put(out/"summary.json",dict(inputs=st["receipts"],witness=sha(out/"witness.json"),exposure=sha(out/"exposure.csv"),
                                images=len(records),high=high,low=len(records)-high,checks=len(ARMS)*high,arms=ARMS))


if __name__=="__main__":main(Path(sys.argv[1]))
