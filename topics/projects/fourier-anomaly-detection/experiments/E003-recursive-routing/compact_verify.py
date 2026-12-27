"""R14 audit. Verify reduced actions against real R03 merger witnesses and R01 input."""
from collections import Counter
import numpy as np
from arm_checks import M,baseline,eq_or_fail,same,EVIDENCE
from runio import product,rows
from control import R,get,put,digest,sha
from study import path_for,select_paths
from verify_run import readlines
from compact_action import ARMS,CHECKS,SPECS,LOW_FIXED,UP_BASE,project,decode_a,config


def observed(tag,ids):
    out={}
    take={f"ag_random_{cap}":cap for cap in (8,16)}
    for log in select_paths([tag]):
        for row in readlines(log):
            if row["arm"] in take:
                k=(row["id"],take[row["arm"]])
                assert k not in out and k[0] in ids
                out[k]=(row["maps_sha"],row["second"],row["visual_hash"])
    assert len(out)==len(ids)*2
    return out


def audit(root,f):
    cfg=f["config"];arms=cfg["arms"];ns=cfg["k"]
    assert cfg["extension"]=="compact_action" and cfg["support_plan"]==config()
    assert arms==(CHECKS if cfg["audit"] else [])+ARMS
    assert ns==192
    prior={"R14s":"R03s","R14v":"R03v","R14":"R03"}[cfg["name"]]
    assert cfg["prior_identity"]==prior and prior in cfg["requires"]
    data={r["id"]:r for r in rows(cfg["samples"])}
    parent=baseline(data,extra=(LOW_FIXED,UP_BASE))
    witness=observed(prior,data)
    path=path_for("D03","out/material.json")
    assert str(path.relative_to(R)) in cfg["assets"]
    raw=get(path)
    counts=Counter();same_bank=Counter();changed=Counter();reads=Counter()
    seen=set()
    for file in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        it=iter(readlines(file))
        for line in it:
            sid=line["id"]
            assert sid in data and sid not in seen
            seen.add(sid)
            p=product(data[sid]);table=raw[p];n=table["ag_32"]["original_n"]
            history={};results={};maps={}
            for i,arm in enumerate(arms):
                row=line if i==0 else next(it)
                cap,action=SPECS[arm];base=parent[sid][action];low=action==LOW_FIXED
                assert (row["id"],row["arm"],row["action"])==(sid,arm,action)
                eq_or_fail(row,base)
                same(row,base,("branch","x","action","steps","tracks"))
                assert row["steps"]==ns and row["branch"]=="single"
                meta=project(dict(table["ag_32" if cap==32 else f"ag_random_{cap}"],pinned=True))
                key=digest(meta)
                assert row["bank_signature"]==key and row["search_n"]==min(cap,n)
                assert row["route_reused"]==((key,action) in results)
                assert row["search_reused"]==(key in history)
                assert row["bank_bytes"]==(0 if key in history else meta["tensor_bytes"])
                if not row["search_reused"]:reads[arm]+=1
                assert history.setdefault(key,row["maps_sha"])==row["maps_sha"]
                assert ("a_b64" in row)==low
                if low:
                    a=decode_a(row)
                    maps[cap]=row["maps_sha"]
                    if cap!=32:
                        recorded=(row["maps_sha"],float(np.partition(a,-2)[-2]),row["visual_hash"])
                        assert recorded==witness.pop((sid,cap))
                else:
                    assert row["maps_sha"]==maps[cap]
                if row["route_reused"]:
                    same(row,results[key,action],(*EVIDENCE,"maps_sha"))
                if cap>=n:
                    same_bank[arm]+=1
                    assert row["maps_sha"]==parent[sid][M]["maps_sha"]
                    same(row,base,EVIDENCE)
                results[key,action]=row
                counts[arm]+=1
                changed[arm]+=int(row["selected"]!=base["selected"])
    assert seen==data.keys() and not witness and counts==dict.fromkeys(arms,len(seen))
    dst=root/"arm_checks.json"
    put(dst,dict(rows=counts,source=prior,identity=same_bank,changed=changed,search=reads,
                 material=sha(path),verified_fields=len(data)*2))
    return dict(arm_checks=sha(dst),arm_rows=sum(counts.values()))
