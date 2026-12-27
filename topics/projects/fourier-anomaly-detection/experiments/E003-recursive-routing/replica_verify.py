"""Witness the R13 physical libraries and the original R03 identity controls."""
from collections import Counter
from arm_checks import EVIDENCE,M,baseline,eq_or_fail,reduced_check,same
from control import sha,put,get,R
from runio import rows,product
from verify_run import readlines
from study import path_for, select_paths
import replica_bank as rb

COMMON=(*EVIDENCE,"steps","branch","action","x","risk_n","search_n","risk_reduced",
        "search_reduced","bank_signature","resident_bytes","maps_sha","second")


def replicated(x,ref):
    keys=("r","original_r") if x["arm"].startswith("ag_") else ("signals","tracks")
    same(x,ref,(*COMMON,*keys))


def parents(tag,data):
    target={base for _,base in rb.SPECS.values()}
    out={sid:{} for sid in data}
    for p in select_paths([tag]):
        for x in readlines(p):
            if x["arm"] in target:
                sid=x["id"];a=x["arm"]
                assert a not in out[sid]
                out[sid][a]=x
    assert all(set(v)==target for v in out.values())
    return out


def audit(root,f):
    cfg=f["config"];arms=cfg["arms"]
    assert cfg["extension"]=="replica_bank" and cfg["support_plan"]==rb.config()
    assert arms==(rb.CHECKS if cfg["audit"] else [])+rb.ARMS
    assert len(set(arms))==len(arms)
    origin={"R13s":"R03s","R13v":"R03v","R13":"R03"}[cfg["name"]]
    assert origin in cfg["requires"] and cfg["prior_identity"]==origin
    data={x["id"]:x for x in rows(cfg["samples"])}
    direct=baseline(data); seed42=parents(origin,data)
    path=path_for("D13","out/material.json")
    assert str(path.relative_to(R)) in cfg["assets"]
    materials=get(path)
    assert len(materials)==27
    observed=set();counts=Counter();changes=Counter();controls=Counter();independent=Counter()
    for file in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        records=iter(readlines(file))
        for line in records:
            sid=line["id"];p=product(data[sid])
            assert sid not in observed
            observed.add(sid)
            ag,mer=direct[sid]["ag"],direct[sid][M]
            cm={};seen={}
            for i,a in enumerate(arms):
                x=line if i==0 else next(records)
                assert x["arm"]==a and x["id"]==sid
                seed,b=rb.SPECS[a]; prev=seed42[sid][b]
                spec=materials[p][a];m=spec["metadata"]
                assert seed==spec["seed"]==x["reference_seed"]
                assert x["reference_order_sha"]==spec["order_sha"]
                eq_or_fail(x,ag);eq_or_fail(x,mer);eq_or_fail(x,prev)
                reduced_check(b,x,ag,mer,m["original_n"],seen,m)
                same_bank=x["bank_signature"]==prev["bank_signature"]
                assert same_bank==(m["indices"]==materials[p][b+"_s42"]["metadata"]["indices"])
                if seed==42:
                    assert same_bank
                if same_bank:
                    replicated(x,prev)
                    controls[a]+=1
                if not x["route_reused"]:
                    assert not x["search_reused"]
                    independent[a]+=1
                counts[a]+=1
                changes[a]+=int(x["selected"]!=prev["selected"])
                cm[a]=x
            # Per-family evidence in R13 must now agree without a cross-family map cache.
            for a in arms:
                if a.startswith("ag_"):
                    u,v=cm[a],cm["merger_"+a[3:]]
                    same(u,v,("maps_sha","second","reference_order_sha","route_reused"))
                    assert u["bank_signature"]!=v["bank_signature"]
    assert observed==data.keys() and counts==dict.fromkeys(arms,len(data))
    if cfg["audit"]:
        assert all(controls[a]==len(data) for a in rb.CHECKS)
    else:
        assert independent==counts
    target=root/"arm_checks.json"
    put(target,dict(rows=counts,rerun=independent,original_unchanged=controls,changed_sets=changes,
                    material=sha(path),ancestry=origin))
    return dict(arm_checks=sha(target),arm_rows=sum(counts.values()))
