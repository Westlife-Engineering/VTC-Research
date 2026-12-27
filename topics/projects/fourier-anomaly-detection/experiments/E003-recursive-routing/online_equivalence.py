"""Match the independent physical inference path to pinned per-image witnesses."""
from collections import Counter,defaultdict
from control import get,put,sha
from runio import rows,product
from study import info,select_paths
from verify_run import readlines


def witnesses(f,data,sources):
    groups={k:{} for k in data}
    for tag,arms in sources.items():
        root,_,s,files=info(tag)
        assert root.name in f["parent_run_ids"]
        if tag in f["cpu"]:
            assert f["cpu"][tag]==dict(run_id=root.name,receipt=s["receipt"])
        for path in files:
            for r in readlines(path):
                sid,a=r["id"],r["arm"]
                if sid not in data or a not in arms:
                    continue
                assert a not in groups[sid]
                groups[sid][a]=r
        assert all(set(arms)<=x.keys() for x in groups.values())
    return groups


def audit_physical(root,f,ext,arms,sources,metadata,check):
    cfg=f["config"]
    assert cfg["arms"]==arms and cfg["extension"]==ext
    assert cfg["k"]==192 and not (cfg["write_cache"] or cfg.get("cache_run") or cfg.get("reuse_index"))
    data={r["id"]:r for r in rows(cfg["samples"])}
    assert len(data)=={"smoke":6,"regression":72,"A":12221}[cfg["samples"][0]]
    assert cfg["audit"]==(len(data)!=12221)
    desc=metadata({product(r) for r in data.values()})
    anchors=witnesses(f,data,sources)
    last={}
    if cfg["repeat_parent"]:
        assert cfg["repeat_parent"] in cfg["requires"]
        for path in select_paths([cfg["repeat_parent"]]):
            for r in readlines(path):
                key=r["id"],r["arm"]
                assert key not in last and key[0] in data and key[1] in arms
                last[key]=r
    repeated=len(last)
    assert repeated==len(arms)*{6:0,72:6,12221:72}[len(data)]
    totals=defaultdict(Counter)
    for path in sorted(root.glob("attempt-001/*/predictions.jsonl")):
        stream=iter(readlines(path))
        for first in stream:
            sid=first["id"]
            basis=anchors.pop(sid)
            rec=data[sid]
            group={}
            for i,a in enumerate(arms):
                r=first if not i else next(stream)
                assert r["id"]==sid and r["arm"]==a and r["sha256"]==rec["sha256"]
                assert r["readout_arm"]==a or (not cfg["audit"] and r["readout_arm"] in group)
                if (sid,a) in last:
                    old=last.pop((sid,a))
                    assert all(old[x]==r[x] for x in r.keys()|old.keys() if x!="readout_arm")
                group[a]=r
            results=check(group,basis,desc[product(rec)])
            assert results.keys()==group.keys()
            for a,r in group.items():
                c=totals[rec["dataset"],rec["role"],a,r["branch"]]
                c.update(images=1,primary=int(r["readout_arm"]==a),transferred=r["bank_bytes"],
                         merger=r["merger_bytes"],middle=r["middle_bytes"],**results[a])
    assert not last and not anchors
    matches=sum(v["images"] for v in totals.values())
    assert matches==len(arms)*len(data)
    out=root/"arm_checks.json"
    put(out,dict(images=len(data),matches=matches,repeated=repeated,products=desc,
                 summary=[dict(dataset=d,role=g,arm=a,branch=b,**v) for (d,g,a,b),v in sorted(totals.items())]))
    return dict(arm_rows=matches,arm_checks=sha(out),repeated=repeated,products_checked=len(desc))
