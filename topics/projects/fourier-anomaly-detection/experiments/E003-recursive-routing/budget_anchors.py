"""R109. Fixed non-oracle controls chosen once on the separate normal scale pool."""
from __future__ import annotations

from collections import Counter

from budget_source import ACTIONS,COMMON,COUNTS,PARENT,RAW as CORE,plan as bracket

NORMAL={"b109_Hnormal":180,"b109_Lnormal":84}
RAW=[*CORE,*NORMAL]
DOC="records/R109-scale.md"


def plan(dataset,branch):
    result=bracket(dataset,branch)
    result.update({a:(branch,k) for a,k in NORMAL.items()})
    assert list(result)==RAW
    return result


def fixed(records):
    assert records and all(v in ("H","L") for v in records)
    return {"b109_"+s+"normal":(2*sum(72 if z==s else 192 for z in records)+len(records))//(2*len(records))
            for s in ("H","L")}


def independent():
    """Reconstruct both schedules from the signed TA02 records. Ignore all output scores."""
    from control import digest,sha
    from runio import rows
    from study import info,manifest
    from verify_run import readlines
    root,f,state,files=info("TA02")
    assert f["config"]["pool"]=="scale" and f["samples"]["scale"]==sha(manifest("scale"))
    assert root.name=="20261226T192737Z-gpu41-cdb5c54dec514598b57bbee907712b1c"
    assert state["receipt"]=="310c8764d53d65b6e91caba9cb9e4f033a98f736c62a1992ae9e3d47aab3e72b"
    timings,=files
    data={r["id"]:r for r in rows(["scale"])}
    assert len(data)==52
    passes=[{},{}]
    for r in readlines(timings):
        if r["arm"]!=PARENT:
            continue
        i=r["id"]
        assert r["pass_id"] in (0,1) and r["role"]==data[i]["role"]=="scale"
        assert data[i]["sha256"]==r["sha256"] and i not in passes[r["pass_id"]]
        b=r["branch"]
        assert ACTIONS[b]==r["action"] and (b=="H")==(r["signals"]["pool"]>=r["signals"]["cut"])
        passes[r["pass_id"]][i]=b
    assert passes[0]==passes[1] and set(passes[0])==set(data)
    h=passes[0]
    count=Counter((data[i]["dataset"],b) for i,b in h.items())
    assert count=={("VisA","L"):24,("MVTec","L"):23,("MVTec","H"):5}
    assert fixed(list(h.values()))==NORMAL
    return dict(source=root.name,receipt=state["receipt"],manifest=f["samples"]["scale"],
                assignments=digest(sorted(h.items())),arms=NORMAL,images=len(data),high=5)
