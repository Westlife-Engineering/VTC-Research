"""Continue the six-dimensional E003 ledger from approved compact evidence only."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

import frontier as f
from control import lock
import allocation_frontier as gl
import detector_frontier as old


def add_peaks(ev, q, paths):
    before=set(q)
    old.extend(ev,q,paths,"D107")
    new=set(q)-before
    assert new=={a+b for a in ("adjacent","nonadjacent") for b in ("","_AP192_and")}
    calls={a:{} for a in new}
    for row in old.derived(ev,"D107","bounds"):
        a,d=row["arm"],row["dataset"]
        if row["size"]=="all":
            assert d in f.DB and d not in calls[a] and int(row["n"])==sum(f.DEN[f.DB.index(d)*3+j] for j in (1,2))
            calls[a][d]=int(row["calls"])
    costs={}
    for a,count in calls.items():
        assert set(count)==set(f.DB)
        if a.endswith("_AP192_and"):
            route=dict(first="d16",second="AP192",joint="and",**count)
            costs[a]=gl.binary_cost(a,{a:route})
        else:
            assert sum(count.values())==0
            costs[a]=old.diagnostic("d16",{})
        costs[a].update(first=a.split("_")[0],first_op=a.split("_")[0]+"_pair")
    return costs


def additional(a):
    if a.startswith("m105_"):
        mode=a.removeprefix("m105_")
        k={"pre123":123,"pre124":124,"none":0}.get(mode,48)
        early=0 if mode.startswith("pre") else 4
        late=28 if mode.startswith(("pre","rewind_")) else 24
        tag,edge,vision="R105",672,2304
        op="single_key" if mode in ("pos","neg","abs","mass","rewind_mass","rewind_pos") else "static"
        layout=f"full{early}_thin{late}"
    else:
        assert a.startswith("m108_")
        mode=a.removeprefix("m108_")
        assert len(mode)==3 and set(mode)<=set("01")
        k,early,late=144,0,28
        tag,edge,vision="R108",336,576
        op,layout="geometry","window_rotary_position"
    return dict(arm=a,quality_id=a,h_real=0,branches=1,actions=1,merger_n32=0,middle_8_16_24="---",
                selector=op,modifier=mode,path=tag,layout=layout,edge=edge,k=k,vision_rows=vision,
                retrieval_basis="shape_at_n32",bank_features_B32=0,merger_pairs32=0,
                middle_pairs32=0,retrieval_MAC32=0,vision_layer_rows=32*vision,
                vision_global_pairs=4*vision**2,lm_layer_rows=early*613+late*(37+k),
                lm_dense_pairs=early*613**2+late*(37+k)**2,projected_rows=37+k)


def add_overlap(ev, q, tables, cohorts, tag):
    # Record changed execution cost per alias. Require exact quality identity.
    timing,points=f.timing(ev,tag)
    byarm={x["arm"]:x for x in tables["candidates"]}
    ref=byarm["r69_mad"]
    aliases={a for a in timing if a.startswith("r94_")}
    assert aliases=={"r94_00","r94_10","r94_01","r94_11"}
    for a in sorted(aliases):
        z={**ref,"arm":a,"path":"R94","modifier":a[-2:],"cohorts":""}
        byarm[a]=z
        tables["candidates"].append(z)
    regs=["arm","quality_id","h_real","branches","actions","merger_n32","middle_8_16_24","selector",
          "edge","k","path","modifier"]
    base=[{k:byarm[a][k] for k in regs} for a in timing]
    qs={r["quality_id"]:q[r["quality_id"]] for r in base}
    assert all(points[a]==qs[ref["quality_id"]] for a in aliases)
    totals=Counter()
    for r in f.catalogue(base,qs,timing,points):
        for field in ("p50","p95"):
            r["vs_full_"+field]=float(r[field+"_ms"])/float(timing["Full"][field+"_ms"])
        r["passes_full_time"]=int(r["vs_full_p50"]<=.9 and r["vs_full_p95"]<=1.05)
        r["passes_time_and_P"]=r["passes_full_time"]*r["p61_guard"]
        tables["measured"].append(gl.shape(r))
        rec=byarm[r["arm"]]
        rec["cohorts"]=(rec.get("cohorts","")+"|"+tag).lstrip("|")
        totals.update({k:int(r.get(k,0)) for k in ("a_front","resource_front","passes_time_and_P")})
    cohorts[tag]=dict(totals)


def inventory(tags,times):
    assert set(tags)<=set(gl.MODES)|{"S105","S108","SV02"} and set(times)<={"TA01","TA03","TA05"}
    initial=[k for k in tags if k not in ("S105","S108")]
    tables,ev,_,cohorts=gl.inventory(initial,[t for t in times if t!="TA05"])
    q={r["arm"]:tuple(int(r[k]) for k in f.QKEYS) for r in tables["inventory"]}
    paths={r["arm"]:r["exports"].split("|") for r in tables["inventory"]}
    binary={r["arm"]:r for r in tables["binary"]}
    costs=add_peaks(ev,q,paths)
    binary.update(costs)
    for tag,n in (("S105",13),("S108",8)):
        if tag not in tags:
            continue
        more,sources=f.gather(ev,[tag])
        new=set(more)-set(q)
        assert len(new)==n and all(k.startswith("m"+tag[1:]+"_") for k in new)
        for a,v in more.items():
            assert q.setdefault(a,v)==v
            paths.setdefault(a,[]).extend(sources[a])
        for a in sorted(new):
            entry=additional(a)
            entry.update(dict(zip(f.QKEYS,q[a],strict=True)),p61_guard=int(f.guard(q[a],q[f.P])),
                         merger_guard=int(f.guard(q[a],q[f.M])))
            tables["candidates"].append(entry)
    if "S108" in tags:
        assert q["m108_000"]==q["m97_336"] and q["m108_111"]==q["m97_coarse"]
    if "TA05" in times:
        add_overlap(ev,q,tables,cohorts,"TA05")
    rows=list(f.qrows(q,paths))
    lang={k:v for k,v in q.items() if k not in binary}
    pure=list(f.qrows(lang,paths))
    lf={r["arm"]:r["quality_front"] for r in pure}
    other=[]
    for r in rows:
        a=r["arm"]
        if a in binary:
            r["scope"]="independent_binary_replay"
            other.append({**binary[a],**r})
        else:
            r.update(scope="language",language_front=lf[a])
    assert len(other)==75 and len(rows)==len(pure)+len(other)
    tables.update(inventory=rows,binary=other)
    def counts(items):
        return dict(arms=len(items),distinct=len({q[r["arm"]] for r in items}),
                    front=sum(r["quality_front"] for r in items),pass_P=sum(r["p61_guard"] for r in items),
                    both=sum(r["p61_guard"]*r["quality_front"] for r in items))
    summary={k:counts(x) for k,x in (("language",pure),("all",rows),("binary",other))}
    for tag in [*tags,"D107"]:
        subset=[r for r in rows if tag in paths[r["arm"]] and
                (r["arm"] in costs if tag=="D107" else r["arm"]=="resize532" if tag=="SV02"
                 else r["arm"].startswith("m"+tag[1:]+"_"))]
        summary[tag]=counts(subset)
    return tables,ev,summary,cohorts


def publish(name,tags,times):
    assert name.isalnum() and len(set(tags))==len(tags) and len(set(times))==len(times)>0
    tables,ev,summary,cohorts=inventory(tags,times)
    print(summary,cohorts,flush=True)
    if name=="review":
        return
    root=f.BASE/name
    root.mkdir(exist_ok=False)
    payload={k+".csv":f.write(root,k,rows) for k,rows in tables.items()}
    config={p.name:f.digest(p) for p in (old.B01,old.REF,Path(f.__file__),Path(old.__file__),
                                         Path(gl.__file__),Path(__file__))}
    command='"$PY" -B closing_frontier.py '+name+" "+",".join(tags)+" "+",".join(times)
    doc=dict(tables=payload,counts=summary,timing=cohorts,sources=ev,config=config,command=command)
    (root/"source.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    with lock("timing",shared=True):
        publish(sys.argv[1],sys.argv[2].split(","),sys.argv[3].split(","))
