"""Integrate variable lengths and template controls without promoting diagnostic interventions."""
from __future__ import annotations

from pathlib import Path
import json
import math
import sys

import closing_frontier as close
import allocation_frontier as gl
import detector_frontier as old
import frontier as f
from control import lock

PARENT="r69_mad"
PHYSICAL="r66_typical_uen_mad"
BRACKET={"b109_"+a+b for a in "LH" for b in ("lo","hi")}
VARIABLE={"b109_H_short","b109_L_short"}
UNIFORM="b109_uniform72"
FIXED={"b109_H72","b109_L72"}
NORMAL_MATCH={'b109_Hnormal':180,'b109_Lnormal':84}
BUDGET=set(NORMAL_MATCH) | BRACKET | VARIABLE | FIXED | {UNIFORM,"b109_short"}
TEMPLATE={"c110_T"+j+k for j in "01" for k in ("","L","H")}
DIAG={"c110_D"+j+k for j in "01" for k in "RM"}
ROTATE={"a115_"+x+"_"+m for x in "AU" for m in ("out","in","shift","double")}


PEAK={"b118_aligned","b118_shift"}
CASCADE={"e117_union","e117_survivor"}
JOINT={"e121_joint_low","e121_union_low","e121_joint_high"}
TRANSPORT={"e116_"+key+"_"+m for key in ("d16","r69") for m in ("L","rev","H","both","top","back")}


RESOLUTION={"r122_"+z for z in ("match","fraction","cross","L","H","A")}
GATE_ONLY={"r122_gate672","r122_gate616"}
SMALL_BANK={"ag_random_16","ag_random_16_s314159"}


def compact_cost(a,v):
    assert a in RESOLUTION|SMALL_BANK
    has_gate=a in {"r122_match","r122_fraction","r122_cross"}
    small=a in SMALL_BANK
    query=576 if small else 484
    cells=576 if small or a=="r122_cross" else 484
    refs=16 if small else 32
    k=161 if a=="r122_fraction" else 192
    gates=3*int(has_gate)
    width=3584+gates*1280
    merger_pairs=query*cells*refs
    middle_pairs=4*gates*merger_pairs
    h=4 if has_gate else 2 if a in ("r122_H","r122_L") else 0
    op="rank_update" if small else "rank" if a=="r122_A" else "scan"
    path=("R03" if a=="ag_random_16" else "R13") if small else "R122"
    rec=dict(arm=a,quality_id=a,h_real=h,branches=1+int(has_gate),actions=1+int(has_gate),
             merger_n32=refs,middle_8_16_24="ttt" if gates else "---",selector=op,
             edge=672 if small else 616,k=k,path=path,modifier=a[5:] if not small else "risk2",
             vision_rows=4*query,retrieval_basis="shape_at_n32",reference_cells=cells,
             bank_features_B32=2*refs*cells*width,merger_pairs32=merger_pairs,middle_pairs32=middle_pairs,
             retrieval_MAC32=merger_pairs*3584+middle_pairs*1280,layout="random_support" if small else "square")
    rec.update(dict(zip(f.QKEYS,v[a],strict=True)),p61_guard=int(f.guard(v[a],v[f.P])),
               merger_guard=int(f.guard(v[a],v[f.M])))
    return gl.shape(rec)


def add_online_budget(ev,q,tables,cohorts,tag):
    # Dynamic costs describe the observed A policy. Timing uses the smaller
    # latency_A roster. Attribute both k schedules to their own samples.
    time,points=f.timing(ev,tag)
    meta={r["arm"]:r for r in tables["candidates"]}
    logs={r["arm"]:r for r in f.source(ev,"S"+tag,"cost")
          if r["dataset"]=="mixed" and r["pool"]=="latency_A" and r["gate"]=="all"}
    assert set(logs)==set(time)==set(points)<=set(meta)
    assert set(NORMAL_MATCH)|VARIABLE|{"r94_11",PARENT,"b109_short","ag_random_16","r35_j_local"}<=set(time)
    joint={}
    resource={}
    for a,t in time.items():
        record=meta[a]
        assert points[a]==q[record["quality_id"]]
        costs=[float(t[k]) for k in ("p50_ms","p95_ms")]
        joint[a]=f.vector(points[a],*costs)
        resource[a]=f.vector(points[a],*costs,*(float(t[k]) for k in ("resident_all_products","peak_gpu","transfer_mean")),
                              *(int(record[k]) for k in ("h_real","branches","actions")))
    better,efficient=f.witnesses(joint),f.witnesses(resource)
    summary=dict(a_front=0,resource_front=0,passes_time_and_P=0)
    for a in sorted(time):
        info=meta[a]
        r={k:v for k,v in info.items() if k!="cohorts"}
        r.update(time[a],a_front=int(not better[a]),a_dominated_by="|".join(better[a]),
                 resource_front=int(not efficient[a]),resource_dominated_by="|".join(efficient[a]),
                 k_latency_A=float(logs[a]["k_avg"]),schedule_latency_A=logs[a]["distribution"])
        if a in VARIABLE:
            assert int(logs[a]["k72"])==int(logs[a]["k192"])==100 and r["k_latency_A"]==132
        else:
            assert r["k_latency_A"]==float(r["k"])
        if a in VARIABLE|set(NORMAL_MATCH)|{"b109_short"}:
            r.update(path="R123",modifier="11_"+a[5:])
        for k in ("p50","p95"):
            r["vs_full_"+k]=float(r[k+"_ms"])/float(time["Full"][k+"_ms"])
        r["passes_full_time"]=int(r["vs_full_p50"]<=.9 and r["vs_full_p95"]<=1.05)
        r["passes_time_and_P"]=r["passes_full_time"]*int(r["p61_guard"])
        for k in summary:
            summary[k]+=int(r[k])
        info["cohorts"]=(info.get("cohorts","")+"|"+tag).lstrip("|")
        tables["measured"].append(r)
    cohorts[tag]=summary


def sizes(evidence):
    folder=f.BASE/"D109j"
    record=folder/"source.json"
    p=folder/"cost.csv"
    meta=json.loads(record.read_text())
    stamp=meta["sources"]["S109/cost.csv"]
    sid=stamp["source"]
    run=json.loads((f.BASE/"runs"/(sid+".json")).read_text())
    assert run["phase"]=="S109" and run["status"]=="passed"
    assert f.digest(p)==meta["tables"][p.name]
    evidence[str(p.relative_to(f.E))]=dict(run=sid,sha256=f.digest(p),upstream=stamp["sha256"],
                                          provenance=f.digest(record))
    out={}
    for row in f.csvread(p):
        a=row["arm"]
        if a not in BUDGET or row["dataset"]!="combined" or row["pool"]!="A":
            continue
        assert a not in out and int(row["n"])==2381
        entries=[tuple(map(int,part.split("x"))) for part in row["distribution"].split("|")]
        assert sum(n for _,n in entries)==2381 and (len(entries)==2)==(a in VARIABLE|BRACKET)
        if a in VARIABLE:
            assert [k for k,_ in entries]==[72,192]
        if a not in VARIABLE|BRACKET:
            assert entries==[(NORMAL_MATCH.get(a,72),2381)]
        means={k:sum(n*fn(x) for x,n in entries)/2381 for k,fn in [
            ("k_avg",lambda x:x),("lm_layer_rows_avg",lambda x:28*(37+x)),
            ("lm_dense_pairs_avg",lambda x:28*(37+x)**2),("projected_avg",lambda x:37+x)]}
        # Rebuild exact means from the integer histogram rather than rounded exports.
        assert all(math.isclose(float(row[k]),v,rel_tol=2.e-6) for k,v in means.items())
        out[a]=dict(k=means["k_avg"],lm_layer_rows=means["lm_layer_rows_avg"],
                    lm_dense_pairs=means["lm_dense_pairs_avg"],projected_rows=means["projected_avg"],
                    schedule_A=row["distribution"],k_min=min(k for k,n in entries),
                    k_max=max(k for k,n in entries))
    assert set(out)==BUDGET
    return out


def cost(a,v,actual):
    if a in ROTATE:
        # Even the uniform layout now requires the full merger bank.
        # Count the rotation dose as one independent real choice per arm.
        _,key,mode=a.split("_")
        meta=dict(arm=a,quality_id=a,h_real=1,actions=1,branches=1,
                  merger_n32=32,middle_8_16_24="---",edge=672,k=192,
                  selector="rank" if key=="A" else "uniform",path="R115",modifier=mode)
        row=gl.shape({**meta,**f.estimate(meta)})
        row.update(dict(zip(f.QKEYS,v[a],strict=True)),layout="angular_"+key,
                   p61_guard=int(f.guard(v[a],v[f.P])),merger_guard=int(f.guard(v[a],v[f.M])))
        return row
    assert a in BUDGET | TEMPLATE
    fixed=a in FIXED
    template=a in TEMPLATE
    gated=not (fixed or a==UNIFORM or (template and a[-1] in "LH"))
    m=32 if gated or fixed else 0
    spec="ttt" if gated else "---"
    h=0 if a==UNIFORM else (1 if gated else 0) if template else (2 if fixed else 4)
    op=("gated_template" if gated else "static_template") if template else (
        "uniform" if a==UNIFORM else "scan")
    meta=dict(arm=a,quality_id=a,h_real=h,branches=1+int(gated),actions=1+int(gated),
              merger_n32=m,middle_8_16_24=spec,edge=672,k=192,selector=op,
              path="R110" if template else "R109",modifier=a[5:],
              template_bytes=192*8*(1+int(gated)) if template else 0)
    rec=gl.shape({**meta,**f.estimate(meta)})
    if a in BUDGET:
        rec.update(actual[a])
    rec["layout"]=("template" if template else "variable" if a in VARIABLE
                   else "dataset_bracket" if a in BRACKET else "fixed")
    rec.update(dict(zip(f.QKEYS,v[a],strict=True)),p61_guard=int(f.guard(v[a],v[f.P])),
               merger_guard=int(f.guard(v[a],v[f.M])))
    return rec


def counts(rows):
    return dict(arms=len(rows),distinct=len({tuple(r[k] for k in f.QKEYS) for r in rows}),
        front=sum(r["quality_front"] for r in rows),pass_P=sum(r["p61_guard"] for r in rows),
        both=sum(r["p61_guard"]*r["quality_front"] for r in rows))


def tails(ev,q,paths,tables):
    start=set(q)
    old.extend(ev,q,paths,"D112")
    records={}
    for r in old.derived(ev,"D112","cost"):
        a,d=r["arm"],r["dataset"]
        if r["product"]!="*" or r["size"]!="all":
            continue
        assert a.startswith("e112_") and d in f.DB
        meta={k:r[k] for k in ("first","second","rule")}
        cell=records.setdefault(a,meta.copy())
        assert all(cell[k]==v for k,v in meta.items()) and d not in cell
        assert int(r["n"])==sum(f.DEN[3*f.DB.index(d)+k] for k in (1,2))
        cell[d]=int(r["calls"])
    assert len(records)==15 and set(records)==set(q)-start
    parent,=(r for r in tables["candidates"] if r["arm"]==PARENT)
    costs={}
    for name,r in records.items():
        second=r["second"]
        n=sum(r[d] for d in f.DB)
        if second=="AP192":
            assert r["first"]=="d16"
            z=gl.binary_cost(name,{name:dict(**r,joint="and")})
        elif second==f.P:
            z=old.diagnostic(name,{name:r})
            z.update(h_real=11,inner_branches=3)
        else:
            assert second==PARENT and r["first"]=="pool69"
            z=dict(first=r["first"],second=second,first_op="peak2_typical",second_op="lm_192_two_actions",
                   min_blocks=32,max_blocks=32,n32=32,taps="8|16|24",merger_bank=1,
                   all_paths_B32=parent["bank_features_B32"],all_paths_retrieval_MAC32=parent["retrieval_MAC32"],
                   extra_calls_A=n,mandatory_lm_calls_A=n,h_real=4,fitted_scalars32=1,inner_branches=2)
        assert z["mandatory_lm_calls_A"]==n and 0<=n<=2381
        cuts=3 if r["rule"]=="both" else 2
        z.update(rule=r["rule"],branches=cuts,fitted_alarm_cuts=cuts)
        costs[name]=z
    return costs


def one_branch(ev,q,paths,tables):
    start=set(q)
    old.extend(ev,q,paths,"D113a")
    new=set(q)-start
    assert new=={"pool69",*{"e113_"+x for x in ("low","high","both","uniform","lf","p8","p16","p32")}}
    parent,=(r for r in tables["candidates"] if r["arm"]==PARENT)
    controls=old.derived(ev,"D113a","cuts")
    calls=old.derived(ev,"D113a","cost")
    def typical(a,n,second,branches,h,inner,cuts):
        return dict(first="pool69",second=second,first_op="peak2_typical",
                    second_op="lm_192" if n else "",min_blocks=32,max_blocks=32,n32=32,
                    taps="8|16|24",merger_bank=1,all_paths_B32=parent["bank_features_B32"],
                    all_paths_retrieval_MAC32=parent["retrieval_MAC32"],extra_calls_A=n,
                    mandatory_lm_calls_A=n,h_real=h,fitted_scalars32=int(a!="pool69"),
                    rule=a[5:] if a!="pool69" else "raw",branches=branches,
                    fitted_alarm_cuts=cuts,inner_branches=inner)
    costs={"pool69":typical("pool69",0,"",1,0,0,1)}
    for a in sorted(new-{"pool69"}):
        signal={(r["early"],r["late"]) for r in controls if r["arm"]==a}
        (x,z),=signal
        by={r["dataset"]:int(r["calls"]) for r in calls if r["size"]=="all" and r["arm"]==a}
        assert set(by)==set(f.DB)
        n=sum(by.values())
        if z==f.P:
            value=old.diagnostic(a,{a:dict(first=x,second=z,**by)})
            value.update(h_real=11,inner_branches=3,rule="above_max",branches=2,fitted_alarm_cuts=2)
        else:
            assert x=="pool69"
            both=a not in ("e113_high","e113_low")
            value=typical(a,n,PARENT if z==PHYSICAL else z,2+int(both),
                          4 if z==PHYSICAL else 1 if z=="uniform" else 3,1+int(z==PHYSICAL),1+int(a!="e113_low"))
        assert value["mandatory_lm_calls_A"]==n and 0<=n<=2381
        costs[a]=value
    return costs


def peak_cost(ev,q,paths,tables):
    # D118 is a quality study on real long/short readouts. Its raw study uses
    # JSON and its compact table has a separate per-file source receipt.
    tag="D118"
    base=f.BASE/tag
    record=base/"source.json"
    meta=json.loads(record.read_text())
    def read(name,source):
        p=base/(name+".csv")
        stamp=meta["sources"][tag+"/"+source+".json"]
        sid=stamp["source"]
        reg=json.loads((f.BASE/"runs"/(sid+".json")).read_text())
        assert reg["status"]=="passed" and reg["phase"]==tag and f.digest(p)==meta["tables"][p.name]
        ev[str(p.relative_to(f.E))]=dict(run=sid,sha256=f.digest(p),upstream=stamp["sha256"],
                                          provenance=f.digest(record))
        return f.csvread(p)
    rows={}
    for r in read("quality","summary"):
        a=r["arm"]
        a=PHYSICAL if a==PARENT else a
        assert r["dataset"] not in rows.setdefault(a,{})
        rows[a][r["dataset"]]=f.hit(r)
    assert set(rows)==PEAK|{PHYSICAL,"b109_short",f.P,f.M}|VARIABLE
    for a,v in rows.items():
        hit=v["VisA"]+v["MVTec"]
        assert q.setdefault(a,hit)==hit
        paths.setdefault(a,[]).append(tag)
    new=set()
    for r in read("cost","cost"):
        a=r["arm"]
        if a not in PEAK or (r["dataset"],r["pool"],r["branch"])!=("combined","A","all"):
            continue
        n,m=(int(r[k]) for k in ("k72","k192"))
        assert n+m==2381 and a not in new
        new.add(a)
        k=(72*n+192*m)/2381
        dense=28*(n*109**2+m*229**2)/2381
        assert math.isclose(k,float(r["k_avg"]),rel_tol=2.e-6)
        assert math.isclose(dense,float(r["lm_dense_pairs_avg"]),rel_tol=2.e-6)
        spec=dict(arm=a,quality_id=a,h_real=4,branches=4,actions=2,merger_n32=32,
                  middle_8_16_24="ttt",edge=672,k=192,selector="scan",path="D118",modifier=a[5:])
        row=gl.shape({**spec,**f.estimate(spec)})
        row.update(k=k,k_min=72 if n else 192,k_max=192 if m else 72,projected_rows=37+k,
            lm_dense_pairs=dense,lm_layer_rows=28*(37+k),schedule_A=f"72x{n}|192x{m}",layout="peak_budget")
        row.update(dict(zip(f.QKEYS,q[a],strict=True)),p61_guard=int(f.guard(q[a],q[f.P])),
                   merger_guard=int(f.guard(q[a],q[f.M])))
        tables["candidates"].append(row)
    assert new==PEAK


def delegated(tag,ev,q,paths,tables):
    before=set(q)
    old.extend(ev,q,paths,tag)
    fresh=set(q)-before
    assert fresh=={"D116":TRANSPORT,"D117a":CASCADE,"D121":JOINT}[tag]
    records={k:{} for k in fresh}
    for r in old.derived(ev,tag,"cost"):
        a,d=r["arm"],r["dataset"]
        if a in fresh and r["size"]=="all" and r["product"]=="*":
            assert d in f.DB and d not in records[a]
            records[a][d]=r
    bytes_total={k:0 for k in fresh}
    if tag in ("D116","D121"):
        cuts=[r for r in old.derived(ev,tag,"cuts") if r["arm"] in fresh]
        assert len(cuts)==27*len(fresh)
        for z in cuts:
            bytes_total[z["arm"]]+=int(z["table_bytes"])
    typical,=(r for r in tables["candidates"] if r["arm"]==PARENT)
    result={}
    for a,pair in records.items():
        assert set(pair)==set(f.DB) and sum(int(r["n"]) for r in pair.values())==2381
        calls=sum(int(r["calls"]) for r in pair.values())
        assert 0<=calls<=2381
        if tag=="D121":
            v=old.diagnostic(a,{a:dict(first="d16",second=f.P,**{d:int(r["calls"]) for d,r in pair.items()})})
            assert v["mandatory_lm_calls_A"]==calls
            blocks=sum(int(r["vision_layers"]) for r in pair.values())
            assert blocks==2381*16+16*calls
            seen8=sum(int(r["field8"]) for r in pair.values())
            assert calls<=seen8<=2381 and sum(int(r["field16"]) for r in pair.values())==2381
            assert all(int(r["field24"])==int(r["field_merger"])==int(r["calls"]) for r in pair.values())
            v.update(h_real=11,inner_branches=3,rule=a[5:],branches=4,fitted_alarm_cuts=3,
                     first_op="peak2_16_then_8",executed_blocks_A=blocks,additional_8_A=seen8,
                     proxy_B_all_products=bytes_total[a])
        elif tag=="D117a":
            rule=a.split("_")[-1]
            v=old.diagnostic(a,{a:dict(first="d8",second=f.P,**{d:int(r["calls"]) for d,r in pair.items()})})
            assert v["mandatory_lm_calls_A"]==calls
            blocks=sum(int(r["vision_layers"]) for r in pair.values())
            v.update(h_real=11,inner_branches=3,rule=rule,branches=7,fitted_alarm_cuts=7,
                     first_op="ordered_peak2_8_16_PKB",executed_blocks_A=blocks)
        else:
            _,chain,mode=a.split("_")
            top=int(mode in ("top","back"))
            if chain=="r69":
                v=dict(first="pool69",second=PARENT,first_op="peak2_typical",second_op="lm_192_two_actions",
                       min_blocks=32,max_blocks=32,n32=32,taps="8|16|24",merger_bank=1,
                       all_paths_B32=typical["bank_features_B32"],
                       all_paths_retrieval_MAC32=typical["retrieval_MAC32"],extra_calls_A=calls,
                       mandatory_lm_calls_A=calls,h_real=4,fitted_scalars32=1,inner_branches=2)
            else:
                assert chain=="d16"
                v=old.diagnostic(a,{a:dict(first="d16",second=f.P,**{d:int(r["calls"]) for d,r in pair.items()})})
                assert v["mandatory_lm_calls_A"]==calls
                v.update(h_real=11,inner_branches=3)
            # Whole-path bound includes the real late fallback if calibration on this side is empty.
            blocks=sum(int(r["executed_blocks"]) for r in pair.values())
            v.update(rule=mode,branches=2+top,fitted_alarm_cuts=1+top+int(chain=="d16"),
                     proxy_B_all_products=bytes_total[a],executed_blocks_A=blocks)
        assert v["min_blocks"]*2381<=blocks<=32*2381
        result[a]=v
    return result


def inventory(tags,times):
    late={"S109","S110","S115","S122","D112","D113a","D116","D117a","D118","D121"}
    tables,ev,summary,cohorts=close.inventory([t for t in tags if t not in late],[t for t in times if t!='TA07'])
    q={r["arm"]:tuple(int(r[k]) for k in f.QKEYS) for r in tables["inventory"]}
    paths={r["arm"]:r["exports"].split("|") for r in tables["inventory"]}
    first=set(q)
    binary={r["arm"]:r for r in tables["binary"]}
    assert PHYSICAL in q and PARENT not in q
    if "D112" in tags:
        binary.update(tails(ev,q,paths,tables))
    if "D113a" in tags:
        assert "D112" in tags
        binary.update(one_branch(ev,q,paths,tables))
    for extra_tag in ("D116","D117a","D121"):
        if extra_tag in tags:
            assert "D112" in tags and "D113a" in tags
            binary.update(delegated(extra_tag,ev,q,paths,tables))
    assert SMALL_BANK<=first
    tables["candidates"].extend(compact_cost(a,q) for a in sorted(SMALL_BANK))
    actual=sizes(ev) if "S109" in tags else {}
    for tag,expected in (("S109",BUDGET),("S110",TEMPLATE|DIAG),("S115",ROTATE),("S122",RESOLUTION|GATE_ONLY)):
        if tag not in tags:
            continue
        extra,sources=f.gather(ev,[tag])
        assert set(extra)-first==expected|{PARENT}
        for a,v in extra.items():
            x=PHYSICAL if a==PARENT else a
            assert q.setdefault(x,v)==v
            paths.setdefault(x,[]).extend(sources[a])
        for a in sorted(expected-DIAG-GATE_ONLY):
            tables["candidates"].append(compact_cost(a,q) if tag=="S122" else cost(a,q,actual))
    if "D118" in tags:
        assert "S109" in tags
        peak_cost(ev,q,paths,tables)
    diagnostics=[dict(arm=a,**dict(zip(f.QKEYS,q.pop(a),strict=True)),exports="|".join(paths.pop(a)),
                      use="fixed_donor_negative_control" if a in DIAG else "extra_grid_gate_replay")
                 for a in sorted((DIAG|GATE_ONLY) & q.keys())]
    if diagnostics:
        tables["counterfactuals"]=diagnostics
    if "TA07" in times:
        assert "S109" in tags and "TA05" in times
        add_online_budget(ev,q,tables,cohorts,"TA07")
    allrows=list(f.qrows(q,paths))
    lang=[r for r in f.qrows({k:v for k,v in q.items() if k not in binary},paths)]
    fixed=[r for r in f.qrows({k:v for k,v in q.items() if k not in BRACKET},paths)]
    lm={r["arm"]:r["quality_front"] for r in lang}
    comparable={r["arm"]:r["quality_front"] for r in fixed}
    blist=[]
    for row in allrows:
        a=row["arm"]
        row["no_bracket_front"]=comparable.get(a,"")
        if a in binary:
            row["scope"]="independent_binary_replay"
            blist.append({**binary[a],**row})
        else:
            row.update(scope="dataset_bracket" if a in BRACKET else "language",language_front=lm[a])
    tables.update(inventory=allrows,binary=blist)
    summary.update(language=counts(lang),all=counts(allrows),binary=counts(blist),
                   no_bracket=counts(fixed),excluded_diagnostics=len(diagnostics))
    oldnames={"D107":{"adjacent","nonadjacent","adjacent_AP192_and","nonadjacent_AP192_and"},
              "S109":BUDGET,"S110":TEMPLATE,"S115":ROTATE,"S122":RESOLUTION,"D118":PEAK,"D116":TRANSPORT,
              "D117a":CASCADE,"D121":JOINT,"SV02":{"resize532"},
              "D112":{k for k in q if k.startswith("e112_")},
              "D113a":{k for k in q if k=="pool69" or k.startswith("e113_")}}
    for tag in [*tags,"D107"]:
        if tag in oldnames:
            subset=[r for r in allrows if r["arm"] in oldnames[tag]]
        else:
            subset=[r for r in allrows if r["arm"].startswith("m"+tag[1:]+"_")]
        summary[tag]=counts(subset)
    expected_binary=75+sum(v for k,v in (("D112",15),("D113a",9),("D116",12),("D117a",2),("D121",3)) if k in tags)
    assert len(blist)==expected_binary and len(lang)+len(blist)==len(q)
    assert len(tables["candidates"])==len({r["arm"] for r in tables["candidates"]})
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
                                         Path(gl.__file__),Path(close.__file__),Path(__file__))}
    command='"$PY" -B evidence_frontier.py '+name+" "+",".join(tags)+" "+",".join(times)
    doc=dict(tables=payload,counts=summary,timing=cohorts,sources=ev,config=config,command=command)
    (root/"source.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    with lock("timing",shared=True):
        publish(sys.argv[1],sys.argv[2].split(","),sys.argv[3].split(","))
