"""Multi-protocol E003 reviews. Six task axes, distinct readout types and separate timing cohorts."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

from control import lock
import frontier as f
import detector_frontier as old


NEW_BINARY = "D102a"
MODES = {"S97":"m97_", "S104":"m104_"}
DENSE = {"m97_336":336, "m97_392":392}
TASKS = sum(f.DEN[i] for i in (1,2,4,5))


def binary_cost(arm, routes):
    if arm not in routes or "joint" not in routes[arm]:
        return old.diagnostic(arm,routes)
    r = routes[arm]
    x,y = r["first"],r["second"]
    assert x in ("d16","d8d16","d8")
    assert y in (*old.LM,"AP192","ag","d16") and r["joint"] in ("and","or")
    a = old.base(x)
    taps = set(a[2])
    if y in ("AP192","d16"):
        taps.add(16)
    elif y==f.P:
        taps.update((8,16,24))
    bank = int(y in ("ag",f.P,f.M))
    h = 11 if y in (f.P,f.M) else 0
    calls = sum(r[d] for d in f.DB)
    full = y!="d16"
    op = {"AP192":"lm_192_template","ag":"lm_192_rank_update","d16":"peak2"}
    which = op[y] if y in op else old.base(y)[-1]
    return dict(first=x,second=y,first_op=a[-1],second_op=which,rule=r["joint"],
                min_blocks=a[0],max_blocks=32 if full else 16,n32=32,taps="|".join(map(str,sorted(taps))),
                merger_bank=bank,all_paths_B32=32*(bank*f.MERGE+len(taps)*f.MID),
                all_paths_retrieval_MAC32=32*(bank*576**2*3584+len(taps)*2304**2*1280),
                extra_calls_A=calls,mandatory_lm_calls_A=calls*int(full),branches=2,h_real=h,
                fitted_scalars32=a[5] if y not in (f.P,f.M) else None,
                fitted_alarm_cuts=2,inner_branches=3 if y in (f.P,f.M) else 1)


def diagnostic_routes(evidence):
    routes = {}
    for tag in ("D96",NEW_BINARY):
        for r in old.derived(evidence,tag,"cost"):
            if r["product"]!="*" or r["size"]!="all":
                continue
            rule = {"joint":r["rule"]} if tag==NEW_BINARY else {}
            info = dict(first=r["first"],second=r["second"],**rule)
            x = routes.setdefault(r["arm"],info.copy())
            assert all(v==x[k] for k,v in info.items())
            d = r["dataset"]
            assert d not in x and int(r["n"])==sum(f.DEN[(0 if d=="VisA" else 3)+i] for i in (1,2))
            x[d]=int(r["calls"])
            assert 0<=x[d]<=int(r["n"])
    assert len(routes)==37 and sum("joint" in r for r in routes.values())==26
    return routes


def lm_cost(a):
    """Additional language paths, for which the edge no longer fixes the physical tower width."""
    if a.startswith("m97_"):
        k = (DENSE[a]//28)**2 if a in DENSE else (144 if a=="m97_coarse" else 192)
        tag,edge = "R97", DENSE.get(a,"672/336")
        # The reconstruction score is only used by the mixed methods listed in the design.
        selector = "dense" if a in DENSE else "mixed"
        modifier = a[4:]
        queries = 4*k
        h = int(a=="m97_local") # clamp denominator to one luminance level
        m = 0
        note = "fixed_resolution" if a in DENSE else (
            "no_fine_cells" if k==144 else "fine16_of144")
    else:
        assert a.startswith("m104_")
        tag,edge,k,queries,h = "R104",672,192,2304,0
        selector,modifier = a.split("_")[1:]
        m = 32 if selector=="risk" else 0
        note = "vertical_triples" if selector=="static" else "macro2x2"
    return dict(arm=a,quality_id=a,h_real=h,branches=1,actions=1,merger_n32=m,middle_8_16_24="---",
                selector=selector,edge=edge,k=k,path=tag,modifier=modifier,vision_rows=queries,
                retrieval_basis="shape_at_n32",bank_features_B32=m*f.MERGE,merger_pairs32=m*576**2,
                middle_pairs32=0,retrieval_MAC32=m*576**2*3584,layout=note)


def shape(row):
    v = int(row["vision_rows"])
    t = int(row["k"])+37
    row.update(vision_layer_rows=32*v,vision_global_pairs=4*v*v,
               lm_layer_rows=28*t,lm_dense_pairs=28*t*t,projected_rows=t)
    return row


def inventory(tags, times):
    """Read only verified, compact score and runtime exports. Keep distinct time rows by cohort."""
    evidence = {}
    q,paths = f.gather(evidence,old.B01.read_text().split()+list(old.SCORED)+list(tags))
    lm = set(q)
    pure = list(f.qrows(q,paths))
    projected = {r["arm"]:r["quality_front"] for r in pure}
    for tag in (*old.REST,NEW_BINARY):
        old.extend(evidence,q,paths,tag)
    rows = list(f.qrows(q,paths))
    binary = set(q)-lm
    routes = diagnostic_routes(evidence)
    assert set(routes)<=binary
    diagnostics = []
    for r in rows:
        a = r["arm"]
        r["scope"] = "language" if a in lm else "independent_binary_replay"
        if a in lm:
            r["language_front"]=projected[a]
        else:
            diagnostics.append(dict(**r,**binary_cost(a,routes)))
    assert len(diagnostics)==len(binary)==71
    base = f.csvread(old.REF)
    if "resize532" in lm:
        z, = (r for r in base if r["arm"]=="resize532")
        z.update(quality_id="resize532",path="V02")
    for a in sorted(lm):
        if a.startswith("r68_"):
            base.append(dict(arm=a,quality_id=a,h_real=0,branches=1,actions=1,merger_n32=32,
                middle_8_16_24="---",selector="centered_gram",edge=672,k=192,path="R68",modifier=a[4:]))
    mixed = {a for a in lm if a.startswith(tuple(MODES.values()))}
    for tag,prefix in MODES.items():
        assert sum(a.startswith(prefix) for a in mixed)==({"S97":12,"S104":11}[tag] if tag in tags else 0)
    existing = {a:q[a] for a in lm-mixed}
    paths = {r["arm"]:r for r in f.catalogue(base,existing,{}, {})}
    for a in sorted(mixed):
        v = q[a]
        paths[a]=dict(**lm_cost(a),**dict(zip(f.QKEYS,v,strict=True)),p61_guard=int(f.guard(v,q[f.P])),
                      merger_guard=int(f.guard(v,q[f.M])))
    assert {a for a in lm if f.guard(q[a],q[f.P])} <= {p["quality_id"] for p in paths.values()}
    candidates = [shape(r) for r in paths.values()]
    measured = []
    for cohort in times:
        timing,pairs = f.timing(evidence,cohort)
        trial = [r for r in f.catalogue(base,existing,timing,pairs) if r["arm"] in timing]
        assert len(trial)==len(timing)
        for r in trial:
            assert r["timing_run"]==cohort
            tag = r["arm"]
            full = timing["Full"]
            for field in ("p50","p95"):
                r["vs_full_"+field] = float(r[field+"_ms"])/float(full[field+"_ms"])
            r["passes_full_time"] = int(r["vs_full_p50"]<=.9 and r["vs_full_p95"]<=1.05)
            r["passes_time_and_P"] = r["passes_full_time"]*r["p61_guard"]
            measured.append(shape(r))
            ref = paths[tag]
            ref["cohorts"] = (ref.get("cohorts","")+"|"+cohort).lstrip("|")
    def counts(items):
        return dict(arms=len(items),distinct=len({q[r["arm"]] for r in items}),
                    front=sum(r["quality_front"] for r in items),pass_P=sum(r["p61_guard"] for r in items),
                    both=sum(r["p61_guard"]*r["quality_front"] for r in items))
    summary = {k:counts(x) for k,x in (("language",pure),("all",rows),("binary",diagnostics))}
    for tag,prefix in MODES.items():
        if tag in tags:
            summary[tag] = counts([r for r in rows if r["arm"].startswith(prefix)])
    summary[NEW_BINARY] = counts([r for r in diagnostics if r.get("rule")])
    cohorts = {t:dict(Counter({k:sum(int(r.get(k,0)) for r in measured if r["timing_run"]==t)
           for k in ("a_front","resource_front","passes_time_and_P")})) for t in times}
    return dict(inventory=rows,candidates=candidates,binary=diagnostics,measured=measured),evidence,summary,cohorts


def publish(name,tags,times):
    assert name.isalnum() and len(set(tags))==len(tags) and len(set(times))==len(times)>0
    assert set(tags)<=set(MODES)|{"SV02"} and set(times)<={"TA01","TA03"}
    tables,ev,summary,cohorts = inventory(tags,times)
    print(summary,cohorts,flush=True)
    if name=="review":
        return
    root = f.BASE/name
    root.mkdir(exist_ok=False)
    payload = {k+".csv":f.write(root,k,rows) for k,rows in tables.items()}
    config = {p.name:f.digest(p) for p in (old.B01,old.REF,Path(f.__file__),Path(old.__file__),Path(__file__))}
    command = '"$PY" -B allocation_frontier.py '+name+" "+",".join(tags)+" "+",".join(times)
    doc = dict(tables=payload,counts=summary,timing=cohorts,sources=ev,config=config,command=command)
    (root/"source.json").write_text(json.dumps(doc,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    with lock("timing",shared=True):
        publish(sys.argv[1],tuple(x for x in sys.argv[2].split(",") if x),sys.argv[3].split(","))
