"""Z9. Validate a fixed global-block panel against registered Z5, then pair by image and product."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np

from . import vision_position_audit as z5
from . import vision_subset as subset
from .control_score import digest, read, stable
from .locks import ROOT
from .score_io import check

HISTORY = ROOT/"scores/vision-position-audit-20261228T035257Z-gpu41-a17f3ec8-a9ca-44d0-9191-04211f4b6287"
SUMMARY = "b0eaa7697067825b68972da5de933bb7daffa4162e798671b69ca3484fea9eae"
BLOCKS = (7,15,23,31)
ONLY = tuple(f"only{i}" for i in BLOCKS)
OMIT = tuple(f"omit{i}" for i in BLOCKS)
ROUTES = (*z5.ROUTES,z5.DIFF)


def table(name):
    with (HISTORY/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def historical():
    check(digest(HISTORY/"summary.json")==SUMMARY,"historical audit changed")
    s = read(HISTORY/"summary.json")
    check(s["groups"]==384 and s["replay_exact"] and s["slots_sha256"]==z5.SLOTS
          and all(digest(HISTORY/k)==v for k,v in s["outputs"].items()),"Z5 evidence")
    for module in ("vision_position_audit","vision_position","pixel_audit","score","score_io"):
        check(digest(z5.EXP/"lt"/(module+".py"))==s["source"][module],"Z5 scoring code changed")
    points = [ROOT/"runs"/r["run_id"] for r in s["runs"] if r["label"].startswith("Z5-")]
    check(len(points)==14,"historical grid")
    return s,z5.jobs(ROOT,points)


def plans(modes):
    out = {}
    for name in modes:
        check(name in ONLY+OMIT,"unlisted block")
        group,index = name[:4],int(name[4:])
        blocks = tuple(b for b in BLOCKS if (b==index)==(group=="only"))
        for axis in "hv":
            out[name+"_"+axis] = axis,blocks
    return out


@contextmanager
def registry(extra):
    """Read-only driver, local lookup only. Isolate plan registration from other callers."""
    old = z5.vp.PLANS
    check(not set(extra)&set(old) and z5.vp.GLOBAL==BLOCKS,"unexpected prior plan")
    try:
        z5.vp.PLANS = {**old,**extra}
        yield
    finally:
        z5.vp.PLANS = old


def jobs(paths,modes):
    expected = {(ad,p) for ad in z5.PARENTS for p in plans(modes)}
    todo = {}
    for d in paths:
        c = z5.registered(ROOT,d)
        ad = "e1_map" if c.get("feature") else "m512"
        plan = c["vision_position"]
        subset.activate(c)
        check((ad,plan) in expected and c["label"]==f"Z9-{plan}-{ad}" and
              c["adapter"]==f"z9_{plan}_{ad}" and c["vision_subset"]=="global-subset-v1"
              and c["routes"]==list(z5.ROUTES) and c["arch"]=="m512" and c["k"]==64
              and c.get("micro_eval",4)==4 and c["action"]=="eval" and
              c["manifests"]=={str(ROOT/"manifests"/(p+".jsonl")):z5.rs.LOCKS[p] for p in z5.px.DEVS}
              and not any(c.get(k) for k in ("coordinate_edit","coordinate_cue","tile_factor","key_access",
                  "key_share","selector","context_transfer","context_template","key_depth")),"Z9 policy")
        expected.remove((ad,plan))
        source_check(c)
        todo[ad,plan] = d,c
    check(not expected,"missing Z9 jobs")
    return todo


def source_check(c):
    src = Path(c["source_dir"])
    spec = read(src/"sha256.json")
    check(digest(src/"sha256.json")==c["source_hash"] and
          spec["lt/vision_position.py"]==z5.OPERATOR and
          (c["action"]=="prepare" or spec["lt/vision_position_slots.py"]==z5.SLOTS)
          and (not c.get("vision_subset") or
               spec["lt/vision_subset.py"]==digest(z5.EXP/"lt/vision_subset.py")),"operator provenance")
    for f,h in spec.items():
        if f.startswith("lt/") and f.endswith(".py"):
            check(digest(src/f)==h,"snapshot "+f)


def registration(run_id):
    check(Path(run_id).name==run_id,"invalid run id")
    return read(z5.EXP/"results/runs"/(run_id+".json"))


def prepared(run_id,plan,rows,locks,ev):
    d = ROOT/"runs"/run_id
    rec = registration(run_id)
    check(rec["run_id"]==run_id and rec["action"]=="prepare" and rec["status"]=="passed"
          and rec["acceptance"]["complete"] and rec["acceptance"]["rc"]==0 and
          rec["config_hash"]==digest(d/"config.json") and
          rec["evidence"][0]["sha256"]==digest(d/"evidence.json"),"unregistered prepare")
    c = read(d/"config.json")
    check(c["action"]=="prepare" and rec["label"]==c["label"] and c["vision_position"]==plan
          and c["source_hash"]==rec["working_tree_hash"] and c["manifests"]==ev[1]["manifests"]
          and c["parents"]==rec["parent_run_ids"] and read(d/"exit.json")["status"]=="passed",
          "prepare identity")
    if plan.startswith("global_"):
        z5.vp.validate(c)
    else:
        subset.activate(c)
    source_check(c)
    hashes = read(d/"evidence.json")
    names = ("config.json","exit.json","result.json","images.jsonl","preprocess.json","vision_trace.json")
    check(all(hashes[k]["sha256"]==digest(d/k) for k in names) and
          read(d/"preprocess.json")==read(ev[0]/"preprocess.json"),"prepare artifacts")
    status = Counter()
    with (d/"images.jsonl").open() as stream:
        for r,t,line in zip(rows,read(d/"vision_trace.json"),stream,strict=True):
            v = r["view_id"]
            check(t["status"] in ("hit","write","race_match") and
                  dict(t,status="hit")==locks["trace"][v,plan],"prepare trace")
            check(z5.rs.parse(line)==dict(view_id=v,support_view_ids=r["support_view_ids"][:1],
                  query=t["query"],supports=[t["reference"]["z"]]),"prepare image")
            status[t["status"]] += 1
    a = read(d/"result.json")
    check(a["processed"]==a["items"]==len(rows) and a["complete"] and
          a["position_calls"]==len(rows)-status["hit"] and a["cache_writes"]==status["write"]
          and a["cache_hits"]==2*len(rows)+status["hit"],"prepare accounting")
    return dict(plan=plan,run_id=run_id,label=c["label"],source=c["source_hash"],
                config=rec["config_hash"],evidence=rec["evidence"][0]["sha256"],**dict(status))


def provenance(todo,extra,rows,locks):
    parents = {}
    for plan in ("global_h","global_v",*extra):
        historical_plan = "global_"+plan[-1]
        name = ("Z5" if plan==historical_plan else "Z9")+"-cache-"+plan
        for ad in z5.PARENTS:
            d,c = todo[ad,plan]
            check(c["parents"]==registration(d.name)["parent_run_ids"],"parent drift")
            caches = [x for x in c["parents"] if registration(x)["label"]==name]
            check(len(caches)==1,"missing prepare for "+plan)
            stable(parents,plan,caches[0],"prepare across weights")
            if plan!=historical_plan:
                required = {parents[historical_plan],todo[ad,"identity"][0].name,
                            *(todo[a,historical_plan][0].name for a in z5.PARENTS)}
                check(required<=set(c["parents"]),"missing Z5 endpoints")
    return [prepared(run_id,plan,rows,locks,todo["m512",plan]) for plan,run_id in parents.items()]


def prefix(plan):
    """A change after zero-based block 15 cannot affect H16 or the active wide layout."""
    mode,axis = plan.split("_")
    prev = dict(only7="only7",only15="only15",only23=None,only31=None,
                omit7="only15",omit15="only7",omit23="global",omit31="global")[mode]
    return "identity" if prev is None else prev+"_"+axis


def routes_replay(todo,extra):
    """Post-H16 mirrors cannot alter active vs frozen first ids, including invalid symbols."""
    for p in ("identity",*(k for k in extra if prefix(k)=="identity")):
        for ad in z5.PARENTS:
            d,_ = todo[ad,p]
            by = {route:{} for route in z5.ROUTES}
            with (d/"pred.jsonl").open() as stream:
                for line in stream:
                    q = z5.rs.parse(line)
                    by[q["route"]][q["question_id"]] = q["first_id"],q["logits"]
            report = z5.px.compare(*by.values())
            check(report["first_changed"]==report["logits_changed"]==0,"identical route drift")
            yield dict(plan=p,adapter=ad,**report)


def verify_prefix(extra,rows,cache,locks,values):
    index = {(x["view_id"],x["plan"]):x for x in cache}
    summary = []
    for plan in extra:
        p = prefix(plan)
        for r in rows:
            v = r["view_id"]
            check(index[v,plan]["h16"]==index[v,p]["h16"],"unexpected pre-H16 intervention")
            def selection(m):
                idx,_,pos = locks["input"][v,m,z5.ACTIVE]
                return idx,pos,locks["map"][v,m,z5.ACTIVE]
            check(selection(p)==selection(plan),"active input changed despite identical H16")
            if p=="identity":
                check(locks["input"][v,plan,z5.FIXED]==locks["input"][v,plan,z5.ACTIVE] and
                      locks["map"][v,plan,z5.FIXED]==locks["map"][v,plan,z5.ACTIVE] and
                      all(values[ad,z5.FIXED,plan][v]==values[ad,z5.ACTIVE,plan][v] for ad in z5.PARENTS),
                      "post-H16 fixed/active disagreement")
        def changed(key):
            return sum(index[v,plan][key]!=index[v,"identity"][key] for v in (r["view_id"] for r in rows))
        summary.append(dict(plan=plan,prefix=p if p!=plan else "",views=len(rows),paired_routes=p=="identity",
                            changed_h16=changed("h16"),changed_z=changed("z")))
    return summary


def inputs(only,omit):
    history,todo = historical()
    modes = (ONLY if only else ())+ (OMIT if omit else ())
    extra = plans(modes)
    check(subset.PLANS==plans(ONLY+OMIT), 'block definitions')
    with registry(extra):
        todo.update(jobs(only,ONLY if only else ()))
        todo.update(jobs(omit,OMIT if omit else ()))
        panels,values,locks,replay,meta = z5.collect(ROOT,todo)
        check(all(r["n"]==1536 and r["first_changed"]==r["logits_changed"]==0 for r in replay),
              "Z2-WW identity drift")
        records = {s["run_id"]:s for s in meta["runs"]}
        for old in history["runs"]:
            check(records[old["run_id"]]["hashes"]==old["hashes"] and
                  records[old["run_id"]]["protocol"]==old["protocol"],"historical run drift")
        receipts = provenance(todo,extra,sum(panels.values(),[]),locks)
        same_routes = list(routes_replay(todo,extra))
        print("verified registered answers",len(records),flush=True)
        # Re-read identity and each new cache. Bind old modified caches via the audited Z5 table.
        defaults = z5.PLANS
        try:
            z5.PLANS = ("identity",*extra)
            cache,checks,rope = z5.verify_cache(ROOT,panels,locks)
        finally:
            z5.PLANS = defaults
    previous = table("cache")
    old_native = {r["key"]:r for r in previous if r["plan"]=="identity"}
    check(old_native=={r["key"]:r for r in cache if r["plan"]=="identity"} and
          (not extra or rope==history["rope"]),"native features or rotary mapping")
    previous = [r for r in previous if r["plan"]!="identity"]
    cache += previous
    check(len(cache)==len({r["key"] for r in cache}),"cache alias")
    rows = sum(panels.values(),[])
    prefix_rows = verify_prefix(extra,rows,cache,locks,values)
    tables = dict(cache=cache,checks=checks,replay=replay,routes_replay=same_routes)
    if extra:
        tables["prefix"] = prefix_rows
    meta.update(prepare=receipts,history=SUMMARY,replay_exact=True,groups=len(rows),plans=extra,rope=history["rope"],
                history_cache_entries=len(previous),wide_checks=len(checks),slots_sha256=z5.SLOTS,
                operator=z5.OPERATOR,installer=digest(z5.EXP/"lt/vision_subset.py") if extra else None,
                min_cpu_overlap=min(v["cpu_top64_overlap"] for v in checks),max_abs=max(v["max_abs"] for v in checks))
    return panels,values,locks,tables,meta,modes


def contrasts(m):
    """Paired, oriented (after minus before), including the full-minus-omitted marginal."""
    z,g = m["identity"],m["global"]
    out = z5.contrasts(z,g,m["window"],m["all"])
    if not set(m)&set(ONLY+OMIT):
        return out
    check(set(ONLY)<=set(m) and (not set(m)&set(OMIT) or set(OMIT)<=set(m)),"partial block grid")
    for i in BLOCKS:
        single = m[f"only{i}"]
        out[f"only{i}"] = z,single
        if f"omit{i}" in m:
            rest = m[f"omit{i}"]
            out[f"omit{i}"] = z,rest
            out[f"add{i}"] = rest,g
            out[f"context{i}"] = single-z,g-rest
    out["nonadditive"] = sum(m[k]-z for k in ONLY),g-z
    for a,b in combinations(ONLY,2):
        out[f"{b}_minus_{a}"] = m[a],m[b]
    return out


def paired(modes, matrix, labels, products, draws, seed, info, directional=False):
    """matrix[mode,workpiece,endpoint], common bootstrap weights for every arm."""
    check(matrix.shape==(len(modes),len(products),len(labels)) and np.isfinite(matrix).all(),"metric grid")
    effects = contrasts(dict(zip(modes,matrix,strict=True)))
    delta = np.column_stack([b-a for a,b in effects.values()])
    reps = z5.bootstrap(delta,products,draws,seed)
    ci = None if reps is None else np.percentile(reps,[2.5,97.5],axis=0)
    for i,(name,(a,b)) in enumerate(effects.items()):
        for j,label in enumerate(labels):
            c = i*len(labels)+j
            d = delta[:,c]
            r = dict(**info,effect=name,metric=label,n=len(d),products=len(set(products)))
            if directional:
                r.update(value=d.mean())
            else:
                r.update(before=a[:,j].mean(),after=b[:,j].mean(),delta=d.mean(),
                         up=int((d>0).sum()),down=int((d<0).sum()))
            yield dict(**r,lo=None if ci is None else ci[0,c],hi=None if ci is None else ci[1,c])


def null_mean(raw,groups):
    """Expectation of permuting anchors within group, conditional on marginal counts."""
    out = np.empty_like(raw)
    by = defaultdict(list)
    for i,g in enumerate(groups):
        by[g].append(i)
    for ids in by.values():
        out[:,:,ids] = raw[:,:,ids].mean(axis=2,keepdims=True)
    return out


def specificity(rows,by,modes,draws,seed,info):
    """Paired H/V response. Freeze the anchor to the shared identity even on active."""
    for anchor in ("truth","raw_prior","forced_prior","forced_wrong"):
        if rows[0]["visibility"]!="visible" and anchor in ("truth","forced_wrong"):
            continue
        ids,targets,products,cameras = [],[],[],[]
        for r in rows:
            v = r["view_id"]
            old = by[z5.FIXED]["identity"][v]["loc"]
            y = r["loc"] if anchor=="truth" else old["raw" if anchor=="raw_prior" else "forced"]
            if y not in z5.px.QUADS or (anchor=="forced_wrong" and y==r["loc"]):
                continue
            ids.append(v)
            products.append(r["category"])
            cameras.append((r["category"],r["camera"]))
            targets.append(z5.px.QUADS.index(y))
        if not ids:
            continue
        raw = np.zeros((2,len(modes),len(ids),4,4))
        for i,route in enumerate(z5.ROUTES):
            for j,mode in enumerate(modes[1:],1):
                for k,v in enumerate(ids):
                    h,t = [by[route][mode+"_"+axis][v]["loc"] for axis in "hv"]
                    for l,y in enumerate(z5.px.QUADS):
                        a,b = [z5.px.specific_response(x,y) for x in (h,t)]
                        raw[i,j,k,l,:3] = (a-b)/2
                        raw[i,j,k,l,3] = (a[2]*(not h["tied"])-b[2]*(not t["tied"]))/2
        def pick(x):
            return x[:,:,np.arange(len(ids)),targets]
        obs = pick(raw)
        null = pick(null_mean(raw,products))
        estimates = dict(observed=obs,within_product_null=null,excess=obs-null)
        if anchor=="truth":
            estimates["camera_excess"] = obs-pick(null_mean(raw,cameras))
        for basis,x in estimates.items():
            for route,matrix in zip(ROUTES,(*x,x[1]-x[0]),strict=True):
                yield from paired(modes,matrix,("logit","raw","forced","unique"),products,draws,seed,
                                  dict(**info,route=route,anchor=anchor,basis=basis),True)


def metric_array(rows,points,measure):
    obs = [[measure(r,p) for r in rows] for p in points]
    keys = list(obs[0][0])
    check(all(list(v)==keys for block in obs for v in block),"endpoint order")
    return np.array([[list(v.values()) for v in block] for block in obs],float),keys


def summarize(panels,values,locks,extra,draws,seed):
    tables = defaultdict(list)
    modes = ("identity",*z5.MODES,*extra)
    for panel,part in [*panels.items(),("pooled",sum(panels.values(),[]))]:
        for group in ("visible","normal","invisible","tiny"):
            rows = [r for r in part if group in z5.slices(r)]
            if not rows or (group=="tiny" and panel!="pooled"):
                continue
            products = [r["category"] for r in rows]
            meta = dict(panel=panel,subset=group)
            for ad in z5.PARENTS:
                by = {route:{p:answers for (a,t,p),answers in values.items() if (a,t)==(ad,route)}
                      for route in z5.ROUTES}
                tables["specificity"].extend(specificity(rows,by,modes,draws,seed,dict(**meta,adapter=ad)))
                for axis in "hv":
                    points = ["identity",*(m+"_"+axis for m in modes[1:])]
                    info = dict(**meta,axis=axis)
                    if ad=="m512":
                        geo,keys = metric_array(rows,points,lambda r,p:z5.geometry(locks,r["view_id"],p,axis))
                        tables["geometry"].extend(paired(modes,geo,keys,products,draws,seed,info))
                    data = []
                    for route in z5.ROUTES:
                        def measure(r,p):
                            v = r["view_id"]
                            return z5.metrics(r,by[route][p][v],by[route]["identity"][v],axis)
                        matrix,labels = metric_array(rows,points,measure)
                        data.append(matrix)
                        if rows[0]["visibility"]=="visible":
                            details = dict(**info,adapter=ad,route=route)
                            for mode in modes[1:]:
                                for key in ("raw","forced"):
                                    tables["moves"].extend(z5.px.movements(rows,by[route],axis,mode,key,details))
                    for route,x in zip(ROUTES,(*data,data[1]-data[0]),strict=True):
                        tables["effects"].extend(paired(modes,x,labels,products,draws,seed,
                                                       dict(**info,adapter=ad,route=route)))
    return tables


def replay_tables(tables,intervals):
    """Compare every historical estimand and transition. CI only for identical draws and seed."""
    matched = {}
    for name in ("effects","specificity","geometry","moves"):
        old = table(name)
        keys = [k for k in old[0] if k not in ("n","products","before","after","delta","up","down",
                                               "value","lo","hi","source_n","total")]
        def label(x):
            return tuple(x[k] for k in keys)
        ref = {label(r):r for r in old}
        check(len(old)==len(ref),"duplicate historical estimand")
        for new in tables[name]:
            row = ref.pop(label(new),None)
            if not row:
                continue
            for k in row.keys()-set(keys):
                if intervals or k not in ("lo","hi"):
                    check((row[k]=="" and new[k] is None) or
                          (row[k]!="" and new[k] is not None and abs(float(row[k])-new[k])<1e-9),
                          f"historical {name}.{k} drift at {label(row)}")
        check(not ref,"missing historical "+name)
        matched[name] = len(old)
    return matched


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight",action="store_true")
    group.add_argument("--runs",type=Path,nargs=16)
    cli.add_argument("--omit-runs",type=Path,nargs=16)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--bootstrap",type=int,default=2000)
    cli.add_argument("--seed",type=int,default=20261228)
    args = cli.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and args.bootstrap>0 and args.seed>=0 and
          not (args.preflight and args.omit_runs) and args.out.resolve().parent==(ROOT/"scores").resolve()
          and not args.out.is_symlink() and (not args.out.exists() or not any(args.out.iterdir())),
          "CPU, complete grid and fresh scores directory required")
    panels,values,locks,tables,meta,extra = inputs(args.runs or [],args.omit_runs or [])
    print("computing paired estimates",extra,flush=True)
    tables.update(summarize(panels,values,locks,extra,args.bootstrap,args.seed))
    s = read(HISTORY/"summary.json")
    intervals = (args.bootstrap,args.seed)==(s["bootstrap"],s["seed"])
    matched = replay_tables(tables,intervals)
    modules = ("vision_subset_audit","vision_subset","vision_position_audit","vision_position","pixel_audit",
               "field_order","reference_score","score","score_io","tile_audit","control_score")
    meta.update(command=sys.argv,bootstrap=args.bootstrap,seed=args.seed,history_path=str(HISTORY),
                source={m:digest(z5.EXP/"lt"/(m+".py")) for m in modules},cache_entries=len(tables["cache"]),
                replay_tables=matched,replay_intervals=intervals,preflight=args.preflight,tolerance=z5.px.TOL)
    z5.px.save(args.out,tables,meta)
    print("verified Z5 rows",matched,"intervals",intervals,flush=True)


if __name__=="__main__":
    main()
