"""A13. Select within each fixed K16 route, then recheck the frozen contrasts."""
import argparse
import ast
import csv
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from . import fit_choice as fc, fit_read as fr, gradient_choice as gc, peak_choice as pc
from . import specialist_probe as sp, specialist_train as st
from .locks import ROOT, digest
from .records import new
from .score_io import check, unique_keys
from .view_choice import jobs

RECEIPT = "specialist_choices.json"
OUTPUTS = {RECEIPT, "sources.csv", "training.csv", "grid.csv", "decisions.csv",
           "metrics.csv", "cost.csv", "points.csv"}
GROUPS = tuple((a,r) for a in sp.ARCHES for r in sp.ROUTES)
MODES = ("base","slow")
OPTIONS = tuple((m,t) for t in sp.STEPS for m in MODES)
# One 4x4 pool over each nonoverlapping tile of the 16x16 reference.
POOL = [[16*(i+y)+j+x for y in range(4) for x in range(4)]
        for i in range(0,16,4) for j in range(0,16,4)]
RUN_MODULES = ("specialist_probe","host","routes","routes_map","learn","data")


def read(path):
    return json.loads(path.read_bytes(),object_pairs_hook=unique_keys)


def modules():
    return {m:digest(Path(__file__).with_name(m+".py")) for m in
            (*RUN_MODULES,"specialist_choice","specialist_train","fit_choice","fit_probe","fit_read",
             "fit_null","fit_recall","gradient_choice","peak_choice","view_choice","scale_choice",
             "field_order","reference_score","score_io")}


def candidates():
    return [(a,r,m,t) for a,r in GROUPS for m,t in (("start",0),*OPTIONS)]


def key(row):
    return row["arch"],row["route"],row["mode"],row["step"]


def header(k):
    a,r,m,t = k
    return dict(arch=a,route=r,mode=m,step=t,lr=sp.RATES.get(m))


def choose(data,w):
    check(set(data) == set(candidates()), "incomplete six-way grid")
    grid = []
    for a,r in GROUPS:
        loss = np.stack([data[a,r,m,t]["ce"] for m,t in OPTIONS])
        check((loss>=0).all(),"negative CE")
        # argmin resolves exact ties by earlier step, then base. Start has no vote.
        best,_,freq,_,gaps = fc.select(loss,w)
        per_rate = {}
        for m in MODES:
            indices = [i for i,k in enumerate(OPTIONS) if k[0] == m]
            j,_,p,_,_ = fc.select(loss[indices],w)
            for i,index in enumerate(indices):
                per_rate[index] = int(i == j),float(p[i])
        for i,(m,t) in enumerate(OPTIONS):
            lo,hi = fc.ci(gaps[:,i])
            flag,p = per_rate[i]
            grid.append(dict(header((a,r,m,t)),ce=float(loss[i].mean()),selected=int(i==best),
                             frequency=float(freq[i]),rate_selected=flag,rate_frequency=p,
                             gap=float((loss[i]-loss[best]).mean()),lo=lo,hi=hi))
    return grid,[v for v in grid if v["selected"]]


def endpoints(decisions):
    check(tuple(key(v)[:2] for v in decisions) == GROUPS, "missing or duplicate decision")
    cells = {}
    for v in decisions:
        a,r,m,t = key(v)
        check(v["selected"] == 1 and type(t) is int and (m,t) in OPTIONS,"invalid decision")
        cells[a,r,"start"] = a,r,"start",0
        for rate in MODES:
            cells[a,r,rate] = a,r,rate,192
        cells[a,r,"chosen"] = a,r,m,t
    return cells


def release(decisions,refs):
    check(set(refs) == set(candidates()) and all(re.fullmatch("[a-f0-9]{64}",h) for h in refs.values())
          and all(refs[a,"wide","start",0] == refs[a,"div","start",0] for a in sp.ARCHES),
          "wrong weights or inconsistent starting points")
    required = sorted(set(endpoints(decisions).values()))
    todo = {sp.plan("recheck",*k)["label"]:refs[k] for k in required}
    check(len(todo) == len(required),"duplicate evaluation label")
    return dict(required=[list(k) for k in required],evaluations=todo,
                selected_weights=[[*k,refs[k]] for k in required])


def selection(data,sources,w):
    grid,decisions = choose(data,w)
    refs = {key(v):v["checkpoint_sha256"] for v in sources}
    return dict(version=sp.VERSION,panels=sp.LOCK,preregistration=sp.PLAN_SHA,anchor=sp.ANCHOR_SHA,
                training_grid=sp.TRAIN_SHA,training=digest(st.TRAIN_DIR/"summary.json"),
                provenance=fr.sha(sources),candidate_weights=[[*k,refs[k]] for k in candidates()],
                grid=grid,decisions=decisions,**release(decisions,refs))


def audit_receipt(path):
    """Light audit for dispatch. Recheck scoring also recomputes selection from raw data."""
    d = path.parent
    check(path.name == RECEIPT and d.parent == ROOT/"scores" and path.resolve() == path
          and (d/"summary.json").resolve() == d/"summary.json","choice path")
    report,c = read(d/"summary.json"),read(path)
    check(report["stage"] == "select" and report["choice"] is None and report["modules"] == modules()
          and report["seed"] == fc.SEED and report["draws"] == fc.DRAWS
          and report["version"] == c["version"] == sp.VERSION and c["panels"] == sp.LOCK
          and report["panel"] == sp.LOCK["a6_select"] and c["anchor"] == sp.ANCHOR_SHA
          and report["preregistration"] == c["preregistration"] == sp.PLAN_SHA
          and report["training_grid"] == c["training_grid"] == sp.TRAIN_SHA
          and report["training"] == c["training"] == digest(st.TRAIN_DIR/"summary.json")
          and set(report["outputs"]) == OUTPUTS
          and all((d/f).resolve() == d/f and digest(d/f) == h for f,h in report["outputs"].items()),
          "selection locks")
    grid = c["grid"]
    check([key(r) for r in grid] == [k for k in candidates() if k[3]]
          and all(type(r["step"]) is int and math.isfinite(r["ce"]) and r["ce"]>=0
                  and r["lr"] == sp.RATES[r["mode"]] and r["selected"] in (0,1)
                  and r["rate_selected"] in (0,1) and 0<=r["frequency"]<=1 and 0<=r["rate_frequency"]<=1
                  for r in grid), "grid coverage")
    for a,r in GROUPS:
        block = [v for v in grid if key(v)[:2] == (a,r)]
        for mode in (*MODES,None):
            rows = [v for v in block if not mode or v["mode"] == mode]
            prefix = "rate_" if mode else ""
            check([v for v in rows if v[prefix+"selected"]] == [min(rows,key=lambda v:v["ce"])]
                  and math.isclose(sum(v[prefix+"frequency"] for v in rows),1.),"minimum or tie order")
    winners = [v for v in grid if v["selected"]]
    check(winners == c["decisions"],"wrong decisions")
    for name,expected in (("grid",grid),("decisions",winners)):
        with (d/(name+".csv")).open() as f:
            check(list(csv.DictReader(f)) == [{k:str(x) for k,x in v.items()} for v in expected],
                  "mismatched "+name)
    with (d/"sources.csv").open() as f:
        src = list(csv.DictReader(f))
    for v in src:
        for field in ("step","predictions"):
            v[field] = int(v[field])
        v["max_error"] = float(v["max_error"])
    check([key(v) for v in src] == candidates() and fr.sha(src) == c["provenance"],"selection sources")
    accepted = st.accepted(st.TRAIN_DIR)
    for v in src:
        k = key(v)
        check(v["stage"] == "select" and v["label"] == sp.plan("select",*k)["label"]
              and v["weights"] == accepted[k]["weights"] and v["parent"] == accepted[k]["run"]
              and v["checkpoint_sha256"] == accepted[k]["sha256"],"selection parent")
    refs = {key(v):v["checkpoint_sha256"] for v in src}
    check(c["candidate_weights"] == [[*k,refs[k]] for k in candidates()] and
          all(c[k] == value for k,value in release(winners,refs).items()),"recheck release")
    return c


def triplet(d,c,row,panel,i,j,layout,pred,locks,anchors):
    route, = c["routes"]
    check(route in sp.ROUTES and (layout["panel"],layout["index"],layout["id"],layout["view_id"],
          layout["route"]) == (panel,i,j,row["view_id"],route),"layout order or route")
    ref,query = layout["slots"]
    for s,name in ((ref,"pool"),(query,route)):
        ids = s["idx"]
        meta = dict(name=name,k=16,hw=[16,16])
        if name == "pool":
            meta["grid"] = [4,4]
        check(set(s) == {"idx","meta","sources","feature_sha256"} and s["meta"] == meta
              and re.fullmatch("[a-f0-9]{64}",s["feature_sha256"])
              and len(ids) == 16 and ids == sorted(set(ids)) and all(type(x) is int and 0<=x<256 for x in ids)
              and (s["sources"] == POOL and ids == [g[0] for g in POOL] if name == "pool"
                   else s["sources"] == [[x] for x in ids]),"wrong K16 layout")
    support = row["support_view_ids"][:1]
    fr.stable(locks,("ref",support[0]),fr.sha(ref))
    for field,p,pos in zip(fr.SINGLES,pred,layout["positions"],strict=True):
        q = row["questions"][field]
        check(p["run_id"] == d.name and p["adapter"] == c["adapter"] and p["route"] == route
              and p["group_id"] == row["group_id"] and p["object_id"] == row["object_id"]
              and p["view_id"] == row["view_id"] and p["support_view_ids"] == support
              and (p["panel"],p["index"],p["layout_id"]) == (panel,i,j)
              and p["field"] == field and p["question_id"] == q["question_id"]
              and p["prompt_sha256"] == sha256(q["prompt"].encode()).hexdigest()
              and p["kq"] == 16 and p["kr"] == [16] and p["kextra"] == 0
              and all(type(x) is int for x in (p["kq"],*p["kr"],p["kextra"],p["length"],p["index"],p["layout_id"])),
              "question alignment or visual budget")
        check(type(p["first_id"]) is int and p["first_id"]>=0 and
              fr.tokenizer().decode([p["first_id"]],skip_special_tokens=False) == p["pred"]
              and (pos,p["length"]) == fr.positions(q["prompt"],tuple(ref["idx"]),tuple(query["idx"])),
              "first token or position")
        check(type(p["target"]) is int and type(p["ce"]) in (float,int)
              and isinstance(p["logits"],list) and all(type(x) in (float,int) for x in p["logits"]),"numeric prediction")
    item = fr.observation(row,pred)
    h = fr.sha([row["view_id"],route,support,[p["question_id"] for p in pred],
                [p["length"] for p in pred],layout["slots"]])
    fr.stable(locks,("input",route,row["view_id"]),(h,tuple(layout["positions"])))
    if panel == sp.ANCHOR:
        check(anchors[route][i] == h,"anchor differs from actual training input")
    return item


def run(d,k,locks,anchors,parent,choice):
    stage = "recheck" if choice else "select"
    recipe = sp.plan(stage,*k)
    c = read(d/"config.json")
    check(all(c[f] == v for f,v in recipe.items())
          and c["routes"] == [k[1]] and c["k"] == 16 and c["ref_k"] == [16]
          and c.get("fit_choice") == (str(choice) if choice else None)
          and c.get("fit_choice_sha256") == (digest(choice) if choice else None),"evaluation job")
    check(c["init"] == parent["init"] and c["fit_owner"] == parent["owner"]
          and c["init_sha256"] == parent["sha256"] and len(c["parents"]) == 7
          and c["parents"][-1] == parent["run"],
          "unaccepted training weight")
    manifests = {str(st.manifest(sp.HOLD[stage])):sp.LOCK[sp.HOLD[stage]]}
    if not choice:
        manifests[str(st.manifest(sp.ANCHOR))] = sp.ANCHOR_SHA
    check(c["manifests"] == manifests and all((d/f).resolve() == d/f for f in
          ("pred.jsonl","layouts.jsonl.gz","result.json","config.json")), "unexpected inputs")
    cfg,evidence = fr.receipt(d,"eval")
    check(cfg == c, "configuration changed")
    src = Path(c["source_dir"])
    hashes = read(src/"sha256.json")
    for m in RUN_MODULES:
        name = "lt/"+m+".py"
        check(digest(src/name) == hashes[name] == digest(Path(__file__).with_name(m+".py")),
              "changed evaluation source "+name)
    worker = src/"lt/worker.py"
    check(digest(worker) == hashes["lt/worker.py"],"changed worker")
    for file in (worker,Path(__file__).with_name("worker.py")):
        fn, = (f for f in ast.parse(file.read_text()).body if getattr(f,"name",None) == "task_ce")
        fr.stable(locks,"task_ce",ast.dump(fn))
    for f in ("env_hash","dataset_revision","model_revision","precision","attention"):
        fr.stable(locks,f,c[f])
    rows,tags = [],[]
    for path,h in c["manifests"].items():
        panel = Path(path).stem
        group,hp = fr.manifest(panel)
        check(h == hp, "manifest digest")
        rows.extend(group)
        tags.extend((panel,i) for i in range(len(group)))
    check(tags == sp.check_lock(c,rows), "panel order")
    result = read(d/"result.json")
    n = len(rows)
    check(result["weights"] == parent["weights"] and result["fit_probe"] == sp.VERSION
          and result["checkpoint"] == k[3] and result["items"] == result["processed"] == n
          and result["cache_hits"] == 2*n and result["cache_writes"] == 0
          and result["predictions"] == 3*n and set(result["counts"]) == set(result["panel_ce"]) == set(c["panels"]),
          "coverage, cache or loaded weight")
    obs = {p:[] for p in c["panels"]}
    with gzip.open(d/"layouts.jsonl.gz","rt") as layouts,(d/"pred.jsonl").open() as answers:
        for j,(row,(panel,i)) in enumerate(zip(rows,tags,strict=True)):
            layout = json.loads(next(layouts),object_pairs_hook=unique_keys)
            pred = [json.loads(next(answers),object_pairs_hook=unique_keys) for _ in range(3)]
            obs[panel].append(triplet(d,c,row,panel,i,j,layout,pred,locks,anchors))
        check(not answers.readline() and not layouts.readline(),"trailing predictions or layouts")
    arrays = {}
    for panel,items in obs.items():
        arr = {f:np.array([item[f] for item in items],dtype=float) for f in items[0]}
        check(len(items) == result["counts"][panel] == len(fr.manifest(panel)[0]) and
              math.isclose(float(arr["ce"].mean()),result["panel_ce"][panel],rel_tol=0,abs_tol=2e-6),
              "panel CE mismatch")
        arrays[panel] = arr
    a,r,m,t = k
    return arrays,dict(arch=a,route=r,mode=m,step=t,stage=stage,label=c["label"],run=d.name,
                       parent=parent["run"],checkpoint_sha256=parent["sha256"],weights=parent["weights"],
                       config=digest(d/"config.json"),evidence=digest(d/"evidence.json"),source_hash=c["source_hash"],
                       layout_sha256=evidence["layouts.jsonl.gz"]["sha256"])


def collect(rows,parents,locks,choice=None,frozen=None):
    check((choice is None) == (frozen is None),"mixed stages")
    stage = "recheck" if choice else "select"
    tag = sp.HOLD[stage]
    keys = [tuple(k) for k in frozen["required"]] if choice else candidates()
    names = [sp.plan(stage,*k)["label"] for k in keys]
    check(len(set(names)) == len(keys),"duplicate label")
    anchors = {} if choice else {r:st.anchors(r,st.TRAIN_DIR) for r in sp.ROUTES}
    data,parts,sources,training = {},{},[],[]
    for k,d in zip(keys,jobs(names),strict=True):
        arr,meta = run(d,k,locks,anchors,parents[k],choice)
        if not choice:
            anchor,h = fr.manifest(sp.ANCHOR)
            check(len(anchor) == 192 and h == sp.ANCHOR_SHA, "training anchor")
            training.append(dict(header(k),**fc.line(anchor,arr[sp.ANCHOR],sp.ANCHOR,k[1])))
        data[k] = arr[tag]
        parts[k],audit = gc.decompose(d,tag,rows,data[k])
        sources.append(dict(meta,**audit))
        print(meta["label"],d.name,"verified",flush=True)
    if choice:
        check([[*key(v),v["checkpoint_sha256"]] for v in sources] == frozen["selected_weights"],
              "recheck weight drift")
    return data,parts,sources,training


def contrasts(v):
    """All differences are after minus before on the same product resamples."""
    for policy in ("start",*MODES,"chosen"):
        pairs = {}
        for a in sp.ARCHES:
            before = v[a,"wide","start"]-v[a,"div","start"]
            div,wide = v[a,"div",policy],v[a,"wide",policy]
            pairs[a,"wide_minus_div"] = div,wide
            if policy != "start":
                pairs[a,"wide_minus_start"] = v[a,"wide","start"],wide
                pairs[a,"div_minus_start"] = v[a,"div","start"],div
                pairs[a,"change_in_wide_minus_div"] = before,wide-div
        for (a,name),(left,right) in pairs.items():
            yield a,policy,name,left,right
            if a == "t320":
                base,other = pairs["m512",name]
                yield "t320-m512",policy,name,other-base,right-left


def comparisons(stats,y,decisions):
    cells = endpoints(decisions)
    check(set(stats) == set(cells.values()),"unexpected recheck points")
    for subset,metric in next(iter(stats.values())):
        count = len(y) if subset == "all" else int((y == subset).sum())
        values,bits = {},{}
        for label,k in cells.items():
            values[label],bits[label] = stats[k][subset,metric]
        transitions = {}
        if next(iter(bits.values())) is not None:
            for a,p,name,l,r in contrasts(bits):
                if a == "t320-m512" or name == "change_in_wide_minus_div":
                    continue
                transitions[a,p,name] = int((r>l).sum()),int((r<l).sum())
        for a,p,name,before,after in contrasts(values):
            delta = after-before
            lo,hi,draws = gc.recall.interval(delta)
            up,down = transitions.get((a,p,name),(None,None))
            if up is not None:
                check(abs(delta[0]-(up-down)/count) <= gc.fn.TOL,"transition accounting")
            yield dict(arch=a,policy=p,contrast=name,subset=subset,metric=metric,n=count,
                       before=before[0],after=after[0],delta=delta[0],lo=lo,hi=hi,draws=draws,up=up,down=down)


def tables(d,stage,rows,data,parts,w,decisions):
    y = np.asarray([r["visibility"] for r in rows])
    metrics,stats,points = [],{},[]
    for k,arr in data.items():
        metrics.append(dict(header(k),**fc.line(rows,arr,sp.HOLD[stage],k[1])))
        stats[k] = pc.estimates(y,arr,parts[k],w)
        for (subset,metric),(values,bits) in stats[k].items():
            count = len(rows) if subset == "all" else int((y == subset).sum())
            lo,hi,draws = gc.recall.interval(values)
            points.append(dict(header(k),subset=subset,metric=metric,n=count,mean=values[0],lo=lo,hi=hi,
                               draws=draws,count=int(bits.sum()) if bits is not None else None))
    effects = list(comparisons(stats,y,decisions)) if stage == "recheck" else []
    check(all(r["draws"] == len(w)-1 for r in points+effects),"incomplete product draws")
    fc.save(d,"metrics",metrics)
    fc.save(d,"points",points)
    if effects:
        fc.save(d,"comparisons",effects)


def costs(choice):
    for row in choice["decisions"]:
        a,r,m,t = key(row)
        n = sum(k[:2] == [a,r] for k in choice["required"])
        yield dict(arch=a,route=r,mode=m,step=t,final_objects=t*8,final_answers=t*24,
                   search_trajectories=2,search_steps=384,search_distinct_objects=1536,
                   search_answers=384*24,select_candidates=6,select_evaluations=7,select_questions=7*576*3,
                   anchor_questions=7*192*3,recheck_candidates=n,recheck_questions=n*576*3)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--recheck",type=Path,help="A13 specialist_choices.json")
    args = ap.parse_args()
    started = time.monotonic()
    d = args.out
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU scoring only")
    check(d.parent == ROOT/"scores" and d.resolve() == d and not d.exists(), "fresh output")
    stage = "recheck" if args.recheck else "select"
    parents = st.verify(st.TRAIN_DIR)
    check(set(parents) == set(candidates()), "training acceptance coverage")
    if args.recheck:
        frozen = audit_receipt(args.recheck)
    locks = {}
    rows,w = gc.cohort("select")
    data,parts,sources,training = collect(rows,parents,locks)
    chosen = selection(data,sources,w[1:]/len(rows))
    if args.recheck:
        check(chosen == frozen,"selection replay mismatch")
        seen = {r["group_id"] for r in rows}
        rows,w = gc.cohort(stage)
        check(seen.isdisjoint(r["group_id"] for r in rows),"selection leakage")
        data,parts,sources,_ = collect(rows,parents,locks,args.recheck,frozen)
    d.mkdir()
    if not args.recheck:
        new(d/RECEIPT,chosen)
        for name in ("grid","decisions"):
            fc.save(d,name,chosen[name])
        fc.save(d,"training",training)
        fc.save(d,"cost",list(costs(chosen)))
    fc.save(d,"sources",sources)
    tables(d,stage,rows,data,parts,w,chosen["decisions"])
    new(d/"summary.json",dict(stage=stage,version=sp.VERSION,command=sys.orig_argv,modules=modules(),
        choice=digest(args.recheck) if args.recheck else None,training=chosen["training"],
        preregistration=sp.PLAN_SHA,training_grid=sp.TRAIN_SHA,panel=sp.LOCK[sp.HOLD[stage]],
        seed=fc.SEED,draws=fc.DRAWS,tolerance=gc.fn.TOL,max_error=max(r["max_error"] for r in sources),
        numpy=np.__version__,python=sys.version,elapsed=time.monotonic()-started,
        outputs={f.name:digest(f) for f in sorted(d.iterdir())}))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
