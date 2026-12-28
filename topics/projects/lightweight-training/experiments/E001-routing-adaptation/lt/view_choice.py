"""DScale4. Independently select eight adapters and reuse the frozen DScale3 controls."""
import argparse
import ast
import gzip
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from . import fit_choice as fc, fit_probe as fp, fit_read as fr, rate_grid as rg, rate_probe as rp
from . import scale_choice as sc, scale_probe as sp, view_fork as vf, view_probe as vp
from .locks import ROOT, digest
from .records import new
from .scale_choice import BASE, FIXED, weights_of
from .score_io import check, unique_keys
from .view_probe import ARMS, NETS, STEPS, read

# The two replay studies share all A6 and DScale3 checks. Bind the study module
# explicitly so that their arm sets, source locks, callbacks and releases stay separate.
VIEW = sys.modules[__name__]
FAMILY = "DScale4"
PROBE, TRAIN = vp, vf
SOURCE_FILES = ("view_probe","view_fork","view_diversity")
RECEIPT = "view_choices.json"
MEAN = "route_mean"
OUTPUTS = {RECEIPT,"branches.json","sources.csv","comparisons.csv","metrics.csv","cost.csv",
           "training.csv","exposure.csv","grid.csv","decisions.csv"}


def resolve(a,m,t, *, study=VIEW):
    check(a in NETS and m in study.ARMS and type(t) is int and t in STEPS, study.FAMILY+" cell")
    return a, BASE if t == study.TRAIN.FORK else m, t


def candidates(*, study=VIEW):
    return sorted({study.resolve(a,m,t) for a in NETS for m in study.ARMS for t in STEPS})


def choose(data,w, *, study=VIEW):
    check(set(data) == set(study.candidates()), "incomplete selection grid")
    grid, decisions = [], []
    for a in NETS:
        for m in study.ARMS:
            losses = np.stack([data[study.resolve(a,m,t)]["ce"] for t in STEPS])
            best, _, freq, _, gap = fc.select(losses,w)
            for i,t in enumerate(STEPS):
                lo,hi = fc.ci(gap[:,i])
                row = dict(arch=a, mode=m, step=t, selected=int(i==best), ce=float(losses[i].mean()),
                           frequency=float(freq[i]), gap=float((losses[i]-losses[best]).mean()), lo=lo, hi=hi)
                grid.append(row)
                if i == best:
                    decisions.append(row)
    return grid, decisions


def endpoints(decisions,controls, *, study=VIEW):
    cells = sc.endpoints(controls)
    for a in NETS:
        for m in study.ARMS:
            for t in FIXED:
                cells[a,m,str(t)] = (a,m,t)
    check([(r["arch"],r["mode"]) for r in decisions] == [(a,m) for a in NETS for m in study.ARMS],
          "incomplete or duplicate decisions")
    for r in decisions:
        a,m = r["arch"],r["mode"]
        check(r["selected"] == 1, "unselected decision")
        cells[a,m,"chosen"] = study.resolve(a,m,r["step"])
    return cells


def release(decisions,refs,scale, *, study=VIEW):
    cached = {(a,m,t):h for a,m,t,h in scale["candidate_weights"]}
    check(set(refs) == set(study.candidates()) | set(sc.candidates())
          and all(re.fullmatch("[a-f0-9]{64}",h) for h in refs.values())
          and {k:refs[k] for k in sc.candidates()} == cached, "control or candidate weights")
    required = sorted(set(study.endpoints(decisions,scale["decisions"]).values()))
    check([[*k,refs[k]] for k in required if k[1] not in study.ARMS] == scale["selected_weights"],
          "changed control endpoints")
    todo = {study.PROBE.plan("recheck", *k)["label"]:refs[k] for k in required if k[1] in study.ARMS}
    return dict(required=[list(k) for k in required], evaluations=todo,
                selected_weights=[[*k,refs[k]] for k in required])


def contrasts(values,policies):
    for z in policies:
        diff = {}
        for a in NETS:
            rotations = (values[a,"route_plus",z]+values[a,"route_minus",z])/2
            for m in (*ARMS,MEAN):
                right = rotations if m == MEAN else values[a,m,z]
                for n in (*sc.MODES,BASE):
                    left = values[a,n,"384" if n == BASE else z]
                    name = m+"_minus_"+n
                    yield a,name,z,left,right
                    if n == "replay":
                        diff[a,name] = right-left
        for m in (*ARMS,MEAN):
            name = m+"_minus_replay"
            yield "interaction",name,z,diff["m512",name],diff["t320",name]


def paired(data,rows,decisions,controls,weights,*,selection=False):
    cells = endpoints(decisions,controls)
    policies = ("576","672","chosen")
    if selection:
        cells.update({(a,m,"480"):(a,m,480) for a in NETS for m in (*ARMS,*sc.MODES)})
        policies += ("480",)
    check(set(data) == set(cells.values()), "unexpected comparisons")
    state = np.asarray([r["visibility"] for r in rows])
    metrics = (("ce","all"), ("vis_ce","all"), ("type_ce","all"), ("loc_ce","all"),
               ("hit","all"), ("brier","all"), ("singles","visible"), ("joint_strict","visible"),
               ("type_hit","visible"), ("loc_hit","visible"), ("vis_alarm","normal"),
               ("vis_alarm","invisible"), ("vis_alarm","visible"))
    out = []
    for field,subset in metrics:
        keep = state == subset if subset != "all" else np.ones(len(rows),bool)
        w = weights[:,keep]
        check(keep.any() and (w.sum(axis=1)>0).all(), "empty product draw")
        w = w/w.sum(axis=1,keepdims=True)
        values = {k:data[v][field][keep] for k,v in cells.items()}
        for a,name,z,left,right in contrasts(values,policies):
            delta = right-left
            lo,hi = fc.ci(w@delta)
            binary = subset != "all" and a != "interaction" and not name.startswith(MEAN+"_")
            out.append(dict(arch=a, contrast=name, policy=z, metric=field, subset=subset, n=len(delta),
                            before=float(left.mean()), after=float(right.mean()), delta=float(delta.mean()),
                            lo=lo, hi=hi, draws=len(w), up=int((delta>0).sum()) if binary else None,
                            down=int((delta<0).sum()) if binary else None))
    return out


def modules():
    return dict(sc.modules(), **{m:digest(Path(__file__).with_name(m+".py")) for m in
            ("view_choice","view_probe","view_fork","view_diversity","supervision_ledger")})


def controls(path):
    scale = sc.audit_receipt(path)
    a6 = sc.locked_a6(Path(scale["a6"]))
    for a in NETS:
        lab = fp.plan("recheck",a,BASE,384)["label"]
        check([a,BASE,384,a6["evaluations"][lab]] in scale["candidate_weights"], "A6 ancestor weight")
    return scale


def audit_receipt(path,scale_path=None, *, study=VIEW):
    study.PROBE.prereg()
    d = path.parent
    check(path.name == study.RECEIPT and d.parent == study.ROOT/"scores" and path.resolve() == path, "choice location")
    report,c = read(d/"summary.json"),read(path)
    outputs = report["outputs"]
    check(report["stage"] == "select" and report["version"] == c["version"] == study.PROBE.VERSION
          and report["choice"] is None and report["modules"] == study.modules()
          and report["seed"] == fc.SEED and report["draws"] == fc.DRAWS
          and set(outputs) == study.OUTPUTS and all((d/f).resolve() == d/f and digest(d/f) == h
                                             for f,h in outputs.items()), study.FAMILY+" selection files")
    scale_file = Path(c["scale"])
    check(scale_path is None or scale_file == scale_path, "different scale receipt")
    scale = study.controls(scale_file)
    check(digest(scale_file) == report["scale"] == c["scale_choices"]
          and c["a6_choices"] == scale["a6_choices"] and c["controls"] == scale["decisions"]
          and c["preregistration"] == study.PROBE.PLAN_SHA and c["panels"] == fp.LOCK
          and c["anchor"] == rp.ANCHOR_SHA and c["branches"] == outputs["branches.json"], "selection locks")
    grid = c["grid"]
    check([(r["arch"],r["mode"],r["step"]) for r in grid] ==
          [(a,m,t) for a in NETS for m in study.ARMS for t in STEPS]
          and all(math.isfinite(r["ce"]) and r["ce"] >= 0 for r in grid), "candidate order")
    n = len(STEPS)
    winners = [min(grid[i:i+n], key=lambda r:r["ce"]) for i in range(0,len(grid),n)]
    check(winners == c["decisions"] == [r for r in grid if r["selected"]], "selection or tie order")
    refs = {(a,m,t):h for a,m,t,h in c["candidate_weights"]}
    check(len(refs) == len(c["candidate_weights"])
          and all(c[k] == v for k,v in study.release(winners,refs,scale).items()), "unexpected recheck list")
    return c


def jobs(names):
    """Search dispatcher label indexes only. Do not open unrelated runs, even their configs."""
    found = {}
    wanted = set(names)
    for file in (ROOT/"provenance").glob("src-*/jobs.json"):
        for run,label in read(file).items():
            if label not in wanted:
                continue
            d = ROOT/"runs"/run
            check(d.resolve() == d and d.parent == ROOT/"runs", "run location")
            if (d/"exit.json").is_file() and read(d/"exit.json")["status"] == "passed":
                check(label not in found, "ambiguous run "+label)
                config = read(d/"config.json")
                stage = label.split("-")[1]
                check(config["label"] == label, "dispatcher label mismatch")
                if stage in fp.HOLD:
                    check(config["action"] == "eval" and config["fit_stage"] == stage
                          and set(config["panels"]) & set(fp.HOLD.values()) == {fp.HOLD[stage]}
                          and {Path(f).stem for f in config["manifests"]} == set(config["panels"]),
                          "dispatcher panel mismatch")
                else:
                    check(config["action"] == "train", "expected training")
                found[label] = d
    check(set(found) == wanted, "missing jobs "+str(wanted-found.keys()))
    return [found[name] for name in names]


def check_exposure(a,m,summary,evidence,shared):
    full = evidence["full_exposure"]
    banks = 2 if m == "support2" else 1
    changes = 0 if m == "options" else 2304
    check(summary["view_arm"] == m and summary["arch"] == a
          and summary["steps"] == 288 and summary["full_steps"] == 672
          and summary["events"] == 2304 and summary["questions"] == 6912, "training coverage")
    check(full["events"] == 5376 and full["questions"] == 16128
          and full["images"] == full["objects"] == 3072 and full["qids"] == full["semantic"] == 9216
          and full["route_views"] == full["visual_inputs"] == 3072+changes
          and full["query_inputs"] == 3072+summary["changed_queries"]
          and full["refs"] == 120*banks and full["ref_objects"] == 24*banks, "unexpected supervision")
    fr.stable(shared,m,full["input_trace"])


def branches(path,scale, *, study=VIEW):
    audits = read(path.parent/"branches.json")
    points,shared = {},{}
    names = [f"{study.FAMILY}-{m}-{a}" for a in NETS for m in study.ARMS]
    for name,d in zip(names,study.jobs(names),strict=True):
        summary,evidence,*_ = study.TRAIN.audit(d)
        _,m,a = name.split("-")
        check(summary["label"] == name, "wrong arm")
        study.check_exposure(a,m,summary,evidence,shared)
        audits[name] = dict(summary=summary,evidence=evidence)
        print(name,"training verified",flush=True)
    for a in NETS:
        for m in (*sc.MODES,*study.ARMS):
            family = study.FAMILY if m in study.ARMS else "DScale3"
            branch = audits[f"{family}-{m}-{a}"]["evidence"]
            p = branch["prefix"]
            check(p["parent"] == study.TRAIN.st.ORIGINAL[a][0]
                  and [a,BASE,384,p["checkpoint"]] in scale["candidate_weights"], "different ancestor")
            fr.stable(shared,a,(p["checkpoint"],p["weights"]))
            for t in STEPS[1:]:
                point = branch["checkpoints"][t if m in study.ARMS else str(t)]
                check(point["candidate"] and (m in study.ARMS or [a,m,t,point["file"]] in scale["candidate_weights"]),
                      "noncandidate or mismatched control weight")
                points[a,m,t] = point
    return audits,points


def source(c,locks, *, study=VIEW):
    sc.source(c,locks)
    src = Path(c["source_dir"])
    hashes = read(src/"sha256.json")
    for name in study.SOURCE_FILES:
        file = f"lt/{name}.py"
        check(digest(src/file) == hashes[file] == digest(Path(__file__).with_name(name+".py")),
              "changed source "+name)
    for file in ("scale_probe",study.PROBE.__name__.split(".")[-1]):
        nodes = ast.parse((src/f"lt/{file}.py").read_text()).body
        for symbol in ("check_lock","evaluate"):
            node, = (n for n in nodes if getattr(n,"name",None) == symbol)
            fr.stable(locks,symbol,ast.dump(node))


def new_run(d,stage,key,locks,choice,point, *, study=VIEW):
    c,_ = fr.receipt(d,"eval")
    check(all(c[k] == v for k,v in study.PROBE.plan(stage,*key).items())
          and c.get("fit_choice") == (str(choice) if choice else None), "job or choice")
    study.source(c,locks)
    a,m,t = key
    init = Path(c["init"])
    result = read(d/"result.json")
    check(init.parent.name == point["run"] and c["init_sha256"] == point["file"]
          and result["weights"] == point["model"] and result["checkpoint"] == t
          and result["fit_probe"] == study.PROBE.VERSION, "checkpoint provenance")
    check(c["manifests"] == rp.expected(stage), "noncanonical manifests")
    rows = []
    for file,h in c["manifests"].items():
        group,actual = fr.manifest(Path(file).stem)
        check(actual == h, "manifest digest")
        rows.extend(group)
    tags = study.PROBE.check_lock(c,rows)
    n = len(rows)
    check(result["items"] == result["processed"] == n and result["cache_hits"] == 2*n
          and result["predictions"] == 3*n and not result["cache_writes"]
          and set(result["counts"]) == set(result["panel_ce"]) == set(c["panels"]), "coverage")
    obs = {p:[] for p in c["panels"]}
    with gzip.open(d/"layouts.jsonl.gz","rt") as layouts, (d/"pred.jsonl").open() as answers:
        for j,(row,(panel,i)) in enumerate(zip(rows,tags,strict=True)):
            layout = json.loads(next(layouts), object_pairs_hook=unique_keys)
            triple = [json.loads(next(answers), object_pairs_hook=unique_keys) for _ in range(3)]
            obs[panel].append(fr.triplet(d,c,row,panel,i,j,layout,triple))
            trace = fr.sha([row["view_id"],layout["route"],row["support_view_ids"][:1],
                            [p["question_id"] for p in triple],[p["length"] for p in triple],layout["slots"]])
            check(row["view_id"] in locks, "missing A6 layout")
            fr.stable(locks,row["view_id"],(trace,tuple(layout["positions"])))
        check(not answers.readline() and not layouts.readline(), "trailing predictions")
    arrays = {}
    for panel,items in obs.items():
        data = {k:np.array([v[k] for v in items],float) for k in items[0]}
        check(len(items) == result["counts"][panel] == len(fr.manifest(panel)[0])
              and math.isclose(float(data["ce"].mean()),result["panel_ce"][panel],abs_tol=2e-6),
              "panel CE or size")
        arrays[panel] = data
    return arrays,dict(label=c["label"],run=d.name,parent=init.parent.name,checkpoint_sha256=point["file"],
                       weights=point["model"],config=digest(d/"config.json"),evidence=digest(d/"evidence.json"),
                       source_hash=c["source_hash"],stage=stage,arch=a,phase=m,step=t)


def collect(scale_path,scale,points,locks,choice=None, *, study=VIEW):
    stage = "recheck" if choice else "select"
    if choice:
        keys = [tuple(k) for k in study.audit_receipt(choice,scale_path)["required"]]
    else:
        keys = sorted(set(sc.candidates()) | set(study.candidates()))
        fixed,groups = sc.strata()
    # Preserve the original control order so the complete DScale3 selection provenance can be replayed.
    keys.sort(key=lambda k:k[1] != BASE)
    names = [(fp if m == BASE else study.PROBE if m in study.ARMS else sp).plan(stage,a,m,t)["label"] for a,m,t in keys]
    data,sources,anchor,split,cached,cost = {},[],[],[],[],[]
    for k,d in zip(keys,study.jobs(names),strict=True):
        a,m,t = k
        if m == BASE:
            path = Path(scale["a6"])/"choices.json" if choice else None
            arrays,meta = fr.parse(d,stage,*k,locks,path)
            check(meta["parent"] == study.TRAIN.st.ORIGINAL[a][0], "A6 original ancestor")
        elif m in study.ARMS:
            arrays,meta = study.new_run(d,stage,k,locks,choice,points[k])
        else:
            arrays,meta = sc.new_run(d,stage,k,locks,scale_path if choice else None,points[k])
        if m not in study.ARMS:
            check([*k,meta["checkpoint_sha256"]] in scale["candidate_weights"], "control weight")
            cached.append(dict(meta,mode=m,reused=int(m == BASE)))
        if not choice:
            anchor.append(rg.anchor(arrays,*k))
            panel = study.TRAIN.sf.PREFIX if m == BASE else rp.ANCHOR
            for row in sc.exposure(fixed,groups,k,arrays[panel]):
                if m in study.ARMS and row["paired"]:
                    row["revisit"] = m
                split.append(row)
        data[k] = arrays[fp.HOLD[stage]]
        sources.append(dict(meta,mode=m,reused=int(m not in study.ARMS)))
        result = read(d/"result.json")
        cost.append(dict(label=meta["label"],run=d.name,reused=int(m not in study.ARMS),
                         process_s=read(d/"exit.json")["seconds"],**{f:result[f] for f in
                         ("items","predictions","wall_s","peak_bytes","cache_hits","cache_writes")}))
        print(meta["label"],d.name,"verified",flush=True)
    if not choice:
        check(fr.sha(cached) == scale["provenance"], "changed DScale3 selection runs")
    return data,sources,anchor,split,cost


def selection(scale_path,scale,data,sources,w,branch_hash, *, study=VIEW):
    check(set(data) == set(study.candidates()) | set(sc.candidates()), "missing cells")
    control_grid,control_decisions = sc.choose({k:data[k] for k in sc.candidates()},w)
    check(control_grid == scale["grid"] and control_decisions == scale["decisions"], "changed DScale3 selection")
    grid,decisions = study.choose({k:data[k] for k in study.candidates()},w)
    refs = weights_of(sources)
    check(len(refs) == len(sources), "duplicate sources")
    return dict(version=study.PROBE.VERSION,panels=fp.LOCK,anchor=rp.ANCHOR_SHA,preregistration=study.PROBE.PLAN_SHA,
                scale=str(scale_path),scale_choices=digest(scale_path),a6_choices=scale["a6_choices"],
                controls=control_decisions,grid=grid,decisions=decisions,provenance=fr.sha(sources),
                branches=branch_hash,candidate_weights=[[*k,refs[k]] for k in sorted(refs)],
                **study.release(decisions,refs,scale))


def metric_line(rows,arr,stage):
    return fc.line(rows,arr,fp.HOLD[stage],"all")


def main(*, study=VIEW):
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--recheck",type=Path)
    args = parser.parse_args()
    d = args.out
    check(__debug__ and d.parent == study.ROOT/"scores" and d.resolve() == d and not d.exists(), "fresh output")
    study.PROBE.prereg()
    scale = study.controls(args.scale)
    if args.recheck:
        receipt = study.audit_receipt(args.recheck,args.scale)
    stage = "recheck" if args.recheck else "select"
    audits,points = study.branches(args.scale,scale)
    locks = {}
    data,sources,train,split,cost = study.collect(args.scale,scale,points,locks)
    rows,w = sc.cohort("select")
    d.mkdir()
    new(d/"branches.json",audits)
    chosen = study.selection(args.scale,scale,data,sources,w,digest(d/"branches.json"))
    if args.recheck:
        check(chosen == receipt, "selection replay mismatch")
        data,sources,_,_,cost = study.collect(args.scale,scale,points,locks,args.recheck)
        check(weights_of(sources) == {(a,m,t):h for a,m,t,h in receipt["selected_weights"]},
              "recheck weights changed")
        rows,w = sc.cohort(stage)
    else:
        new(d/study.RECEIPT,chosen)
        fc.save(d,"decisions",chosen["decisions"])
        fc.save(d,"grid",chosen["grid"])
        fc.save(d,"training",train)
        fc.save(d,"exposure",split)
    metrics = [dict(arch=a,mode=m,step=t,**study.metric_line(rows,arr,stage))
               for (a,m,t),arr in data.items()]
    fc.save(d,"metrics",metrics)
    fc.save(d,"sources",sources)
    fc.save(d,"cost",cost)
    fc.save(d,"comparisons",study.paired(data,rows,chosen["decisions"],chosen["controls"],w,
                                    selection=not args.recheck))
    new(d/"summary.json",dict(outputs={f.name:digest(f) for f in d.iterdir()},stage=stage,
        version=study.PROBE.VERSION,command=sys.argv,scale=chosen["scale_choices"],seed=fc.SEED,draws=fc.DRAWS,
        choice=digest(args.recheck) if args.recheck else None,numpy=np.__version__,python=sys.version,
        modules=study.modules()))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
