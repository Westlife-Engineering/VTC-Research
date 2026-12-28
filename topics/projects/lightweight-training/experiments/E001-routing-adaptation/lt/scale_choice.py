"""DScale3. Verify A6 controls and suffix snapshots, select once, then recheck."""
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
from . import scale_fork as sf, scale_probe as sp
from .locks import ROOT, digest
from .records import labels, new
from .scale_probe import MODES, NETS, STEPS, read
from .score_io import check, unique_keys

FIXED = (576, 672)
PAIRS = (("new", "replay"), ("camera", "replay"), ("new", "camera"))
BASE = "original"
RECEIPT = "scale_choices.json"


def resolve(a, m, t):
    check(a in NETS and m in MODES and type(t) is int and t in STEPS, "scale cell")
    return a, BASE if t == sf.FORK else m, t


def candidates():
    return sorted({resolve(a,m,t) for a in NETS for m in MODES for t in STEPS})


def choose(data, weights):
    check(set(data) == set(candidates()), "incomplete selection grid")
    points, decisions = [], []
    for a in NETS:
        for m in MODES:
            losses = np.stack([data[resolve(a,m,t)]["ce"] for t in STEPS])
            best, _, freq, _, gap = fc.select(losses, weights)
            for i,t in enumerate(STEPS):
                lo,hi = fc.ci(gap[:,i])
                row = dict(arch=a, mode=m, step=t, selected=int(i==best), ce=float(losses[i].mean()),
                           frequency=float(freq[i]), gap=float((losses[i]-losses[best]).mean()), lo=lo, hi=hi)
                points.append(row)
                if i == best:
                    decisions.append(row)
    return points, decisions


def endpoints(decisions):
    cells = {(a,m,str(t)):resolve(a,m,t) for a in NETS for m in MODES for t in FIXED}
    for a in NETS:
        cells[a,BASE,"384"] = (a,BASE,384)
    for item in decisions:
        a,m,t = item["arch"],item["mode"],item["step"]
        key = (a,m,"chosen")
        check(key not in cells and item["selected"] == 1, "duplicate or unselected arm")
        cells[key] = resolve(a,m,t)
    check(len(decisions) == len(NETS)*len(MODES), "incomplete choices")
    return cells


def contrasts(values, policies):
    # All subtractions use the same object order, including both sides of each interaction.
    for z in policies:
        diff = {}
        for a in NETS:
            for m,n in PAIRS + tuple((m,BASE) for m in MODES):
                name = m+"_minus_"+n
                l = values[a,n,"384" if n == BASE else z]
                r = values[a,m,z]
                yield a, name, z, l, r
                diff[a,name] = r-l
        for m in MODES:
            yield "t320-m512", m, z, values["m512",m,z], values["t320",m,z]
        for a,name in diff:
            if a == "m512":
                yield "interaction", name, z, diff[a,name], diff["t320",name]


def paired(data, rows, decisions, weights, *, selection=False):
    cells = endpoints(decisions)
    policies = ("576", "672", "chosen")
    if selection:
        cells.update({(a,m,"480"):resolve(a,m,480) for a in NETS for m in MODES})
        policies += ("480",)
    check(set(data) == set(cells.values()), "unexpected comparisons")
    state = np.asarray([r["visibility"] for r in rows])
    out = []
    metrics = (("ce","all"), ("vis_ce","all"), ("type_ce","all"), ("loc_ce","all"),
               ("hit","all"), ("brier","all"), ("singles","visible"), ("joint_strict","visible"),
               ("type_hit","visible"), ("loc_hit","visible"), ("vis_alarm","normal"),
               ("vis_alarm","invisible"), ("vis_alarm","visible"))
    for field,subset in metrics:
        keep = state == subset if subset != "all" else np.ones(len(rows), bool)
        w = weights[:,keep]
        check(keep.any() and (w.sum(axis=1) > 0).all(), "empty product draw")
        w = w/w.sum(axis=1,keepdims=True)
        values = {k:data[v][field][keep] for k,v in cells.items()}
        for a,name,z,left,right in contrasts(values, policies):
            delta = right-left
            lo,hi = fc.ci(w@delta)
            binary = subset != "all" and a != "interaction"
            out.append(dict(arch=a, contrast=name, policy=z, metric=field, subset=subset, n=len(delta),
                            before=float(left.mean()), after=float(right.mean()), delta=float(delta.mean()),
                            lo=lo, hi=hi, draws=len(w), up=int((delta>0).sum()) if binary else None,
                            down=int((delta<0).sum()) if binary else None))
    return out


def modules():
    return {m:digest(Path(__file__).with_name(m+".py")) for m in
            ("scale_choice", "scale_probe", "scale_fork", "rate_grid", "rate_probe",
             "fit_choice", "fit_probe", "fit_read", "score_io")}


def release(decisions, refs):
    check(set(refs) == set(candidates()) and all(re.fullmatch("[a-f0-9]{64}", h) for h in refs.values()),
          "missing candidate weight")
    required = sorted(set(endpoints(decisions).values()))
    todo = {sp.plan("recheck", *k)["label"]:refs[k] for k in required if k[1] != BASE}
    return dict(required=[list(k) for k in required], evaluations=todo,
                selected_weights=[[*k,refs[k]] for k in required])


def locked_a6(path):
    check(path.resolve() == path and path.parent == ROOT/"scores", "A6 path")
    c = rg.load_a6(path)
    for a in NETS:
        k = (a,BASE,384)
        check(list(k) in c["needed"] and fp.plan("recheck",*k)["label"] in c["evaluations"],
              "A6 must include original step 384")
    return c


def audit_receipt(path, a6path=None):
    sp.prereg()
    d = path.parent
    check(path.name == RECEIPT and d.parent == ROOT/"scores" and path.resolve() == path, "choice location")
    report, c = read(d/"summary.json"), read(path)
    outputs = report["outputs"]
    check(report["stage"] == "select" and report["version"] == c["version"] == sp.VERSION
          and report["choice"] is None and report["modules"] == modules()
          and report["seed"] == fc.SEED and report["draws"] == fc.DRAWS
          and set(outputs) == {RECEIPT,"branches.json","sources.csv","comparisons.csv","metrics.csv",
                               "training.csv","exposure.csv","grid.csv","decisions.csv"}
          and all((d/f).resolve() == d/f and digest(d/f) == h for f,h in outputs.items()),
          "scale selection files")
    a6 = Path(c["a6"])
    check((a6path is None or a6 == a6path) and a6.parent == ROOT/"scores" and a6.resolve() == a6
          and digest(a6/"choices.json") == report["a6"] == c["a6_choices"]
          and c["preregistration"] == sp.PLAN_SHA and c["panels"] == fp.LOCK
          and c["anchor"] == rp.ANCHOR_SHA and c["branches"] == outputs["branches.json"], "selection locks")
    grid = c["grid"]
    check([(r["arch"],r["mode"],r["step"]) for r in grid] ==
          [(a,m,t) for a in NETS for m in MODES for t in STEPS]
          and all(math.isfinite(r["ce"]) and r["ce"] >= 0 for r in grid), "candidate order")
    winners = [min(grid[i:i+4], key=lambda r:r["ce"]) for i in range(0,len(grid),4)]
    check(winners == c["decisions"] == [r for r in grid if r["selected"]], "selection or tie order")
    refs = {(a,m,t):h for a,m,t,h in c["candidate_weights"]}
    check(len(refs) == len(c["candidate_weights"]) and all(c[k] == v for k,v in release(winners,refs).items()),
          "unexpected recheck list")
    return c


def branches():
    names = [f"DScale3-{m}-{a}" for a in NETS for m in MODES]
    audits, points, shared = {}, {}, {}
    for name,d in zip(names,labels(*names),strict=True):
        summary, evidence, *_ = sf.audit(d)
        _,m,a = name.split("-")
        check(summary["label"] == name and summary["steps"] == 288 and summary["full_steps"] == 672
              and summary["events"] == 2304 and summary["questions"] == 6912, "training coverage")
        full = evidence["full_exposure"]
        n = 3072 if m == "replay" else 5376
        check(full["events"] == 5376 and full["questions"] == 16128 and full["images"] == n
              and full["objects"] == (5376 if m == "new" else 3072) and full["semantic"] == 3*n
              and full["route_views"] == n and full["refs"] == 120 and full["ref_objects"] == 24,
              "unexpected supervision")
        fr.stable(shared, m, full["input_trace"])
        fr.stable(shared, a, evidence["prefix"]["checkpoint"])
        for t in STEPS[1:]:
            point = evidence["checkpoints"][t]
            check(point["candidate"], "noncandidate training save")
            points[a,m,t] = point
        audits[name] = dict(summary=summary, evidence=evidence)
        print(name, "training verified", flush=True)
    return audits, points


def source(c, locks):
    src = Path(c["source_dir"])
    hashes = read(src/"sha256.json")
    for field in ("env_hash", "dataset_revision", "model_revision", "precision", "attention"):
        fr.stable(locks, field, c[field])
    for module in ("fit_probe", "learn", "host", "routes", "scale_probe", "worker"):
        name = f"lt/{module}.py"
        path = src/name
        h = digest(path)
        check(h == hashes[name], "changed source "+name)
        if module != "worker":
            fr.stable(locks, name, h)
        if module == "scale_probe":
            check(h == digest(Path(sp.__file__)), "unrecognized scale probe")
        if module in ("fit_probe", "scale_probe", "worker"):
            symbol = "task_ce" if module == "worker" else "evaluate"
            node, = (n for n in ast.parse(path.read_text()).body if getattr(n,"name",None) == symbol)
            fr.stable(locks, symbol, ast.dump(node))


def new_run(d, stage, key, locks, choice, point):
    c,_ = fr.receipt(d, "eval")
    check(all(c[k] == v for k,v in sp.plan(stage,*key).items())
          and c.get("fit_choice") == (str(choice) if choice else None), "job or choice")
    source(c, locks)
    # The saved step may belong to an incomplete segment of a fully verified chain.
    a,m,t = key
    init = Path(c["init"])
    result = read(d/"result.json")
    check(init.parent.name == point["run"] and c["init_sha256"] == point["file"]
          and result["weights"] == point["model"] and result["checkpoint"] == t
          and result["fit_probe"] == sp.VERSION, "checkpoint provenance")
    rows = []
    for file,h in c["manifests"].items():
        group,actual = fr.manifest(Path(file).stem)
        check(actual == h, "manifest digest")
        rows.extend(group)
    tags = sp.check_lock(c,rows)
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


def strata():
    # The order of repeated groups is shared across replay and camera. Use this
    # partition for every arm, including the original and new-object controls.
    rows,h = fr.manifest(rp.ANCHOR)
    warm,base = fr.manifest("warm")
    check(h == rp.ANCHOR_SHA and base == fp.DATA["warm"][1] and rows == warm[:192], "warm anchor")
    groups = []
    for name in ("scale_replay_2304","scale_camera_2304"):
        suffix,lock = fr.manifest(name)
        check(lock == sf.SUFFIX[name], "suffix groups")
        groups.append([r["group_id"] for r in suffix])
    check(groups[0] == groups[1], "unpaired suffix identities")
    return rows, groups[0]


def exposure(rows, groups, key, data):
    a,m,t = key
    for cutoff in STEPS[1:] if m == BASE else (t,):
        seen = set(groups[:(cutoff-sf.FORK)*sf.N])
        mask = np.array([r["group_id"] in seen for r in rows])
        for paired,keep in ((1,mask),(0,~mask)):
            if keep.any():
                selected = [r for r,k in zip(rows,keep,strict=True) if k]
                values = {f:v[:len(rows)][keep] for f,v in data.items()}
                status = m if paired and m in ("replay","camera") else "none"
                yield dict(arch=a,mode=m,step=t,cutoff=cutoff,paired=paired,revisit=status,
                           **fc.line(selected,values,"fixed192","all"))


def collect(a6path, points, locks, choice=None):
    a6 = locked_a6(a6path)
    stage = "recheck" if choice else "select"
    keys = ([tuple(k) for k in audit_receipt(choice,a6path)["required"]] if choice else candidates())
    keys.sort(key=lambda k:k[1] != BASE)
    names = [(fp if m == BASE else sp).plan(stage,a,m,t)["label"] for a,m,t in keys]
    data, sources, anchor, strata_rows = {}, [], [], []
    if not choice:
        fixed,groups = strata()
    for k,d in zip(keys, labels(*names), strict=True):
        a,m,t = k
        if m == BASE:
            path = a6path/"choices.json" if choice else None
            arrays,meta = fr.parse(d,stage,*k,locks,path)
            lab = fp.plan("recheck",*k)["label"]
            check(meta["parent"] == sf.st.ORIGINAL[a][0]
                  and meta["checkpoint_sha256"] == a6["evaluations"][lab], "A6 original ancestor")
        else:
            arrays,meta = new_run(d,stage,k,locks,choice,points[k])
        if not choice:
            anchor.append(rg.anchor(arrays,*k))
            panel = sf.PREFIX if m == BASE else rp.ANCHOR
            strata_rows.extend(exposure(fixed,groups,k,arrays[panel]))
        data[k] = arrays[fp.HOLD[stage]]
        sources.append(dict(meta,mode=m,reused=int(m == BASE)))
        print(meta["label"],d.name,"verified",flush=True)
    return data, sources, anchor, strata_rows


def cohort(stage):
    tag = fp.HOLD[stage]
    rows,h = fr.manifest(tag)
    products = [r["category"] for r in rows]
    check(len(rows) == fp.SIZE and len(set(products)) == 24 and h == fp.LOCK[tag], "panel lock")
    return rows, fc.product_matrix(products)


def weights_of(sources):
    return {(s["arch"],s["mode"],s["step"]):s["checkpoint_sha256"] for s in sources}


def selection(a6path, data, sources, w, branch_hash):
    grid,decisions = choose(data,w)
    refs = weights_of(sources)
    return dict(version=sp.VERSION, panels=fp.LOCK, anchor=rp.ANCHOR_SHA,
                a6=str(a6path), a6_choices=digest(a6path/"choices.json"), preregistration=sp.PLAN_SHA,
                grid=grid, decisions=decisions, provenance=fr.sha(sources), branches=branch_hash,
                candidate_weights=[[*k,refs[k]] for k in candidates()], **release(decisions,refs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a6", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recheck", type=Path)
    args = parser.parse_args()
    d = args.out
    check(__debug__ and d.parent == ROOT/"scores" and d.resolve() == d and not d.exists(), "fresh output")
    sp.prereg()
    if args.recheck:
        receipt = audit_receipt(args.recheck,args.a6)
    stage = "recheck" if args.recheck else "select"
    locked_a6(args.a6)
    audits,points = branches()
    locks = {}
    data,sources,train,split = collect(args.a6,points,locks)
    rows,w = cohort("select")
    # Recompute selection using the original, registered predictions before reading any recheck answer.
    d.mkdir()
    new(d/"branches.json",audits)
    chosen = selection(args.a6,data,sources,w,digest(d/"branches.json"))
    if args.recheck:
        check(chosen == receipt, "selection replay mismatch")
        data,sources,_,_ = collect(args.a6,points,locks,args.recheck)
        check(weights_of(sources) == {(a,m,t):h for a,m,t,h in receipt["selected_weights"]},
              "recheck weights changed")
        rows,w = cohort(stage)
    else:
        new(d/RECEIPT,chosen)
        fc.save(d,"decisions",chosen["decisions"])
        fc.save(d,"grid",chosen["grid"])
        fc.save(d,"training",train)
        fc.save(d,"exposure",split)
    metrics = [dict(arch=a,mode=m,step=t,**fc.line(rows,arr,fp.HOLD[stage],"all"))
               for (a,m,t),arr in data.items()]
    fc.save(d,"metrics",metrics)
    fc.save(d,"sources",sources)
    fc.save(d,"comparisons",paired(data,rows,chosen["decisions"],w,selection=not args.recheck))
    new(d/"summary.json",dict(outputs={f.name:digest(f) for f in d.iterdir()}, stage=stage,
        version=sp.VERSION, command=sys.argv, a6=chosen["a6_choices"], seed=fc.SEED, draws=fc.DRAWS,
        choice=digest(args.recheck) if args.recheck else None, numpy=np.__version__, python=sys.version,
        modules=modules()))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
