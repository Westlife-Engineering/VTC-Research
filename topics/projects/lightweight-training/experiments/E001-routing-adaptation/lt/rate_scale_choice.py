"""DScale8. Frozen A7 baseline, independent suffix minima and paired product effects."""
import argparse
from collections import Counter
import csv
from functools import partial
import math
from pathlib import Path
import re
import sys

import numpy as np

from . import fit_choice as fc, fit_probe as fp, fit_read as fr, rate_grid as rg, rate_probe as rp
from . import rate_scale_fork as sf, rate_scale_probe as PROBE, scale_choice as sc, view_choice as shared
from .locks import ROOT, digest
from .rate_scale_probe import MODES, NETS, RATE_MODE, STEPS, read
from .records import new
from .scale_choice import BASE, cohort, weights_of
from .score_io import check
from .view_choice import jobs

FIXED = (576,)
RECEIPT = "rate_scale_choices.json"
OUTPUTS = (shared.OUTPUTS - {shared.RECEIPT}) | {RECEIPT}
SOURCE_FILES = ("rate_scale_fork", "rate_scale_probe")
STUDY = sys.modules[__name__]
source = partial(shared.source, study=STUDY)
new_run = partial(shared.new_run, study=STUDY)


def modules():
    return dict(sc.modules(), **{m:digest(Path(__file__).with_name(m+".py")) for m in
                (*SOURCE_FILES,"rate_scale_choice","view_choice","supervision_ledger",
                 "fit_training","continuation","schedule_train","rate_training")})


def resolve(a,m,t):
    check(a in NETS and m in MODES and type(t) is int and t in STEPS, "DScale8 cell")
    return a, BASE if t == sf.FORK else m, t


def candidates():
    return sorted({resolve(a,m,t) for a in NETS for m in MODES for t in STEPS})


def choose(data,weights):
    check(set(data) == set(candidates()), "incomplete selection grid")
    grid,decisions = [],[]
    for a in NETS:
        for m in MODES:
            losses = np.stack([data[resolve(a,m,t)]["ce"] for t in STEPS])
            check((losses >= 0).all(), "invalid losses")
            best,_,freq,_,gaps = fc.select(losses,weights)
            for i,t in enumerate(STEPS):
                lo,hi = fc.ci(gaps[:,i])
                row = dict(arch=a, mode=m, step=t, rate_mode=RATE_MODE[a], lr=sf.RATES[a],
                           selected=int(i==best), ce=float(losses[i].mean()), frequency=float(freq[i]),
                           gap=float((losses[i]-losses[best]).mean()), lo=lo, hi=hi)
                grid.append(row)
                if i == best:
                    decisions.append(row)
    return grid,decisions


def endpoints(decisions):
    cells = {(a,m,str(t)):resolve(a,m,t) for a in NETS for m in MODES for t in FIXED}
    for a in NETS:
        cells[a,BASE,"384"] = (a,BASE,384)
    check([(r["arch"],r["mode"]) for r in decisions] == [(a,m) for a in NETS for m in MODES],
          "incomplete or duplicate choices")
    for r in decisions:
        a,m = r["arch"],r["mode"]
        check(r["selected"] == 1, "unselected choice")
        cells[a,m,"chosen"] = resolve(a,m,r["step"])
    return cells


def release(decisions,refs):
    check(set(refs) == set(candidates()) and all(re.fullmatch("[a-f0-9]{64}",h) for h in refs.values()),
          "missing candidate weight")
    required = sorted(set(endpoints(decisions).values()))
    todo = {PROBE.plan("recheck",*k)["label"]:refs[k] for k in required if k[1] != BASE}
    return dict(required=[list(k) for k in required], evaluations=todo,
                selected_weights=[[*k,refs[k]] for k in required])


def contrasts(values,policies):
    for z in policies:
        for m,n in (("new","replay"), ("new",BASE), ("replay",BASE)):
            effect = {}
            name = m+"_minus_"+n
            for a in NETS:
                left,right = values[a,n,"384" if n == BASE else z],values[a,m,z]
                yield a,a,name,z,left,right
                effect[a] = right-left
            for a in NETS:
                if a != "m512":
                    yield a,"m512","interaction_"+name,z,effect["m512"],effect[a]
        for a in NETS:
            if a != "m512":
                for m in MODES:
                    yield a,"m512","architecture_"+m,z,values["m512",m,z],values[a,m,z]


def paired(data,rows,decisions,weights,*,selection=False):
    cells = endpoints(decisions)
    steps = STEPS[1:] if selection else FIXED
    policies = tuple(map(str,steps))+("chosen",)
    cells.update({(a,m,str(t)):(a,m,t) for a in NETS for m in MODES for t in steps})
    check(set(data) == set(cells.values()), "unexpected comparisons")
    state = np.asarray([r["visibility"] for r in rows])
    metrics = (("ce","all"), ("vis_ce","all"), ("type_ce","all"), ("loc_ce","all"),
               ("hit","all"), ("brier","all"), ("singles","all"), ("singles","visible"),
               ("joint_strict","visible"), ("type_hit","visible"), ("loc_hit","visible"),
               ("vis_alarm","normal"), ("vis_alarm","invisible"), ("vis_alarm","visible"))
    out = []
    for field,subset in metrics:
        keep = state == subset if subset != "all" else np.ones(len(rows),bool)
        w = weights[:,keep]
        check(keep.any() and (w.sum(axis=1)>0).all(), "empty product draw")
        w = w/w.sum(axis=1,keepdims=True)
        values = {k:data[v][field][keep] for k,v in cells.items()}
        for a,ref,name,z,left,right in contrasts(values,policies):
            delta = right-left
            lo,hi = fc.ci(w@delta)
            binary = (subset != "all" or field == "singles") and not name.startswith("interaction_")
            out.append(dict(arch=a,reference=ref,contrast=name,policy=z,metric=field,subset=subset,n=len(delta),
                            before=float(left.mean()),after=float(right.mean()),delta=float(delta.mean()),
                            lo=lo,hi=hi,draws=len(w),up=int((delta>0).sum()) if binary else None,
                            down=int((delta<0).sum()) if binary else None))
    return out


def locked_controls(a6path):
    PROBE.prereg()
    check(a6path.resolve() == a6path and a6path.parent == ROOT/"scores", "A6 path")
    a7 = rg.verify_choices(sf.CHOICE,a6path)
    a6 = rg.load_a6(a6path)
    nine = {r["arch"]:r for r in a7["decisions"] if r["policy"] == "nine"}
    check(set(nine) == set(NETS) and a7["training_grid"] == rp.TRAIN_SHA, "A7 grid")
    refs = {(a,m,t):h for a,m,t,h in a7["selected_weights"]}
    for a in NETS:
        mode = RATE_MODE[a]
        check((nine[a]["mode"],nine[a]["step"],nine[a]["lr"]) == (mode,384,sf.RATES[a]),
              "A7 rate or step changed")
        if mode == "base":
            key = rg.old_key(a,384)
            check(list(key) in a6["needed"] and
                  a6["evaluations"][fp.plan("recheck",*key)["label"]] == refs[a,mode,384],
                  "missing A6 baseline")
        else:
            check(a7["evaluations"][rp.plan("recheck",a,mode,384)["label"]] == refs[a,mode,384],
                  "missing A7 baseline")
    return a7


def source_rows(path,provenance):
    with path.open() as file:
        rows = [dict(r,step=int(r["step"]),reused=int(r["reused"])) for r in csv.DictReader(file)]
    check(fr.sha(rows) == provenance, "source provenance")
    return rows


def selection(a6path,data,sources,w,branch_hash):
    grid,decisions = choose(data,w)
    refs = weights_of(sources)
    check(len(refs) == len(sources), "duplicate sources")
    return dict(version=PROBE.VERSION, panels=fp.LOCK, anchor=rp.ANCHOR_SHA, preregistration=PROBE.PLAN_SHA,
                a6=str(a6path), a6_choices=digest(a6path/"choices.json"),
                a7=str(sf.CHOICE), a7_choices=sf.CHOICE_SHA, branches=branch_hash, provenance=fr.sha(sources),
                grid=grid, decisions=decisions, candidate_weights=[[*k,refs[k]] for k in candidates()],
                **release(decisions,refs))


def audit_receipt(path,a6path=None):
    d = path.parent
    check(path.name == RECEIPT and d.parent == ROOT/"scores" and path.resolve() == path, "choice location")
    report,c = read(d/"summary.json"), read(path)
    outputs = report["outputs"]
    check(report["stage"] == "select" and report["version"] == c["version"] == PROBE.VERSION
          and report["choice"] is None and report["modules"] == modules()
          and report["seed"] == fc.SEED and report["draws"] == fc.DRAWS
          and set(outputs) == OUTPUTS and all((d/f).resolve() == d/f and digest(d/f) == h
                                              for f,h in outputs.items()), "DScale8 selection files")
    a6 = Path(c["a6"])
    check(a6path is None or a6path == a6, "different A6 receipt")
    a7 = locked_controls(a6)
    check(c["a7"] == str(sf.CHOICE) and c["a7_choices"] == report["a7"] == sf.CHOICE_SHA
          and c["a6_choices"] == report["a6"] == a7["a6_choices"]
          and c["preregistration"] == PROBE.PLAN_SHA and c["panels"] == fp.LOCK
          and c["anchor"] == rp.ANCHOR_SHA and c["branches"] == outputs["branches.json"], "selection locks")
    grid = c["grid"]
    check([(r["arch"],r["mode"],r["step"]) for r in grid] ==
          [(a,m,t) for a in NETS for m in MODES for t in STEPS]
          and all(math.isfinite(r["ce"]) and r["ce"] >= 0 and r["selected"] in (0,1)
                  and r["rate_mode"] == RATE_MODE[r["arch"]] and r["lr"] == sf.RATES[r["arch"]]
                  for r in grid), "candidate order or rate")
    n = len(STEPS)
    winners = [min(grid[i:i+n],key=lambda r:r["ce"]) for i in range(0,len(grid),n)]
    check(winners == c["decisions"] == [r for r in grid if r["selected"]], "selection or tie order")
    counts = Counter(r["step"] for r in winners)
    baseline_ce = {r["arch"]:r["selection_ce"] for r in a7["decisions"] if r["policy"] == "nine"}
    check(report["selected_steps"] == {str(t):counts[t] for t in STEPS}
          and all(r["ce"] == baseline_ce[r["arch"]] for r in grid if r["step"] == sf.FORK),
          "selection counts or A7 baseline")
    sources = source_rows(d/"sources.csv",c["provenance"])
    refs = weights_of(sources)
    check(len(refs) == len(sources) == len(c["candidate_weights"])
          and all(r["stage"] == "select" and r["reused"] == int(r["mode"] == BASE) for r in sources)
          and c["candidate_weights"] == [[*k,refs[k]] for k in sorted(refs)]
          and all([a,RATE_MODE[a],384,refs[a,BASE,384]] in a7["selected_weights"] for a in NETS)
          and all(c[k] == v for k,v in release(winners,refs).items()), "unexpected recheck list")
    for table in ("grid","decisions"):
        with (d/(table+".csv")).open() as file:
            check(list(csv.DictReader(file)) == [{k:str(v) for k,v in r.items()} for r in c[table]],
                  "choice table "+table)
    return c


def branches():
    """Audit the exact eight chains once. Bind each A7 eval to its training prefix."""
    names = [f"DScale8-{m}-{a}" for a in NETS for m in MODES]
    audits,points,traces = {},{},{}
    refs = sf.selected()
    for name,d in zip(names,jobs(names),strict=True):
        summary,evidence,*_ = sf.audit(d)
        _,m,a = name.split("-")
        panel = f"scale_{m}_2304"
        check(summary["label"] == name and summary["panel"] == panel and summary["arch"] == a
              and summary["lr"] == sf.RATES[a] and evidence["manifest"] == sf.SUFFIX[panel]
              and summary["steps"] == summary["measured_changes"] == 288
              and summary["full_steps"] == 672 and summary["events"] == 2304
              and summary["questions"] == 6912, "branch coverage")
        p = evidence["prefix"]
        check(p["parent"] == sf.ORIGINAL[a][0] and p["checkpoint"] == refs[a]
              and p["step"] == 384, "A7 ancestor")
        fr.stable(points,(a,BASE,384),dict(run=p["parent"],file=p["checkpoint"],model=p["weights"]))
        for t in STEPS[1:]:
            point = evidence["checkpoints"][t]
            check(point["candidate"] and point["run"] in {s["run"] for s in evidence["segments"]
                  if s["first"] <= t <= s["last"]}, "wrong segment")
            points[a,m,t] = point
            fr.stable(traces,(m,t),evidence["prefixes"][t]["input_trace"])
        full = evidence["full_exposure"]
        check(full["refs"] == 120 and full["ref_objects"] == 24, "reference exposure")
        audits[name] = dict(summary=summary,evidence=evidence)
        print(name,"training verified",flush=True)
    return audits,points


def baseline(stage,a):
    mode = RATE_MODE[a]
    return (fp.plan(stage,*rg.old_key(a,384)) if mode == "base"
            else rp.plan(stage,a,mode,384))


def reuse(d,stage,a,a6path,a7,locks,point,prior):
    mode = RATE_MODE[a]
    if mode == "base":
        receipt = a6path/"choices.json" if stage == "recheck" else None
        arrays,meta = fr.parse(d,stage,*rg.old_key(a,384),locks,receipt)
    else:
        receipt = sf.CHOICE if stage == "recheck" else None
        arrays,meta = rg.new_run(d,stage,a,mode,384,locks,receipt)
    check(meta["label"] == baseline(stage,a)["label"] and meta["run"] == d.name
          and meta["parent"] == point["run"] and meta["weights"] == point["model"]
          and meta["checkpoint_sha256"] == point["file"]
          and [a,mode,384,point["file"]] in a7["selected_weights"], "A7 ancestor mismatch")
    if stage == "select":
        winner, = (r for r in a7["decisions"] if r["policy"] == "nine" and r["arch"] == a)
        check(dict(meta,mode=mode,reused=int(mode == "base")) in prior
              and float(arrays[fp.HOLD[stage]]["ce"].mean()) == winner["selection_ce"],
              "A7 selection replay mismatch")
    return arrays,meta


def collect(a6path,points,locks,choice=None):
    a7 = locked_controls(a6path)
    stage = "recheck" if choice else "select"
    prior = None
    if choice:
        keys = [tuple(k) for k in audit_receipt(choice,a6path)["required"]]
    else:
        keys = candidates()
        prior = source_rows(sf.CHOICE.parent/"sources.csv",a7["provenance"])
        fixed,h = fr.manifest(rp.ANCHOR)
        warm,base = fr.manifest("warm")
        replay,lock = fr.manifest("scale_replay_2304")
        check(h == rp.ANCHOR_SHA and base == fp.DATA["warm"][1] and fixed == warm[:192]
              and lock == sf.SUFFIX["scale_replay_2304"], "training anchor")
        groups = [r["group_id"] for r in replay]
    # Start with m1536's A6 original so fr.parse initializes the layout locks.
    # A7 fast jobs and every DScale8 evaluation must match those exact layouts.
    keys.sort(key=lambda k:(k[1] != BASE, RATE_MODE[k[0]] != "base"))
    names = [(baseline(stage,a) if m == BASE else PROBE.plan(stage,a,m,t))["label"] for a,m,t in keys]
    data,sources,anchor,split,cost = {},[],[],[],[]
    for k,d in zip(keys,jobs(names),strict=True):
        a,m,t = k
        if m == BASE:
            arrays,meta = reuse(d,stage,a,a6path,a7,locks,points[k],prior)
        else:
            arrays,meta = new_run(d,stage,k,locks,choice,points[k])
        if not choice:
            anchor.append(rg.anchor(arrays,*k))
            panel, = (p for p in arrays if p not in fp.HOLD.values())
            split.extend(sc.exposure(fixed,groups,k,arrays[panel]))
        data[k] = arrays[fp.HOLD[stage]]
        sources.append(dict(meta,mode=m,rate_mode=RATE_MODE[a],reused=int(m == BASE)))
        result = read(d/"result.json")
        cost.append(dict(label=meta["label"],run=d.name,reused=int(m == BASE),
                         process_s=read(d/"exit.json")["seconds"],**{f:result[f] for f in
                         ("items","predictions","wall_s","peak_bytes","cache_hits","cache_writes")}))
        print(meta["label"],d.name,"verified",flush=True)
    return data,sources,anchor,split,cost


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a6",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--recheck",type=Path)
    args = parser.parse_args()
    d = args.out
    check(__debug__ and d.parent == ROOT/"scores" and d.resolve() == d and not d.exists(), "fresh output")
    if args.recheck:
        receipt = audit_receipt(args.recheck,args.a6)
    else:
        locked_controls(args.a6)
    stage = "recheck" if args.recheck else "select"
    audits,points = branches()
    locks = {}
    data,sources,train,split,cost = collect(args.a6,points,locks)
    rows,w = cohort("select")
    d.mkdir()
    new(d/"branches.json",audits)
    chosen = selection(args.a6,data,sources,w,digest(d/"branches.json"))
    if args.recheck:
        # Do not read a single recheck answer before replaying all selection inputs.
        check(chosen == receipt, "selection replay mismatch")
        selection_ids = {r["group_id"] for r in rows}
        rows,w = cohort(stage)
        check(not selection_ids.intersection(r["group_id"] for r in rows), "selection overlap")
        data,sources,_,_,cost = collect(args.a6,points,locks,args.recheck)
        check(weights_of(sources) == {(a,m,t):h for a,m,t,h in receipt["selected_weights"]},
              "recheck weights changed")
    else:
        new(d/RECEIPT,chosen)
        fc.save(d,"decisions",chosen["decisions"])
        fc.save(d,"grid",chosen["grid"])
        fc.save(d,"training",train)
        fc.save(d,"exposure",split)
    metrics = [dict(arch=a,mode=m,step=t,rate_mode=RATE_MODE[a],lr=sf.RATES[a],
                    **fc.line(rows,arr,fp.HOLD[stage],"all")) for (a,m,t),arr in data.items()]
    fc.save(d,"metrics",metrics)
    fc.save(d,"sources",sources)
    fc.save(d,"cost",cost)
    fc.save(d,"comparisons",paired(data,rows,chosen["decisions"],w,selection=not args.recheck))
    counts = Counter(r["step"] for r in chosen["decisions"])
    new(d/"summary.json",dict(outputs={f.name:digest(f) for f in d.iterdir()},stage=stage,
        version=PROBE.VERSION,command=sys.argv,a6=chosen["a6_choices"],a7=chosen["a7_choices"],
        selected_steps={t:counts[t] for t in STEPS},seed=fc.SEED,draws=fc.DRAWS,
        choice=digest(args.recheck) if args.recheck else None,numpy=np.__version__,python=sys.version,
        modules=modules()))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
