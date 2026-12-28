"""DScale9. Choose independently on A6 select, freeze, then compare matched minus random."""
import argparse
import csv
from functools import partial
import math
from pathlib import Path
import re
import sys

import numpy as np

from . import balance_fork as TRAIN, balance_probe as PROBE, view_choice as shared
from . import fit_choice as fc, fit_probe as fp, fit_read as fr, rate_grid as rg, rate_probe as rp
from . import scale_choice as sc
from .balance_probe import MODES, NETS, STEPS, read
from .large_choice import auc_draws
from .locks import ROOT, digest
from .records import new
from .scale_choice import BASE, cohort, weights_of
from .score_io import check
from .view_choice import jobs

FAMILY = "DScale9"
ARMS = MODES
FIXED = (672,)
RECEIPT = "balance_choices.json"
OUTPUTS = (shared.OUTPUTS - {shared.RECEIPT}) | {RECEIPT}
SOURCE_FILES = ("balance_probe", "balance_fork")

# The parameterized DScale4 reader retains DScale3's A6 source and layout checks.
# Bind only the study-specific arms, checkpoint schedule and replay admission.
STUDY = sys.modules[__name__]
resolve = partial(shared.resolve, study=STUDY)
candidates = partial(shared.candidates, study=STUDY)
choose = partial(shared.choose, study=STUDY)
source = partial(shared.source, study=STUDY)
new_run = partial(shared.new_run, study=STUDY)


def endpoints(decisions):
    cells = {(a,m,str(t)):(a,m,t) for a in NETS for m in MODES for t in FIXED}
    cells.update({(a,BASE,"384"):(a,BASE,384) for a in NETS})
    check([(r["arch"],r["mode"]) for r in decisions] == [(a,m) for a in NETS for m in MODES],
          "incomplete or duplicate decisions")
    for r in decisions:
        a,m = r["arch"],r["mode"]
        check(r["selected"] == 1, "unselected decision")
        cells[a,m,"chosen"] = resolve(a,m,r["step"])
    return cells


def release(decisions,refs):
    check(set(refs) == set(candidates()) and all(re.fullmatch("[a-f0-9]{64}",h) for h in refs.values()),
          "missing candidate weights")
    required = sorted(set(endpoints(decisions).values()))
    todo = {PROBE.plan("recheck",*k)["label"]:refs[k] for k in required if k[1] != BASE}
    return dict(required=[list(k) for k in required], evaluations=todo,
                selected_weights=[[*k,refs[k]] for k in required])


def contrasts(values,policies):
    for z in policies:
        for m,n in (("matched","random"),("matched",BASE),("random",BASE)):
            name = m+"_minus_"+n
            diff = {}
            for a in NETS:
                left,right = values[a,n,"384" if n == BASE else z],values[a,m,z]
                yield a,name,z,left,right
                diff[a] = right-left
            yield "interaction",name,z,diff["m512"],diff["t320"]
        for m in MODES:
            yield "t320-m512",m,z,values["m512",m,z],values["t320",m,z]


def paired(data,rows,decisions,weights,*,selection=False):
    cells = endpoints(decisions)
    steps = STEPS[1:] if selection else FIXED
    policies = tuple(map(str,steps))+("chosen",)
    cells.update({(a,m,str(t)):(a,m,t) for a in NETS for m in MODES for t in steps})
    check(set(data) == set(cells.values()), "unexpected comparisons")
    state = np.asarray([r["visibility"] for r in rows])
    binary = {"vis_hit","type_hit","loc_hit","singles","joint_strict","vis_alarm"}
    metrics = [(k,"all") for k in ("ce","vis_ce","type_ce","loc_ce","brier","hit",
                                  "vis_hit","type_hit","loc_hit","auroc")]
    metrics += [(k,"visible") for k in ("singles","joint_strict","type_hit","loc_hit")]
    metrics += [("vis_alarm",s) for s in ("normal","invisible","visible")]
    out = []
    for field,subset in metrics:
        keep = state == subset if subset != "all" else np.ones(len(rows),bool)
        w = weights[:,keep]
        check(keep.any() and (w.sum(axis=1)>0).all(), "empty product draw")
        w = w/w.sum(axis=1,keepdims=True)
        # Each vector holds the point, then the same paired product draws across all cells.
        stats, raw = {}, {}
        for k,item in data.items():
            if field == "auroc":
                stats[k] = auc_draws(rows,item["vis_score"],w)
            else:
                raw[k] = x = item[field][keep].astype(float)
                check(np.isfinite(x).all() and (field not in binary or np.isin(x,[0,1]).all()), "metric")
                stats[k] = np.r_[x.mean(),w@x]
        changes = {}
        if field in binary:
            for a,name,z,l,r in contrasts({k:raw[v] for k,v in cells.items()},policies):
                if a != "interaction":
                    changes[a,name,z] = int((r>l).sum()),int((r<l).sum())
        for a,name,z,left,right in contrasts({k:stats[v] for k,v in cells.items()},policies):
            delta = right-left
            lo,hi = fc.ci(delta[1:])
            up,down = changes.get((a,name,z),(None,None))
            out.append(dict(arch=a,contrast=name,policy=z,metric=field,subset=subset,n=int(keep.sum()),
                            before=float(left[0]),after=float(right[0]),delta=float(delta[0]),
                            lo=lo,hi=hi,draws=len(w),up=up,down=down))
    return out


def modules():
    return dict(sc.modules(), **{m:digest(Path(__file__).with_name(m+".py")) for m in
            (*SOURCE_FILES,"balance_choice","view_choice","large_choice","fit_training",
             "supervision_ledger","schedule_train","continuation","scale_inventory")})


def source_rows(d, *, original=False):
    with (d/"sources.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["step"] = int(row["step"])
        if not original:
            row["reused"] = int(row["reused"])
    return rows


def locked_a6(path):
    c = sc.locked_a6(path)
    sources = source_rows(path,original=True)
    check(fr.sha(sources) == c["selection_sources"], "A6 sources changed")
    for a in NETS:
        row, = (s for s in sources if (s["arch"],s["phase"],s["step"]) == (a,BASE,384))
        check(row["stage"] == "select" and row["label"] == fp.plan("select",a,BASE,384)["label"]
              and row["parent"] == TRAIN.st.ORIGINAL[a][0]
              and row["checkpoint_sha256"] == c["evaluations"][fp.plan("recheck",a,BASE,384)["label"]],
              "A6 original ancestor")
    return c


def verify_sources(d,a6,sources,grid):
    """Bind the release to the actual training saves and the reused A6 control rows."""
    original = source_rows(a6,original=True)
    audits = read(d/"branches.json")
    with (d/"metrics.csv").open() as f:
        metrics = list(csv.DictReader(f))
    losses = {(r["arch"],r["mode"],int(r["step"])):float(r["ce"]) for r in metrics
              if r["cohort"] == fp.HOLD["select"] and r["route"] == "all"}
    check(len(losses) == len(metrics) == len(candidates()) and set(losses) == set(candidates())
          and all(r["ce"] == losses[resolve(r["arch"],r["mode"],r["step"])] for r in grid),
          "selection metric mismatch")
    for s in sources:
        a,m,t = s["arch"],s["mode"],s["step"]
        check(s["stage"] == "select" and s["phase"] == m and s["reused"] == int(m == BASE),
              "selection stage or reuse")
        if m == BASE:
            check({k:v for k,v in s.items() if k not in ("mode","reused")} in original, "A6 control row")
            continue
        plan = PROBE.plan("select",a,m,t)
        e = audits[plan["fit_owner"]]["evidence"]
        point = e["checkpoints"][str(t)]
        check(s["label"] == plan["label"] and point["candidate"] is True
              and (s["parent"],s["weights"],s["checkpoint_sha256"]) ==
                  (point["run"],point["model"],point["file"])
              and e["prefix"]["checkpoint"] == next(r["checkpoint_sha256"] for r in sources
                  if r["arch"] == a and r["mode"] == BASE), "selection parent or save")


def audit_receipt(path,a6path=None):
    hashes = PROBE.prereg()
    d = path.parent
    check(path.name == RECEIPT and d.parent == ROOT/"scores" and path.resolve() == path, "choice location")
    report,c = read(d/"summary.json"),read(path)
    outputs = report["outputs"]
    check(report["stage"] == "select" and report["version"] == c["version"] == PROBE.VERSION
          and report["choice"] is None and report["modules"] == modules()
          and (report["seed"],report["draws"]) == (fc.SEED,fc.DRAWS) == (20261228,2000)
          and set(outputs) == OUTPUTS and all((d/f).resolve() == d/f and digest(d/f) == h
                                              for f,h in outputs.items()), "balance selection files")
    a6 = Path(c["a6"])
    check((a6path is None or a6 == a6path) and a6.parent == ROOT/"scores" and a6.resolve() == a6
          and digest(a6/"choices.json") == report["a6"] == c["a6_choices"]
          and c["preregistration"] == PROBE.PLAN_SHA and c["balance"] == PROBE.BALANCE_SHA
          and c["manifests"] == hashes and c["panels"] == fp.LOCK
          and c["anchor"] == rp.ANCHOR_SHA and c["branches"] == outputs["branches.json"], "selection locks")
    original = locked_a6(a6)
    grid = c["grid"]
    check([(r["arch"],r["mode"],r["step"]) for r in grid] ==
          [(a,m,t) for a in NETS for m in MODES for t in STEPS]
          and all(math.isfinite(r["ce"]) and r["ce"] >= 0 for r in grid), "candidate order")
    n = len(STEPS)
    winners = [min(grid[i:i+n],key=lambda r:r["ce"]) for i in range(0,len(grid),n)]
    check(winners == c["decisions"] == [r for r in grid if r["selected"]], "selection or tie order")
    sources = source_rows(d)
    refs = weights_of(sources)
    check(len(refs) == len(sources) and fr.sha(sources) == c["provenance"]
          and c["candidate_weights"] == [[*k,refs[k]] for k in candidates()], "selection provenance")
    for a in NETS:
        check(refs[a,BASE,384] == original["evaluations"][fp.plan("recheck",a,BASE,384)["label"]]
              and len({r["ce"] for r in grid if r["arch"] == a and r["step"] == 384}) == 1,
              "changed shared A6 control")
    check(all(c[k] == v for k,v in release(winners,refs).items()), "unexpected recheck list")
    verify_sources(d,a6,sources,grid)
    for table in ("grid","decisions"):
        with (d/(table+".csv")).open() as f:
            check(list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in c[table]],
                  "choice table "+table)
    return c


def branches(a6):
    names = [f"{FAMILY}-{m}-{a}" for a in NETS for m in MODES]
    audits,points,shared_traces,exposure = {},{},{},[]
    manifests = PROBE.prereg()
    for name,d in zip(names,jobs(names),strict=True):
        summary,evidence,history,_,_ = TRAIN.audit(d)
        _,m,a = name.split("-")
        panel = f"balance_{m}_2304"
        check(summary["label"] == name and summary["arch"] == a and summary["panel"] == panel
              and summary["steps"] == 288 and summary["full_steps"] == 672
              and summary["events"] == 2304 and summary["questions"] == 6912
              and evidence["manifest"] == manifests[panel] and evidence["identity"]["receipt"] == PROBE.BALANCE_SHA,
              "balance training coverage")
        full,prefix = evidence["full_exposure"],evidence["prefix"]
        check(full["events"] == 5376 and full["questions"] == 16128
              and full["images"] == full["objects"] == full["route_views"] == 4754
              and full["semantic"] == 14262 and full["refs"] == 120 and full["ref_objects"] == 24,
              "unexpected supervision")
        check((prefix["parent"],prefix["evidence_sha256"]) == TRAIN.st.ORIGINAL[a]
              and prefix["checkpoint"] == a6["evaluations"][fp.plan("recheck",a,BASE,384)["label"]],
              "different A6 ancestor")
        fr.stable(shared_traces,m,full["input_trace"])
        fr.stable(points,(a,BASE,384),dict(run=prefix["parent"],file=prefix["checkpoint"],model=prefix["weights"]))
        for t in STEPS[1:]:
            point = evidence["checkpoints"][t]
            check(point["candidate"] is True, "noncandidate save")
            points[a,m,t] = point
            exposure.append(dict(arch=a,mode=m,step=t,parent_step_s=sum(v["seconds"] for v in history[:384]),
                                 added_step_s=sum(v["seconds"] for v in history[384:t]),**evidence["prefixes"][t]))
        audits[name] = dict(summary=summary,evidence=evidence)
        print(name,"training verified",flush=True)
    return audits,points,exposure


def collect(a6path,points,locks,choice=None):
    stage = "recheck" if choice else "select"
    keys = [tuple(k) for k in audit_receipt(choice,a6path)["required"]] if choice else candidates()
    keys.sort(key=lambda k:k[1] != BASE)
    names = [(fp if m == BASE else PROBE).plan(stage,a,m,t)["label"] for a,m,t in keys]
    data,sources,anchor,cost = {},[],[],[]
    if not choice:
        original = source_rows(a6path,original=True)
    for k,d in zip(keys,jobs(names),strict=True):
        a,m,t = k
        point = points[k]
        if m == BASE:
            path = a6path/"choices.json" if choice else None
            arrays,meta = fr.parse(d,stage,*k,locks,path)
            check((choice or meta in original) and meta["parent"] == TRAIN.st.ORIGINAL[a][0] == point["run"]
                  and meta["checkpoint_sha256"] == point["file"] and meta["weights"] == point["model"],
                  "A6 original evaluation")
        else:
            arrays,meta = new_run(d,stage,k,locks,choice,point)
        if not choice:
            anchor.append(rg.anchor(arrays,*k))
        data[k] = arrays[fp.HOLD[stage]]
        sources.append(dict(meta,mode=m,reused=int(m == BASE)))
        result = read(d/"result.json")
        cost.append(dict(label=meta["label"],run=d.name,reused=int(m == BASE),
                         process_s=read(d/"exit.json")["seconds"],**{f:result[f] for f in
                         ("items","predictions","wall_s","peak_bytes","cache_hits","cache_writes")}))
        print(meta["label"],d.name,"verified",flush=True)
    return data,sources,anchor,cost


def selection(a6path,data,sources,w,branch_hash):
    grid,decisions = choose(data,w)
    refs = weights_of(sources)
    check(len(refs) == len(sources) and all(s["stage"] == "select" and s["reused"] == int(s["mode"] == BASE)
          for s in sources), "selection source coverage")
    return dict(version=PROBE.VERSION,panels=fp.LOCK,anchor=rp.ANCHOR_SHA,
                a6=str(a6path),a6_choices=digest(a6path/"choices.json"),preregistration=PROBE.PLAN_SHA,
                balance=PROBE.BALANCE_SHA,manifests=PROBE.prereg(),grid=grid,decisions=decisions,
                provenance=fr.sha(sources),branches=branch_hash,candidate_weights=[[*k,refs[k]] for k in candidates()],
                **release(decisions,refs))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--a6",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--recheck",type=Path)
    args = cli.parse_args()
    d = args.out
    check(__debug__ and d.parent == ROOT/"scores" and d.resolve() == d and not d.exists(), "fresh output")
    PROBE.prereg()
    stage = "recheck" if args.recheck else "select"
    if args.recheck:
        receipt = audit_receipt(args.recheck,args.a6)
    audits,points,exposure = branches(locked_a6(args.a6))
    locks = {}
    data,sources,train,cost = collect(args.a6,points,locks)
    rows,w = cohort("select")
    d.mkdir()
    new(d/"branches.json",audits)
    chosen = selection(args.a6,data,sources,w,digest(d/"branches.json"))
    if args.recheck:
        # Only a full replay of every candidate and the training ledger releases recheck answers.
        check(chosen == receipt, "selection replay mismatch")
        data,sources,_,cost = collect(args.a6,points,locks,args.recheck)
        check(weights_of(sources) == {(a,m,t):h for a,m,t,h in receipt["selected_weights"]},
              "recheck weights changed")
        rows,w = cohort(stage)
    else:
        new(d/RECEIPT,chosen)
        fc.save(d,"decisions",chosen["decisions"])
        fc.save(d,"grid",chosen["grid"])
        fc.save(d,"training",train)
        fc.save(d,"exposure",exposure)
    metrics = [dict(arch=a,mode=m,step=t,**fc.line(rows,arr,fp.HOLD[stage],"all"))
               for (a,m,t),arr in data.items()]
    fc.save(d,"metrics",metrics)
    fc.save(d,"sources",sources)
    fc.save(d,"cost",cost)
    fc.save(d,"comparisons",paired(data,rows,chosen["decisions"],w,selection=not args.recheck))
    new(d/"summary.json",dict(outputs={f.name:digest(f) for f in d.iterdir()},stage=stage,
        version=PROBE.VERSION,command=sys.argv,a6=chosen["a6_choices"],seed=fc.SEED,draws=fc.DRAWS,
        choice=digest(args.recheck) if args.recheck else None,numpy=np.__version__,python=sys.version,
        modules=modules()))
    if not args.recheck:
        check(audit_receipt(d/RECEIPT,args.a6) == chosen, "selection readback")
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
