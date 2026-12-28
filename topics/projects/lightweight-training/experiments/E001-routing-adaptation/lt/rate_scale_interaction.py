"""DScale8c. Paired high-minus-base interactions on two accepted recheck bundles."""
import argparse
from pathlib import Path
import os
import sys

import numpy as np

from . import expansion_contrast as ec, fit_choice as fc, fit_probe as fp, fit_read as fr
from . import rate_scale_choice as rc, rate_probe as rp, scale_choice as sc, scale_ranking
from .locks import REAL, REVISION, ROOT, digest, disk
from .records import EXP, REGISTER, new, stamp
from .scale_probe import read
from .score_io import check

NETS = ("m512", "t320")
ARMS = ("new", "replay")
STUDIES = {3: (sc, sc.sp), 8: (rc, rc.PROBE)}
LR = {3: .0001, 8: .0002}
POLICIES = ("576", "chosen")
CROSS = "t320-m512"
PANEL = "a6_recheck"
METRICS = (("ce","all"), ("vis_ce","all"), ("type_ce","all"), ("loc_ce","all"),
           ("hit","all"), ("brier","all"), ("singles","all"), ("singles","visible"),
           ("joint_strict","visible"), ("type_hit","visible"), ("loc_hit","visible"),
           ("vis_alarm","visible"), ("vis_alarm","normal"), ("vis_alarm","invisible"))


def mapping(study, receipt, sources):
    """Bind logical chosen arms to physical rechecks, including the shared 384 control."""
    module, _ = STUDIES[study]
    # The required physical set alone cannot distinguish choosing 384 versus 576.
    grid = receipt["grid"]
    check([(r["arch"],r["mode"],r["step"]) for r in grid] ==
          [(a,m,t) for a in module.NETS for m in module.MODES for t in sc.STEPS]
          and [r for r in grid if r["selected"] == 1] == receipt["decisions"], "choice release flags")
    refs = {(a,m,t):h for a,m,t,h in receipt["candidate_weights"]}
    check(len(refs) == len(receipt["candidate_weights"]) and
          all(receipt[k] == v for k,v in module.release(receipt["decisions"], refs).items()),
          "choice release")
    cells = module.endpoints(receipt["decisions"])
    physical = {}
    for row in sources:
        a, m, t = row["arch"], row["mode"], int(row["step"])
        rate = rc.RATE_MODE[a] if study == 8 else "base"
        phase = "fast" if m == sc.BASE and rate == "fast" else m
        check((a,m,t) not in physical and row["stage"] == "recheck" and row["phase"] == phase
              and row["reused"] == str(int(m == sc.BASE)) and row["checkpoint_sha256"] == refs[a,m,t]
              and (study == 3 or row["rate_mode"] == rate), "recheck source mapping")
        physical[a,m,t] = row
    check(set(physical) == set(cells.values()), "source coverage")
    wanted = {k:v for k,v in cells.items() if k[0] in NETS and
              ((k[1] in ARMS and k[2] in POLICIES) or k[1:] == (sc.BASE,"384"))}
    check(len(wanted) == 10, "logical endpoints")
    return wanted, {k:physical[k] for k in sorted(set(wanted.values()))}


def training(study, sources, branches, shared):
    """Match each checkpoint to its chain, and each input trace across rates."""
    for a in NETS:
        base = sources[a, sc.BASE, 384]
        parent, lock = (sc.sf.st if study == 3 else rc.sf).ORIGINAL[a]
        for m in ARMS:
            name = f"DScale{study}-{m}-{a}"
            branch = branches[name]
            summary, ev = branch["summary"], branch["evidence"]
            p = ev["prefix"]
            check(summary["label"] == name and summary["arch"] == a and summary["lr"] == LR[study]
                  and summary["schedule"] == "constant" and summary["steps"] == summary["measured_changes"] == 288
                  and summary["full_steps"] == summary["full_nonzero_lr"] == 672
                  and ev["manifest"] == rc.sf.SUFFIX[f"scale_{m}_2304"], "training schedule")
            check(p["step"] == 384 and p["parent"] == parent == base["parent"]
                  and p["evidence_sha256"] == lock and p["checkpoint"] == base["checkpoint_sha256"]
                  and p["weights"] == base["weights"], "origin mismatch")
            fr.stable(shared, (study,a), tuple(p[k] for k in ("checkpoint","opt","scheduler","stream")))
            for t in sc.STEPS:
                prefix = ev["prefixes"][str(t)]
                check(prefix["events"] == t*8 and prefix["questions"] == t*24 and
                      prefix["objects"] == (t if m == "new" else 384)*8, "training exposure")
                fr.stable(shared, ("common" if t == 384 else m,t), prefix["input_trace"])
                if (a,m,t) in sources:
                    row = sources[a,m,t]
                    point = ev["checkpoints"][str(t)]
                    check(point["candidate"] and point["run"] == row["parent"] and
                          point["file"] == row["checkpoint_sha256"] and point["model"] == row["weights"],
                          "suffix checkpoint")


def bundle(study, folder, sha, shared):
    """Only inspect release metadata. Never replay the selection panel."""
    module, probe = STUDIES[study]
    scores = ROOT/"scores"
    path = folder/"summary.json"
    check(folder.parent == scores and path.resolve() == path and digest(path) == sha and
          (study != 3 or sha == scale_ranking.SHA), "recheck directory or SHA")
    report = read(path)
    required = {"metrics.csv","comparisons.csv","branches.json","sources.csv"}
    if study == 8:
        required.add("cost.csv")
    check(report["stage"] == "recheck" and report["version"] == probe.VERSION
          and report["seed"] == fc.SEED == 20261228 and report["draws"] == fc.DRAWS == 2000
          and report["modules"] == module.modules() and set(report["outputs"]) == required
          and all((folder/k).resolve() == folder/k and digest(folder/k) == v
                  for k,v in report["outputs"].items()), "recheck evidence")
    cmd = report["command"]
    check(cmd.count("--recheck") == 1, "choice argument")
    choice = Path(cmd[cmd.index("--recheck")+1])
    check(choice.name == module.RECEIPT and choice.parent.parent == scores and choice.resolve() == choice
          and digest(choice) == report["choice"], "frozen choice")
    receipt = read(choice)
    check(receipt["branches"] == report["outputs"]["branches.json"] and receipt["version"] == probe.VERSION
          and receipt["preregistration"] == probe.PLAN_SHA and receipt["panels"] == fp.LOCK
          and receipt["a6_choices"] == report["a6"], "choice provenance")
    a6 = Path(receipt["a6"])/"choices.json"
    check(a6.parent.parent == scores and a6.resolve() == a6 and digest(a6) == report["a6"], "A6 release")
    fr.stable(shared, "a6", (a6,report["a6"]))
    old = a6
    if study == 8:
        old = rc.sf.CHOICE
        check(str(old) == receipt["a7"] and old.resolve() == old and
              digest(old) == report["a7"] == receipt["a7_choices"] == rc.sf.CHOICE_SHA, "A7 release")
    cells, sources = mapping(study, receipt, ec.table(folder/"sources.csv"))
    training(study, sources, read(folder/"branches.json"), shared)
    meta = dict(directory=str(folder), summary=sha, outputs=report["outputs"], choice=str(choice),
                choice_sha256=report["choice"], origin=str(old), origin_sha256=digest(old))
    return cells, sources, meta


def endpoint(study, key, source, meta, rows, locks):
    a,m,t = key
    probe = STUDIES[study][1]
    choice = Path(meta["choice"])
    if m == sc.BASE:
        # A7 calls this job "fast" while DScale8 records the logical mode "original".
        probe = fp if study == 3 else rp
        key = a,source["phase"],t
        choice = Path(meta["origin"])
    d = ROOT/"runs"/source["run"]
    init = ROOT/"runs"/source["parent"]/f"step-{t:05d}.pt"
    check(d.parent == ROOT/"runs" and d.resolve() == d and init.parent.parent == ROOT/"runs"
          and init.resolve() == init and digest(d/"config.json") == source["config"]
          and digest(init) == source["checkpoint_sha256"], "source checkpoint or configuration")
    c = read(d/"config.json")
    regfile = REGISTER/(d.name+".json")
    reg = read(regfile)
    check(reg["label"] == c["label"] == source["label"] and reg["run_id"] == d.name
          and reg["split"] == c["panels"] == [PANEL] and reg["acceptance"]["weights"] == source["weights"]
          and Path(c["init"]) == init and init.parent.name in c["parents"] and c["fit_stage"] == "recheck"
          and c["side"] == 448 and c["k"] == 64 and c["ref_k"] == [16] and c["slots"] == [0]
          and c["taps"] == [16] and c["fields"] == list(fp.SINGLES) and c["routes"] == list(fp.ROUTES)
          and c["micro_eval"] == 3 and c["seed"] == 42 and c["deterministic"] and c["require_cache"],
          "registered replay")
    check(read(choice)["evaluations"][source["label"]] == source["checkpoint_sha256"], "choice weight")
    values, trace = ec.endpoint(key, source, choice, probe, rows, locks)
    trace.update(study=study, lr=LR[study], register=digest(regfile), rate_mode="fast" if study==8 else "base")
    return values, trace


def check_metrics(study, data, rows, table):
    by_key = ec.index(table, ("arch","mode","step"))
    for (a,m,t), arrays in data.items():
        ref = by_key[a,m,str(t)]
        if study == 8:
            check(ref["rate_mode"] == "fast" and float(ref["lr"]) == LR[study], "endpoint rate")
        expected = fc.line(rows, arrays, PANEL, "all")
        check(all(ref[k] == str(v) for k,v in expected.items()), "endpoint metrics drift")


def effect(arch, name, policy, field, subset, before, after, w, direct):
    diff = after-before
    binary = direct and (subset != "all" or field == "singles")
    check(np.isfinite(diff).all(), "nonfinite contrast")
    lo, hi = fc.ci(w@diff)
    return dict(arch=arch, contrast=name, policy=policy, metric=field, subset=subset, n=len(diff),
                before=float(before.mean()), after=float(after.mean()), delta=float(diff.mean()),
                lo=lo, hi=hi, draws=len(w), up=int((diff>0).sum()) if binary else None,
                down=int((diff<0).sum()) if binary else None)


def within(study, values, policy, field, subset, w):
    """Rebuild the matching upstream effects, including both interaction encodings."""
    if study == 3 and (field,subset) == ("singles","all"):
        return  # DScale3 stores the three state counts in metrics.csv only.
    for m,n in (("new","replay"), ("new",sc.BASE), ("replay",sc.BASE)):
        name = m+"_minus_"+n
        changes = []
        for a in NETS:
            left,right = values[study,a,n], values[study,a,m]
            changes.append(right-left)
            yield effect(a,name,policy,field,subset,left,right,w,True)
        arch, label = ("interaction", name) if study == 3 else ("t320","interaction_"+name)
        yield effect(arch,label,policy,field,subset,*changes,w,False)
    for m in ARMS:
        arch,label = (CROSS,m) if study == 3 else ("t320","architecture_"+m)
        yield effect(arch,label,policy,field,subset,values[study,"m512",m],values[study,"t320",m],w,True)


def compare(data, cells, state, weights):
    check(all(set(data[s]) == set(cells[s].values()) for s in STUDIES), "endpoint coverage")
    output, upstream = [], {s:[] for s in STUDIES}
    for field,subset in METRICS:
        keep = state == subset if subset != "all" else np.ones(len(state), bool)
        w = weights[:,keep]
        check(keep.any() and (w.sum(1)>0).all(), "empty product draw")
        w = w/w.sum(1,keepdims=True)
        for policy in POLICIES:
            values, steps = {}, {}
            for s in STUDIES:
                for a in NETS:
                    for m in (*ARMS,sc.BASE):
                        key = cells[s][a,m,"384" if m == sc.BASE else policy]
                        values[s,a,m] = data[s][key][field][keep]
                        if m != sc.BASE:
                            steps[f"d{s}_{a}_{m}_step"] = key[2]
                upstream[s].extend(within(s,values,policy,field,subset,w))
            for mode in (*ARMS, "interaction", sc.BASE):
                if mode == sc.BASE and policy != "576":
                    continue
                pairs = {}
                for a in NETS:
                    pairs[a] = tuple((values[s,a,"new"]-values[s,a,"replay"] if mode == "interaction"
                                      else values[s,a,mode]) for s in STUDIES)
                pairs[CROSS] = tuple(t-m for t,m in zip(pairs["t320"],pairs["m512"],strict=True))
                for arch,pair in pairs.items():
                    row = effect(arch,"rate_"+mode,"384" if mode==sc.BASE else policy,
                                 field,subset,*pair,w,arch in NETS and mode != "interaction")
                    row.update({k:v if mode != sc.BASE else None for k,v in steps.items()})
                    output.append(row)
    check(len(output) == 294 and len(upstream[3]) == 286 and len(upstream[8]) == 308, "contrast coverage")
    return output, upstream


def run(inputs, out):
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and out.parent == ROOT/"scores"
          and out.resolve() == out and not out.exists(), "CPU only, new score directory")
    disk()
    bundles, shared = {}, {}
    for study in STUDIES:
        bundles[study] = bundle(study,*inputs[study],shared)
    check(len({src["run"] for _,sources,_ in bundles.values() for src in sources.values()}) ==
          sum(len(sources) for _,sources,_ in bundles.values()), "duplicate physical run")
    rows, weights = sc.cohort("recheck")
    state,_ = scale_ranking.panel(rows)
    data, cells, locks, traces = {}, {}, {}, []
    for study,(mapping_,sources,meta) in bundles.items():
        data[study], cells[study] = {}, mapping_
        for key,source in sources.items():
            data[study][key], trace = endpoint(study,key,source,meta,rows,locks)
            traces.append(trace)
        check_metrics(study,data[study],rows,ec.table(inputs[study][0]/"metrics.csv"))
    results,upstream = compare(data,cells,state,weights)
    for s in STUDIES:
        ec.crosscheck(upstream[s], ec.table(inputs[s][0]/"comparisons.csv"))
    out.mkdir()
    fc.save(out,"sources",traces)
    fc.save(out,"comparisons",results)
    modules = dict(rc.modules(), **{name:digest(Path(__file__).with_name(name+".py")) for name in
                   ("expansion_contrast","scale_ranking","rate_scale_interaction")})
    new(out/"summary.json", dict(study="DScale8c", at=stamp(), command=sys.orig_argv,
        inputs={s:info for s,(_,_,info) in bundles.items()}, modules=modules, python=sys.version,
        numpy=np.__version__, dataset=REAL, model=REVISION, panel=PANEL, manifest_sha256=fp.LOCK[PANEL],
        plan_sha256=digest(EXP/"records/RATE-SCALE-INTERACTION.md"), products=24, seed=fc.SEED, draws=fc.DRAWS,
        physical_endpoints=len(traces), crosschecked={s:len(v) for s,v in upstream.items()},
        comparisons=len(results), added_gpu_h=0, cpus=sorted(os.sched_getaffinity(0)),
        outputs={f.name:digest(f) for f in out.iterdir()}))
    print(out, digest(out/"summary.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scale","rate"):
        p.add_argument("--"+name, required=True, type=Path)
        p.add_argument("--"+name+"-sha", required=True)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run({3:(a.scale,a.scale_sha), 8:(a.rate,a.rate_sha)}, a.out)


if __name__ == "__main__":
    main()
