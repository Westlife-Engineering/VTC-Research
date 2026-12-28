"""DScale11. Pair ten fixed expansion strategies with the original DScale3 replay."""
import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import axis_choice as ac, fit_choice as fc, fit_probe as fp, fit_read as fr
from . import scale_account, scale_choice as sc, scale_ranking, view_choice as vc
from .locks import ROOT, REAL, REVISION, digest, disk
from .records import EXP, new, stamp
from .scale_probe import read
from .score_io import check, unique_keys

PLAN = ROOT/"scores/dscale11-prereg/EXPANSION-CONTRAST.md"
PLAN_SHA = "6a10807487125a6c98dd42f95e4d5d6445883dd0574b724301ec00e6f7c4fa42"
STUDIES = {3:(sc, sc.sp, sc.MODES), 4:(vc, vc.PROBE, vc.ARMS), 7:(ac, ac.PROBE, ac.ARMS)}
ARMS = ("camera", "new", "route_plus", "route_minus", "support2", "options",
        "coarse_first", "coarse_last", "factored", "reword")
NETS = ("m512", "t320")
POLICIES = ("576", "672", "chosen")
METRICS = (("ce", "all"), ("singles", "visible"), ("joint_strict", "visible"),
           ("vis_alarm", "visible"), ("vis_alarm", "normal"), ("vis_alarm", "invisible"))
PANEL = "a6_recheck"
KEY = ("arch", "contrast", "policy", "metric", "subset")


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def index(rows, fields):
    result = {tuple(r[k] for k in fields):r for r in rows}
    check(len(result) == len(rows), "duplicate keys "+str(fields))
    return result


def bundle(study, folder, sha, control):
    """Only consume complete, digest-pinned rechecks linked to a frozen selection."""
    module, probe, arms = STUDIES[study]
    check(folder.resolve() == folder and folder.parent == ROOT/"scores"
          and digest(folder/"summary.json") == sha, "recheck path or SHA")
    report = read(folder/"summary.json")
    required = {"branches.json", "sources.csv", "metrics.csv", "comparisons.csv"}
    if study != 3:
        required.add("cost.csv")
    check(report["stage"] == "recheck" and report["version"] == probe.VERSION
          and report["seed"] == fc.SEED == 20261228 and report["draws"] == fc.DRAWS == 2000
          and report["modules"] == module.modules() and set(report["outputs"]) == required
          and all((folder/f).resolve() == folder/f and digest(folder/f) == h
                  for f,h in report["outputs"].items()), "recheck evidence")
    cmd = report["command"]
    check(cmd.count("--recheck") == 1, "missing choice argument")
    path = Path(cmd[cmd.index("--recheck")+1])
    check(path.parent.parent == ROOT/"scores" and path.name == module.RECEIPT
          and path.resolve() == path and digest(path) == report["choice"], "choice path or SHA")
    receipt = module.audit_receipt(path, control)
    check(receipt["branches"] == report["outputs"]["branches.json"]
          and (report["a6"] == receipt["a6_choices"] if study == 3
               else report["scale"] == receipt["scale_choices"]), "training or control receipt")
    cells = (sc.endpoints(receipt["decisions"]) if study == 3 else
             module.endpoints(receipt["decisions"], receipt["controls"]))
    weights = {(a,m,t):h for a,m,t,h in receipt["selected_weights"]}
    sources = {}
    for row in table(folder/"sources.csv"):
        key = (row["arch"], row["mode"], int(row["step"]))
        check(key not in sources and row["phase"] == key[1] and row["stage"] == "recheck"
              and row.pop("reused") == str(int(key[1] not in arms))
              and weights[key] == row["checkpoint_sha256"], "recheck source mismatch")
        sources[key] = row
    check(set(sources) == set(weights) == set(cells.values()), "missing recheck endpoint")
    provenance = dict(directory=str(folder), summary=sha, choice=str(path), choice_sha256=report["choice"],
                      selection_summary=digest(path.parent/"summary.json"), outputs=report["outputs"])
    return receipt, cells, sources, provenance


def cost_rows(study, branches, receipt, sources, ledger, parents):
    """Use accepted training receipts and small update logs. Do not load any weights."""
    decisions = {(r["arch"],r["mode"]):r["step"] for r in receipt["decisions"]}
    names = {f"DScale{study}-{m}-{a}" for a in NETS for m in STUDIES[study][2]}
    costs = []
    for label in sorted(names):
        _,m,a = label.split("-")
        branch = branches[label]
        s, evidence = branch["summary"], branch["evidence"]
        parent = evidence["prefix"]
        fr.stable(parents, a, tuple(parent[k] for k in ("checkpoint","opt","scheduler","stream")))
        original = sources[a,sc.BASE,384]
        check(s["arch"] == a and s["lr"] == .0001 and s["schedule"] == "constant"
              and s["steps"] == s["nonzero_lr"] == 288 and s["full_steps"] == 672
              and parent["step"] == 384 and parent["parent"] == original["parent"]
              and parent["checkpoint"] == original["checkpoint_sha256"]
              and parent["weights"] == original["weights"], "parent state or schedule")
        for (net,arm,t),src in sources.items():
            if (net,arm) == (a,m):
                point = evidence["checkpoints"][str(t)]
                check(point["candidate"] and point["run"] == src["parent"]
                      and point["file"] == src["checkpoint_sha256"] and point["model"] == src["weights"],
                      "mismatched snapshot")
        costs.extend(scale_account.group(label, branch, decisions[a,m]))
    check(table(ledger) == [{k:"" if v is None else str(v) for k,v in r.items()} for r in costs],
          "ledger differs from accepted training or choices")
    fields = ("label", "arch", "step", "selected", "nonzero_lr", "events", "questions",
              "objects", "images", "refs", "qids", "semantic", "prompts", "visual_inputs",
              "query_tokens", "ref_tokens", "packed", "padded", "suffix_step_s", "suffix_gpu_s")
    return [{k:r[k] for k in fields} for r in costs]


def check_metrics(path, keys, data, state):
    references = index(table(path), ("arch","mode","step"))
    check(set(references) == {(a,m,str(t)) for a,m,t in keys}, "endpoint coverage drift")
    for a,m,t in keys:
        ref = references[a,m,str(t)]
        check(ref["cohort"] == PANEL and ref["route"] == "all" and int(ref["n"]) == len(state),
              "endpoint cohort drift")
        values = data[a,m,t]
        for field,subset in METRICS:
            if subset == "all":
                check(math.isclose(float(ref[field]), float(values[field].mean()), rel_tol=0, abs_tol=1e-12),
                      "endpoint mean drift")
            else:
                mask = state == subset
                check(int(ref[subset]) == mask.sum() and int(ref[subset+"_"+field]) == values[field][mask].sum(),
                      "endpoint count drift")


def observations(d, config, rows, locks):
    """Verify every ordered triple against the same manifest and its visual inputs."""
    items = []
    with gzip.open(d/"layouts.jsonl.gz", "rt") as layouts, (d/"pred.jsonl").open() as preds:
        for i,row in enumerate(rows):
            layout = json.loads(next(layouts), object_pairs_hook=unique_keys)
            triple = [json.loads(next(preds), object_pairs_hook=unique_keys) for _ in fp.SINGLES]
            items.append(fr.triplet(d, config, row, PANEL, i, i, layout, triple))
            fr.stable(locks, i, fr.sha([layout["slots"], layout["positions"]]))
        check(not layouts.readline() and not preds.readline(), "trailing rows")
    return {k:np.array([item[k] for item in items],float) for k in items[0]}


def endpoint(key, source, path, probe, rows, locks):
    d = ROOT/"runs"/source["run"]
    expected = probe.plan("recheck", *key)
    check(d.parent == ROOT/"runs" and d.resolve() == d and expected["label"] == source["label"]
          and digest(d/"config.json") == source["config"]
          and digest(d/"evidence.json") == source["evidence"], "run or config drift")
    c = read(d/"config.json")
    check(all(c[k] == v for k,v in expected.items()) and c["panels"] == [PANEL]
          and c["manifests"] == {str(ROOT/"manifests"/(PANEL+".jsonl")):fp.LOCK[PANEL]}
          and c["fit_choice"] == str(path) and c["fit_choice_sha256"] == digest(path)
          and c["source_hash"] == source["source_hash"] and c["init_sha256"] == source["checkpoint_sha256"]
          and Path(c["init"]).parent.name == source["parent"], "evaluation scope or checkpoint")
    cfg, files = fr.receipt(d, "eval")
    result = read(d/"result.json")
    check(c == cfg and result["weights"] == source["weights"] and result["checkpoint"] == key[2]
          and result["counts"] == {PANEL:len(rows)} and result["predictions"] == 3*len(rows),
          "evaluation identity")
    fr.stable(locks, "environment", c["env_hash"])
    values = observations(d, c, rows, locks)
    check(math.isclose(float(values["ce"].mean()), result["panel_ce"][PANEL], abs_tol=2e-6),
          "endpoint CE drift")
    trace = dict(source, pred_sha256=files["pred.jsonl"]["sha256"],
                 layouts_sha256=files["layouts.jsonl.gz"]["sha256"], process_s=read(d/"exit.json")["seconds"])
    return values, trace


def compare(data, cells, state, weights):
    """A single product draw applies to every network, arm, and replay."""
    check(set(data) == set(cells.values()), "physical endpoint coverage")
    primary, exploratory, errors = [], [], []
    for field,subset in METRICS:
        mask = state == subset if subset != "all" else np.ones(len(state), bool)
        w = weights[:,mask]
        check(mask.any() and np.all(w.sum(1)>0), "empty resample")
        w = w/w.sum(1,keepdims=True)
        for policy in POLICIES:
            for arm in ARMS:
                sides = {a:tuple(data[cells[a,m,policy]][field][mask] for m in ("replay",arm)) for a in NETS}
                sides["interaction"] = tuple(right-left for left,right in sides.values())
                for a,(left,right) in sides.items():
                    delta = right-left
                    estimate = float(delta.mean())
                    bootstrap = w@delta
                    lo,hi = fc.ci(bootstrap)
                    binary = a in NETS and field != "ce"
                    row = dict(arch=a, contrast=arm+"_minus_replay", policy=policy, metric=field,
                               subset=subset, n=len(delta), before=float(left.mean()), after=float(right.mean()),
                               delta=estimate, lo=lo, hi=hi, draws=len(w),
                               before_count=int(left.sum()) if binary else None,
                               after_count=int(right.sum()) if binary else None,
                               up=int((delta>0).sum()) if binary else None,
                               down=int((delta<0).sum()) if binary else None)
                    for net in NETS:
                        for mode,name in (("replay","control"), (arm,"arm")):
                            row[net+"_"+name+"_step"] = cells[net,mode,policy][2] if a in (net,"interaction") else None
                    if a in NETS and field == "ce" and policy == "576":
                        primary.append(row)
                        errors.append(bootstrap-estimate)
                    else:
                        exploratory.append(row)
    check(len(primary) == 20 and len(exploratory) == 520 and np.isfinite(errors).all(), "comparison family")
    width = float(np.quantile(np.max(np.abs(errors), axis=0), .95))
    for r in primary:
        r.update(sim_lo=r["delta"]-width, sim_hi=r["delta"]+width)
    return primary, exploratory, width


def crosscheck(rows, originals):
    """Check each matching upstream contrast, including interactions and signed changes."""
    expected = index(rows, KEY)
    actual = index([r for r in originals if tuple(r[k] for k in KEY) in expected], KEY)
    check(expected.keys() == actual.keys(), "missing upstream result")
    for key,row in expected.items():
        ref = actual[key]
        for k in ("before","after","delta","lo","hi"):
            check(math.isclose(row[k], float(ref[k]), rel_tol=0, abs_tol=1e-12), f"{key} {k} drift")
        for k in ("n","draws","up","down"):
            check(ref[k] == ("" if row[k] is None else str(row[k])), f"{key} {k} drift")


def run(inputs, out):
    started = time.monotonic()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and out.parent == ROOT/"scores"
          and out.resolve() == out and not out.exists(), "CPU only, fresh scores directory required")
    disk()
    check(PLAN.resolve() == PLAN and digest(PLAN) == PLAN_SHA and sc.NETS == NETS
          and sc.MODES+vc.ARMS+ac.ARMS == ("replay",)+ARMS, "preregistration drift")
    cells, sources, paths, meta = {}, {}, {}, {}
    costs, parents, endpoints = [], {}, {}
    control = None
    for study, (_, probe, arms) in STUDIES.items():
        folder, sha = inputs[study]
        receipt, mapping, refs, origin = bundle(study, folder, sha, control)
        path = Path(origin["choice"])
        if study == 3:
            control = path
            paths[sc.BASE] = (Path(receipt["a6"])/"choices.json", fp)
        paths.update({m:(path, probe) for m in arms})
        for target, additions in ((cells,mapping), (sources,refs)):
            for key,value in additions.items():
                fr.stable(target, key, value)
        ledger = EXP/"results"/f"scale{study}_ledger.csv"
        costs.extend(cost_rows(study, read(folder/"branches.json"), receipt, refs, ledger, parents))
        meta[study] = dict(origin, ledger=str(ledger), ledger_sha256=digest(ledger))
        endpoints[study] = set(refs)
    check(len(sources) == len({s["run"] for s in sources.values()}), "non-unique endpoint runs")
    rows,w = sc.cohort("recheck")
    state,_ = scale_ranking.panel(rows)
    data, locks, traces = {}, {}, []
    for key,source in sources.items():
        data[key],trace = endpoint(key, source, *paths[key[1]], rows, locks)
        traces.append(trace)
    primary, exploratory, width = compare(data, cells, state, w)
    for study, keys in endpoints.items():
        folder = inputs[study][0]
        check_metrics(folder/"metrics.csv", keys, data, state)
        wanted = {m+"_minus_replay" for m in STUDIES[study][2]}
        crosscheck([r for r in primary+exploratory if r["contrast"] in wanted], table(folder/"comparisons.csv"))
    out.mkdir()
    for name,items in (("primary",primary), ("exploratory",exploratory), ("cost",costs), ("sources",traces)):
        fc.save(out, name, items)
    modules = dict(sc.modules(), **{k:digest(Path(__file__).with_name(k+".py")) for k in
                   ("axis_choice","view_choice","expansion_contrast","scale_account","scale_ranking")})
    new(out/"summary.json", dict(study="DScale11", at=stamp(), command=sys.argv, inputs=meta,
        plan=str(PLAN), plan_sha256=PLAN_SHA, modules=modules, python=sys.version, numpy=np.__version__,
        dataset=REAL, model=REVISION, panel=PANEL, manifest_sha256=fp.LOCK[PANEL], products=24,
        seed=fc.SEED, draws=fc.DRAWS, physical_endpoints=len(sources), crosschecked=len(primary+exploratory),
        primary=len(primary), simultaneous_half_width=width, exploratory=len(exploratory),
        reused_training_suffix_gpu_h=sum(r["suffix_gpu_s"] or 0 for r in costs)/3600,
        reused_recheck_gpu_h=sum(r["process_s"] for r in traces)/3600, added_gpu_h=0,
        elapsed_s=time.monotonic()-started, outputs={f.name:digest(f) for f in out.iterdir()}))
    print(out, digest(out/"summary.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scale","view","axis"):
        parser.add_argument("--"+name, required=True, nargs=2, metavar=("RECHECK_DIR","SHA256"))
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    run({s:(Path(d),sha) for s,(d,sha) in zip(STUDIES,(a.scale,a.view,a.axis),strict=True)}, a.out)


if __name__ == "__main__":
    main()
