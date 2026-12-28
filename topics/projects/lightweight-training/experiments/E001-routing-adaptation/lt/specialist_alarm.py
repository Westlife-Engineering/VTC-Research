"""A13b. Compare K16 specialist recall at equal normal FPR on the accepted A13 recheck."""
import argparse
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import fit_choice as fc, schedule_alarm as sa, specialist_choice as sc
from .locks import ROOT, digest
from .records import new
from .score_io import check

PROTOCOL = Path(__file__).resolve().parents[1]/"records/SPECIALIST-ALARM.md"
PROTOCOL_SHA = "6a74f2ec63234c70aaf89c18016c3faf598ad6098ba4744b0aa41628c171e2f0"
SUBSET = {"recall":"visible", "normal_fpr":"normal", "invisible_fpr":"invisible"}
TABLES = {"comparisons.csv", "metrics.csv", "points.csv", "sources.csv"}


def accepted(choice, recheck):
    """Use A13 receipts to bind the deduplicated recheck runs. No selection predictions."""
    check(recheck.name == "summary.json" and recheck.parent.parent == ROOT/"scores"
          and recheck.resolve() == recheck, "recheck path")
    c = sc.audit_receipt(choice)
    report = sc.read(recheck)
    inputs = {str(p):digest(p) for p in (choice, choice.parent/"summary.json", recheck)}
    check(report["stage"] == "recheck" and report["choice"] == inputs[str(choice)]
          and report["version"] == c["version"] and report["modules"] == sc.modules()
          and all(report[f] == c[f] for f in ("training","training_grid","preregistration"))
          and report["panel"] == c["panels"][sa.PANEL] == sa.fp.LOCK[sa.PANEL]
          and (report["seed"],report["draws"]) == (fc.SEED,fc.DRAWS)
          and set(report["outputs"]) == TABLES, "A13 recheck receipt")
    for name,h in report["outputs"].items():
        path = recheck.parent/name
        check(path.resolve() == path and digest(path) == h, "changed "+name)
        inputs[str(path)] = h
    with (recheck.parent/"sources.csv").open() as stream:
        sources = list(csv.DictReader(stream))
    keys = sorted(set(sc.endpoints(c["decisions"]).values()))
    check(keys == list(map(tuple,c["required"])) and len(keys) == len(sources) ==
          len({s["run"] for s in sources}), "recheck coverage")
    for k,s in zip(keys,sources,strict=True):
        label = sc.sp.plan("recheck",*k)["label"]
        check(tuple(map(str,k)) == sc.key(s) and s["stage"] == "recheck" and s["label"] == label
              and s["checkpoint_sha256"] == c["evaluations"][label]
              and s["run"] and Path(s["run"]).name == s["run"] and s["run"] != "..",
              "recheck source")
    return c["decisions"], dict(zip(keys,sources)), inputs


def evaluate(choice, sources, y, w):
    """A13 checks layouts across weights and architectures through one shared lock map."""
    parents = sc.st.accepted(sc.st.TRAIN_DIR)
    locks, points, stats = {}, [], {}
    for k,s in sources.items():
        d = ROOT/"runs"/s["run"]
        check(d.resolve() == d and digest(d/"config.json") == s["config"], "recheck config")
        arrays,meta = sc.run(d,k,locks,{},parents[k],choice)
        check(set(arrays) == {sa.PANEL} and all(str(v) == s[f] for f,v in meta.items())
              and s["prediction_sha256"] == digest(d/"pred.jsonl") and int(s["predictions"]) == 3*len(y),
              "recheck evidence")
        rows,estimates = sa.estimate(y,arrays[sa.PANEL],w)
        points.extend(dict(**sc.header(k),operation=row["mode"],
                           **{f:v for f,v in row.items() if f != "mode"}) for row in rows)
        # Feed A13's paired comparisons the same subset and numeric indicators as vis_alarm.
        stats[k] = {(SUBSET[metric],(operation,pct,metric)):
                    (values,None if bits is None else bits.astype(float))
                    for (operation,pct,metric),(values,bits) in estimates.items() if metric in SUBSET}
        print(s["label"],s["run"],"verified",flush=True)
    return points, stats


def contrasts(stats, y, decisions):
    for row in sc.comparisons(stats,y,decisions):
        operation,pct,metric = row["metric"]
        primary = (operation == "interpolated" and pct == 10 and metric == "recall"
                   and row["policy"] == "chosen" and row["arch"] in sc.sp.ARCHES
                   and row["contrast"] == "change_in_wide_minus_div")
        yield dict(row,operation=operation,target_pct=pct,metric=metric,primary=int(primary))


def check_raw(path, effects):
    """Recover A13's native answers including directional transitions and paired intervals."""
    def key(row):
        return row["arch"],row["policy"],row["contrast"],row["subset"]
    raw = {key(r):r for r in effects if r["operation"] == "raw"}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["metric"] != "vis_alarm" or row["subset"] not in SUBSET.values():
                continue
            check(key(row) in raw, "unexpected A13 comparison")
            r = raw.pop(key(row))
            check(all(row[f] == "" if r[f] is None else np.isclose(float(row[f]),r[f],rtol=0,atol=1e-12)
                      for f in ("n","before","after","delta","lo","hi","draws","up","down")),
                  "A13 native answer mismatch")
    check(not raw, "missing A13 comparisons")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--choice","--recheck","--out"):
        parser.add_argument(flag,type=Path,required=True)
    args = parser.parse_args()
    start,cpu = time.monotonic(),time.process_time()
    d = args.out
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and digest(PROTOCOL) == PROTOCOL_SHA,
          "CPU or protocol")
    check(d.parent == ROOT/"scores" and d.resolve() == d and not d.exists() and not d.is_symlink(),
          "fresh scores directory")
    decisions,sources,inputs = accepted(args.choice,args.recheck)
    y,w = sa.panel()
    points,stats = evaluate(args.choice,sources,y,w)
    effects = list(contrasts(stats,y,decisions))
    check_raw(args.recheck.parent/"comparisons.csv",effects)
    primary = [r for r in effects if r["primary"]]
    check(len(primary) == len(sc.sp.ARCHES) and {r["arch"] for r in primary} == set(sc.sp.ARCHES),
          "primary coverage")
    d.mkdir()
    fc.save(d,"points",points)
    fc.save(d,"effects",effects)
    fc.save(d,"sources",list(sources.values()))
    modules = sc.modules()
    for m in ("specialist_alarm","schedule_alarm","records","locks"):
        modules[m] = digest(Path(__file__).with_name(m+".py"))
    new(d/"summary.json",dict(stage="A13b",version="specialist-alarm-v1",protocol=PROTOCOL_SHA,
        command=sys.orig_argv,python=sys.version,numpy=np.__version__,inputs=inputs,modules=modules,
        panel=sa.fp.LOCK[sa.PANEL],products=24,seed=fc.SEED,draws=fc.DRAWS,targets_pct=sa.recall.TARGETS,
        primary=primary,gpu_hours=0,elapsed=time.monotonic()-start,cpu_seconds=time.process_time()-cpu,
        cpus=sorted(os.sched_getaffinity(0)),outputs={p.name:digest(p) for p in sorted(d.glob("*.csv"))}))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
