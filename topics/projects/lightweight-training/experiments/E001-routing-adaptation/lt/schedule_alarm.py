"""A8b. Score accepted 384-step A8 endpoints on the recheck panel only."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import fit_choice as fc, fit_probe as fp, fit_read as fr, fit_recall as recall
from . import rate_grid as rg, rate_probe as rp, schedule_choice as sc
from .locks import ROOT, digest
from .records import REGISTER, new, read
from .score_io import check

END = {(a,m): sc.resolve(a,m,384) for a in sc.NETS for m in sc.SCHEDULES}
PROTOCOL = Path(__file__).resolve().parents[1]/"records/SCHEDULE-ALARM.md"
PROTOCOL_SHA = "1bee6943ea10fc208dc09e88b6b851039adc5d312fd4498bd0b349737d0f2329"
PANEL = fp.HOLD["recheck"]


def estimate(y, data, w):
    """A6e recalculates each descriptive slice per draw. Also separate invisible negatives."""
    points, stats = recall.estimate(y, data, w)
    score = data["vis_score"]
    visible, invisible = y=="visible", y=="invisible"
    auc = recall.auc(score, visible, invisible, w)
    keep = visible | invisible
    check(np.isclose(auc[0], fc.auroc(visible[keep], score[keep])), "invisible AUROC")
    stats["rank",None,"invisible_auroc"] = auc, None
    lo, hi, draws = recall.interval(auc)
    for row in points:
        row.update(invisible_auroc=auc[0], invisible_auroc_lo=lo, invisible_auroc_hi=hi,
                   invisible_auroc_draws=draws)
    return points, stats


def contrasts(stats):
    for a in sc.NETS:
        for after,before in sc.PAIRS:
            for key,(left,x) in stats[a,before].items():
                mode, pct, field = key
                right,z = stats[a,after][key]
                delta = right-left
                lo, hi, draws = recall.interval(delta)
                up = down = None
                if x is not None:
                    up, down = int((z>x).sum()), int((z<x).sum())
                    check(np.isclose((up-down)/len(x), delta[0]), "unpaired outcomes")
                primary = ((after,before) == ("tail_cosine","constant") and mode=="interpolated"
                           and pct==10 and field in ("recall","invisible_fpr"))
                yield dict(arch=a, step=384, contrast=after+"_minus_"+before, primary=int(primary),
                           mode=mode, target_pct=pct, metric=field, before=left[0], after=right[0],
                           delta=delta[0], lo=lo, hi=hi, draws=draws, up=up, down=down)


def source_map(path, keys, a6, c):
    """Bind physical run IDs to A8, including A6's historical constant trajectory."""
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in ("reused", "step"):
            row[field] = int(row[field])
    sources = {(row["arch"],row["mode"],row["step"]):row for row in rows}
    check(set(sources)==set(keys) and len(keys)==len(rows)==len({r["run"] for r in rows}),
          "source coverage")
    stage = "recheck"
    for k,row in sources.items():
        old = sc.reuse(k,stage,a6)
        label = (fp.plan(stage,*rg.old_key(k[0],k[2])) if old else rp.plan(stage,*k))["label"]
        check(row["label"]==label and row["reused"]==int(old) and row["stage"]==stage and
              all(r and Path(r).name==r and r!=".." for r in (row["run"],row["parent"])),
              "source identity")
        check((a6 if old else c)["evaluations"][label]==row["checkpoint_sha256"], "choice weight")
    check(c["selected_weights"]==[[*k,sources[k]["checkpoint_sha256"]] for k in keys], "checkpoint drift")
    return sources


def accepted(a6dir, choice, recheck):
    """Validate frozen receipts only. Never open select tables, manifests or predictions."""
    paths = (a6dir/"choices.json", a6dir/"summary.json", choice, choice.parent/"summary.json", recheck)
    check(choice.name=="schedule_choices.json" and recheck.name=="summary.json" and
          all(f.parent.parent==ROOT/"scores" and f.resolve()==f for f in paths), "canonical score paths")
    inputs = {str(f):digest(f) for f in paths}
    a6, prior, c, selection, report = map(read,paths)
    a6hash = inputs[str(paths[0])]
    check(prior["stage"]=="select" and prior["version"]==a6["version"]==fp.VERSION and
          prior["outputs"]["choices.json"]==a6hash and a6["select"]==fp.LOCK["a6_select"] and
          a6["recheck"]==fp.LOCK[PANEL], "A6 receipt")
    check(selection["stage"]=="select" and report["stage"]=="recheck" and
          selection["version"]==report["version"]==c["version"]==rp.VERSION and
          selection["a6"]==report["a6"]==c["a6_choices"]==a6hash and
          selection["outputs"][choice.name]==inputs[str(choice)]==report["choice"] and
          c["preregistration"]==rp.SCHEDULE_SHA and c["panels"]==fp.LOCK and
          (report["seed"], report["draws"])==(fc.SEED,fc.DRAWS) and
          set(report["outputs"])=={"comparisons.csv","metrics.csv","sources.csv"}, "A8 receipt")
    for name,h in report["outputs"].items():
        path = recheck.parent/name
        check(path.resolve()==path and digest(path)==h, "changed "+name)
        inputs[str(path)] = h
    keys = sorted(set(sc.endpoints(c["decisions"]).values()))
    check(keys==list(map(tuple,c["required"])) and set(END.values())<=set(keys), "incomplete A8 recheck")
    return source_map(recheck.parent/"sources.csv",keys,a6,c), inputs


def panel():
    rows,h = fr.manifest(PANEL)
    y = np.array([r["visibility"] for r in rows])
    p = [r["category"] for r in rows]
    check(h==fp.LOCK[PANEL] and len({r["group_id"] for r in rows})==len(rows)==fp.SIZE and
          Counter(y)==dict(visible=288,normal=144,invisible=144) and len(set(p))==24, "panel coverage")
    return y, recall.product_counts(p)


def endpoints(sources, a6dir, choice):
    # Historical constant endpoints establish A6's input lock for every query first.
    locks = {}
    for cell,k in sorted(END.items(), key=lambda item: not sources[item[1]]["reused"]):
        row = sources[k]
        d = ROOT/"runs"/row["run"]
        cfg = read(d/"config.json")
        check(d.resolve()==d and cfg["fit_stage"]=="recheck" and cfg["panels"]==[PANEL] and
              cfg["manifests"]==rp.expected("recheck") and cfg["label"]==row["label"] and
              digest(d/"config.json")==row["config"], "recheck config")
        if row["reused"]:
            arrays,meta = fr.parse(d,"recheck",*rg.old_key(k[0],k[2]),locks,a6dir/"choices.json")
        else:
            arrays,meta = rg.new_run(d,"recheck",*k,locks,choice)
        check(dict(meta,mode=k[1],reused=row["reused"])==row, "unmatched A8 source")
        print(row["label"],row["run"],"verified",flush=True)
        yield cell, arrays[PANEL]


def check_raw(path, effects):
    """Raw paired changes must reproduce A8's accepted fixed-endpoint comparisons."""
    fields = {"normal":"normal_fpr", "visible":"recall", "invisible":"invisible_fpr"}
    raw = {(r["arch"],r["contrast"],r["metric"]):r for r in effects if r["mode"]=="raw"}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["policy"]=="end" and row["arch"] in sc.NETS and row["metric"]=="vis_alarm":
                key = row["arch"],row["contrast"],fields[row["subset"]]
                result = raw.pop(key)
                check(all(np.isclose(float(row[f]), result[f], rtol=0, atol=1e-12) for f in
                          ("before","after","delta","lo","hi","draws","up","down")), "raw A8 mismatch")
    check(len(raw)==len(sc.NETS)*len(sc.PAIRS) and all(k[2]=="triplet" for k in raw),
          "incomplete A8 raw comparisons")


def costs(sources):
    """Each direct eval or training owner once. Refer to parent IDs for shared prefixes."""
    runs = {row[field]:action for row in sources for field,action in (("run","eval"),("parent","train"))}
    for run,action in sorted(runs.items()):
        d = ROOT/"runs"/run
        path = REGISTER/(run+".json")
        rec = read(path)
        _,evidence = fr.receipt(d,action)
        check(rec["run_id"]==run and rec["action"]==action and rec["status"]=="passed" and
              rec["gpu_hours"]==read(d/"exit.json")["gpu_hours"], "cost receipt")
        yield dict(run=run, action=action, label=rec["label"], parents=" ".join(rec["parent_run_ids"]),
                   gpu_hours=rec["gpu_hours"], artifact_uri=str(d), registration=str(path),
                   registration_sha256=digest(path), evidence_sha256=digest(d/"evidence.json"),
                   exit_sha256=evidence["exit.json"]["sha256"], result_sha256=evidence["result.json"]["sha256"],
                   data_sha256=evidence["pred.jsonl" if action=="eval" else "inputs.jsonl.gz"]["sha256"],
                   layout_sha256=evidence["layouts.jsonl.gz"]["sha256"] if action=="eval" else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--a6","--choice","--recheck","--out"):
        parser.add_argument(flag,type=Path,required=True)
    args = parser.parse_args()
    start, cpu = time.monotonic(), time.process_time()
    d = args.out
    check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists() and not d.is_symlink(),
          "fresh scores directory")
    check(digest(PROTOCOL)==PROTOCOL_SHA and os.environ.get("CUDA_VISIBLE_DEVICES")=="", "protocol or CPU")
    rev,inputs = accepted(args.a6,args.choice,args.recheck)
    y,w = panel()
    points,stats = [],{}
    for cell,data in endpoints(rev,args.a6,args.choice):
        rows,stats[cell] = estimate(y,data,w)
        points.extend(dict(arch=cell[0],schedule=cell[1],step=384,**row) for row in rows)
    effects = list(contrasts(stats))
    check_raw(args.recheck.parent/"comparisons.csv",effects)
    primary = [row for row in effects if row["primary"]]
    check(len(primary)==4 and stats.keys()==END.keys(), "incomplete comparisons")
    sources = [dict(rev[k],schedule=cell[1]) for cell,k in END.items()]
    tables = dict(points=points,effects=effects,sources=sources,costs=list(costs(sources)))
    d.mkdir()
    for name,rows in tables.items():
        fc.save(d,name,rows)
    new(d/"summary.json", dict(stage="A8b", version="schedule-alarm-v1", protocol=PROTOCOL_SHA,
        command=[sys.executable,"-B","-m","lt.schedule_alarm",*sys.argv[1:]], python=sys.version,
        numpy=np.__version__, panel=fp.LOCK[PANEL], preregistration=rp.SCHEDULE_SHA, inputs=inputs,
        products=24, seed=fc.SEED, draws=fc.DRAWS, targets_pct=recall.TARGETS, primary=primary,
        primary_panel=PANEL, margin0="Yes minus No logit > 0", raw="full vocabulary Yes",
        gpu_hours=0, cost_scope="direct historical runs only, shared prefixes not summed",
        elapsed=time.monotonic()-start, cpu_seconds=time.process_time()-cpu, cpus=sorted(os.sched_getaffinity(0)),
        modules={m:digest(Path(__file__).with_name(m+".py")) for m in
                 ("fit_probe","fit_read","fit_choice","fit_recall","rate_probe","rate_grid",
                  "schedule_choice","schedule_alarm","score_io","records","locks")},
        outputs={p.name:digest(p) for p in sorted(d.glob("*.csv"))}))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
