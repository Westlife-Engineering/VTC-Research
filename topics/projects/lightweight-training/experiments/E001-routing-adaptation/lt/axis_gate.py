"""DScale7c. Post-hoc decomposition of frozen visible quadrant predictions."""
import argparse
from collections import Counter
import csv
import gzip
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np

from . import fit_choice as fc, fit_null as fn, fit_read as fr
from .axis_questions import answers
from .locks import ROOT, digest, disk
from .records import new, read
from .score_io import NONE, QUADS, check, read_jsonl, unique_keys

SOURCE = ROOT/"scores/dscale7-recheck-20261228T130418Z-gpu41-42eee420-54bc-4774-8be6-7a2d2fe020a1"
LOCK = "f999b65a0b754efcff6460a9f51b235f4a09fe14f58262262900fcfa6983e181"
PANEL = "a6_recheck"
PAIRS = [(a,t) for t in (576,672) for a in ("m512","t320")]
ARMS = ("reword","factored")
BITS = ("loc_hit","null_answer","invalid","quad_strict","lr_strict","ud_strict","both_strict")


def location(q, p, truth):
    """Collapse a permutation of the original five logits, never the training prompts."""
    ids = [q["option_ids"][a] for a in q["letters"]]
    y = q["target"]
    check(set(ids) == set(QUADS) | {NONE} and ids == p["option_order"]
          and p["target"] == y and ids[y] == truth in QUADS, "misaligned visible menu")
    gate, quad = fn.factor(ids, p["logits"], y, True)
    z = np.array([p["logits"][ids.index(k)] for k in QUADS], dtype=float)
    z -= z.max()
    out = dict(gate_ce=gate, quad_ce=quad, null_prob=-np.expm1(-gate),
               null_answer=q["option_ids"].get(p["pred"]) == NONE)
    for key,axis in (("lr",1),("ud",0)):
        correct = np.array([k.split("-")[axis] == truth.split("-")[axis] for k in QUADS])
        right = np.logaddexp.reduce(z[correct])
        wrong = np.logaddexp.reduce(z[~correct])
        out[key+"_ce"] = np.logaddexp(0., wrong-right)
        out[key+"_strict"] = right > wrong
    out["both_strict"] = out["lr_strict"] and out["ud_strict"]
    return out


def parent():
    check(digest(SOURCE/"summary.json") == LOCK, "unapproved source")
    report = read(SOURCE/"summary.json")
    check(report["stage"] == "recheck" and report["version"] == "axis-probe-v1"
          and (report["seed"],report["draws"]) == (fc.SEED,fc.DRAWS), "wrong parent")
    for name in ("fit_choice","fit_read","fit_probe","score_io","axis_questions"):
        check(digest(Path(__file__).with_name(name+".py")) == report["modules"][name], "scorer drift")

    def table(name):
        check(digest(SOURCE/name) == report["outputs"][name], "changed "+name)
        with (SOURCE/name).open() as f:
            return list(csv.DictReader(f))

    sources = {}
    for s in table("sources.csv"):
        a,t,m = s["arch"],int(s["step"]),s["mode"]
        if (a,t) in PAIRS and m in ARMS:
            check(s["label"] == f"DScale7-recheck-{m}-{a}-{t}" and s["stage"] == "recheck"
                  and s["phase"] == m and s["reused"] == "0" and (a,t,m) not in sources,
                  "unexpected or duplicate run")
            sources[a,t,m] = s
    check(set(sources) == {(a,t,m) for a,t in PAIRS for m in ARMS}
          and len({s["run"] for s in sources.values()}) == len(sources), "coverage")
    return report, sources, table("comparisons.csv")


def replay(s, report, rows, manifest, layouts):
    d = ROOT/"runs"/s["run"]
    check(d.parent == ROOT/"runs" and d.resolve() == d and digest(d/"config.json") == s["config"]
          and digest(d/"evidence.json") == s["evidence"], "source identity")
    cfg, evidence = fr.receipt(d,"eval")
    result = read(d/"result.json")
    check(cfg["label"] == s["label"] and cfg["fit_choice_sha256"] == report["choice"]
          and cfg["init_sha256"] == s["checkpoint_sha256"] and result["weights"] == s["weights"]
          and cfg["fit_step"] == result["checkpoint"] == int(s["step"])
          and cfg["manifests"] == {str(ROOT/"manifests"/(PANEL+".jsonl")):manifest}
          and result["counts"] == {PANEL:len(rows)}, "snapshot or panel mismatch")
    files, items, errors = [], [], []
    pred = read_jsonl(d/"pred.jsonl",files)
    with gzip.open(d/"layouts.jsonl.gz","rt") as stream:
        for i,(row,line) in enumerate(zip(rows,stream,strict=True)):
            layout = json.loads(line,object_pairs_hook=unique_keys)
            fr.stable(layouts,i,fr.sha([layout["slots"],layout["positions"]]))
            triple = [next(pred) for _ in range(3)]
            o = fr.triplet(d,cfg,row,PANEL,i,i,layout,triple)
            if row["visibility"] == "visible":
                part = location(row["questions"]["loc"],triple[2],row["loc"])
                errors.append(abs(o["loc_ce"]-part["gate_ce"]-part["quad_ce"]))
                items.append(dict(loc_ce=o["loc_ce"], loc_hit=o["loc_hit"],
                                  invalid=o["loc_invalid"], quad_strict=o["loc_strict"], **part))
    check(next(pred,None) is None and files[0]["sha256"] == evidence["pred.jsonl"]["sha256"]
          and len(items) == 288 and max(errors) <= fn.TOL, "coverage or CE identity")
    data = {k:np.array([x[k] for x in items],float) for k in items[0]}
    return data,dict(s,pred_sha256=files[0]["sha256"],max_error=float(max(errors)))


def paired(a, t, before, after, w):
    for metric,x in before.items():
        y = after[metric]
        diff = y-x
        lo,hi = fc.ci(w@diff)
        binary = metric in BITS
        yield dict(arch=a,step=t,metric=metric,n=len(x),reword=float(x.mean()),factored=float(y.mean()),
                   delta=float(diff.mean()),lo=lo,hi=hi,
                   up=int(sum(diff>0)) if binary else None,down=int(sum(diff<0)) if binary else None)


def transitions(a, t, before, after):
    """Separate full-vocabulary answer changes from the menu CE decomposition."""
    def partition(x):
        hit, null = (x[k].astype(bool) for k in ("loc_hit","null_answer"))
        check(not x["invalid"].any() and not (hit & null).any(), "invalid answer partition")
        return dict(hit=hit, null=null, wrong=~(hit | null))

    left, right = partition(before), partition(after)
    for x,u in left.items():
        for y,v in right.items():
            yield dict(arch=a,step=t,reword=x,factored=y,count=int((u & v).sum()))


def changes(a, early, late, w):
    """Re-use each product draw across both steps and both arms."""
    for metric in early:
        diff = late[metric]-early[metric]
        lo,hi = fc.ci(w@diff)
        yield dict(arch=a,metric=metric,delta576=float(early[metric].mean()),
                   delta672=float(late[metric].mean()),change=float(diff.mean()),lo=lo,hi=hi)


def verify(row, reference):
    if row["metric"] not in ("loc_ce","loc_hit"):
        return
    ref, = [r for r in reference if r["arch"] == row["arch"] and r["policy"] == str(row["step"])
            and r["contrast"] == "factored_minus_reword" and r["subset"] == "visible"
            and r["metric"] == row["metric"]]
    for k in ("n","before","after","delta","lo","hi","up","down"):
        v = row[{"before":"reword","after":"factored"}.get(k,k)]
        check((ref[k] == "") if v is None else abs(float(ref[k])-v) <= fn.TOL, "original "+k)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    out = parser.parse_args().out
    check(out.parent == ROOT/"scores" and out.resolve() == out and not out.exists(), "fresh output")
    disk()
    report,sources,reference = parent()
    rows,manifest = fr.manifest(PANEL)
    visible = np.array([r["visibility"] == "visible" for r in rows])
    products = [r["category"] for r in rows]
    check(len(rows) == len({r["object_id"] for r in rows}) == 576 and visible.sum() == 288
          and len(set(np.array(products)[visible])) == len(set(products)) == 24, "panel")
    truths = [answers(r) for r in rows if r["visibility"] == "visible"]
    w = fc.product_matrix(products)[:,visible]
    w /= w.sum(axis=1,keepdims=True)
    layouts, provenance, effects = {}, [], []
    deltas, moves = {}, []
    for a,t in PAIRS:
        pair = []
        for m in ARMS:
            values, record = replay(sources[a,t,m],report,rows,manifest,layouts)
            pair.append(values)
            provenance.append(record)
        moves.extend(transitions(a,t,*pair))
        deltas[a,t] = {k:pair[1][k]-x for k,x in pair[0].items()}
        for effect in paired(a,t,*pair,w):
            verify(effect,reference)
            effects.append(effect)
    out.mkdir()
    fc.save(out,"sources",provenance)
    fc.save(out,"axis_gate",effects)
    fc.save(out,"transitions",moves)
    fc.save(out,"changes",[r for a in ("m512","t320")
                          for r in changes(a,deltas[a,576],deltas[a,672],w)])
    modules = ("axis_gate","fit_choice","fit_read","fit_probe","fit_null","score_io","axis_questions")
    new(out/"summary.json",dict(study="DScale7c",stage="post-hoc",parent=str(SOURCE),sha256=LOCK,
        panel=PANEL,manifest=manifest,seed=fc.SEED,draws=fc.DRAWS,products=24,visible=len(truths),
        labels={k:Counter(t[k] for t in truths) for k in truths[0]},layouts=fr.sha(layouts),
        command=sys.orig_argv,host=socket.gethostname(),cpu=sorted(os.sched_getaffinity(0)),
        python=sys.version,numpy=np.__version__,modules={m:digest(Path(__file__).with_name(m+".py"))
        for m in modules},outputs={p.name:digest(p) for p in out.iterdir()}))
    print(out,digest(out/"summary.json"))


if __name__ == "__main__":
    main()
