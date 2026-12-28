"""Post-hoc DScale4 contrasts. Only the 12 fixed recheck predictions are rescored."""
import argparse
import csv
import hashlib
from itertools import product
import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np

from . import fit_choice as fc, fit_probe as fp, fit_read as fr
from .locks import REAL, REVISION, ROOT, digest, disk
from .records import EXP, new, read, stamp
from .score_io import check, read_jsonl

PARENT = ROOT/"scores/dscale4-recheck-20261228T125830Z-gpu41-cf842ae2-31bf-4360-b1da-82b28f2f2fb2"
SHA = "848c336db5d888060a9dc81b393c6bdf91ae7e0b2a42599c29114b16e5590e81"
PANEL = "a6_recheck"
NETS, ARMS, STEPS = ("m512", "t320"), ("replay", "route_plus", "route_minus"), (576, 672)
CELLS = tuple(product(NETS, ARMS, STEPS))
ROTATIONS = (*ARMS[1:], "route_mean")
VISIBLE = ("singles", "joint_strict", "type_strict", "loc_strict", "strict_gap", "miss", "attr_error", "tie_win")
MODULES = ("fit_choice", "fit_probe", "fit_read", "score_io")


def endpoints(table):
    cells = {}
    for r in table:
        k = r["arch"], r["mode"], int(r["step"])
        if k in CELLS:
            check(k not in cells, "duplicate endpoint")
            cells[k] = r
    check(set(cells) == set(CELLS), "missing endpoint")
    return cells


def scores(key, src, baseline, rows):
    a, m, t = key
    study = "DScale3" if m == "replay" else "DScale4"
    d = ROOT/"runs"/src["run"]
    check(src["label"] == f"{study}-recheck-{m}-{a}-{t}" and src["stage"] == "recheck"
          and d.parent == ROOT/"runs" and d.resolve() == d and digest(d/"evidence.json") == src["evidence"]
          and digest(d/"config.json") == src["config"], "endpoint identity")
    c = read(d/"config.json")
    check(c["label"] == src["label"] and c["arch"] == a and c["fit_step"] == t
          and c["init_sha256"] == src["checkpoint_sha256"] and c["panels"] == [PANEL]
          and c["manifests"] == {str(ROOT/"manifests"/(PANEL+".jsonl")):fp.LOCK[PANEL]}
          and c["model_revision"] == REVISION and c["dataset_revision"] == REAL, "checkpoint or cohort")
    files, obs = [], []
    answers = list(read_jsonl(d/"pred.jsonl", files))
    check(len(answers) == 3*len(rows) and files[0]["sha256"] ==
          read(d/"evidence.json")["pred.jsonl"]["sha256"], "prediction evidence")
    for i, row in enumerate(rows):
        triple = answers[3*i:3*i+3]
        for f, p in zip(fp.SINGLES, triple, strict=True):
            q = row["questions"][f]
            check(p["field"] == f and p["question_id"] == q["question_id"] and p["panel"] == PANEL
                  and p["index"] == p["layout_id"] == i and p["run_id"] == d.name
                  and (p["route"], p["adapter"], p["kq"], p["kr"], p["kextra"]) ==
                  (fp.ROUTES[i%3], c["adapter"], 64, [16], 0)
                  and all(p[k] == row[k] for k in ("group_id","object_id","view_id","support_view_ids"))
                  and p["prompt_sha256"] == hashlib.sha256(q["prompt"].encode()).hexdigest(), "alignment")
        obs.append(fr.observation(row, triple))
    z = {k:np.array([o[k] for o in obs], float) for k in obs[0]}
    line = dict(arch=a, mode=m, step=t, **fc.line(rows, z, PANEL, "all"))
    check({k:str(v) for k,v in line.items()} == baseline and not z["invalid"].any(), "metrics drift")
    return z, dict(src, predictions=files[0])


def decompose(z, visible):
    """Exact accounting on visible items. Give missed alarms priority over attribute errors."""
    joint, alarm, hit = z["joint_strict"], z["vis_alarm"], z["singles"]*visible
    miss = joint*(1-alarm)
    error = joint*alarm*(1-hit)
    tie = (1-joint)*hit
    check(np.array_equal(hit, joint-miss-error+tie), "singles decomposition")
    return dict(z, strict_gap=hit-joint, miss=miss, attr_error=error, tie_win=tie)


def contrasts(values):
    """Keep one column per item, one row per step through all nested contrasts."""
    arms = {}
    for a in NETS:
        x = {m:np.stack([values[a,m,t] for t in STEPS]) for m in ARMS}
        x["route_mean"] = (x["route_plus"]+x["route_minus"])/2
        for m in ROTATIONS:
            x[m+"_minus_replay"] = x[m]-x["replay"]
        x["forward_minus_reverse"] = x["route_plus"]-x["route_minus"]
        arms[a] = x
        for m,v in x.items():
            yield a,m,v
    for m,v in arms["t320"].items():
        yield "interaction",m,v-arms["m512"][m]


def estimate(v, w, binary):
    early, late = v
    change = late-early
    out = {}
    for label, vec in (("step576", early), ("step672", late), ("change", change)):
        lo,hi = fc.ci(w@vec)
        out.update({label:float(vec.mean()), label+"_lo":lo, label+"_hi":hi})
    return dict(out, up=int((change>0).sum()) if binary else None,
                down=int((change<0).sum()) if binary else None)


def analyze(data, rows, reference):
    states = np.array([r["visibility"] for r in rows])
    weights = fc.product_matrix([r["category"] for r in rows])
    out, matched = [], 0
    for subset in ("visible", "normal", "invisible"):
        mask = states == subset
        w = weights[:,mask]
        w = w/w.sum(axis=1,keepdims=True)
        for field in (("vis_alarm", *VISIBLE) if subset == "visible" else ("vis_alarm",)):
            values = {k:z[field][mask] for k,z in data.items()}
            for a,m,v in contrasts(values):
                result = estimate(v,w,a in NETS and m in ARMS)
                out.append(dict(subset=subset, metric=field, arch=a, contrast=m, n=v.shape[1], **result))
                if m.endswith("_minus_replay") and field in ("vis_alarm", "singles", "joint_strict"):
                    for t in STEPS:
                        old = reference[a,m,str(t),field,subset]
                        check(all(abs(result[f"step{t}"+suffix]-float(old[k])) < 1e-12 for suffix,k in
                                  (("", "delta"), ("_lo", "lo"), ("_hi", "hi"))), "parent contrast")
                        matched += 1
    check(matched == 90, "comparison coverage")
    return out, matched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    d = parser.parse_args().out
    start = stamp()
    check(d.parent == ROOT/"scores" and d.resolve() == d and not d.exists()
          and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "fresh CPU score directory required")
    disk()
    check(PARENT.resolve() == PARENT and digest(PARENT/"summary.json") == SHA, "parent summary")
    parent = read(PARENT/"summary.json")
    modules = {k:digest(EXP/"lt"/(k+".py")) for k in (*MODULES, "rotation_time")}
    check(parent["stage"] == "recheck" and all(modules[k] == parent["modules"][k] for k in MODULES)
          and (parent["seed"], parent["draws"]) == (fc.SEED, fc.DRAWS), "scorer or bootstrap drift")

    def table(name):
        path = PARENT/(name+".csv")
        check(path.resolve() == path and digest(path) == parent["outputs"][path.name], "parent "+name)
        with path.open() as stream:
            yield from csv.DictReader(stream)

    sources, metrics = endpoints(table("sources")), endpoints(table("metrics"))
    check(len({r["run"] for r in sources.values()}) == len(CELLS), "reused prediction")
    comparisons = {m+"_minus_replay" for m in ROTATIONS}
    reference = {(r["arch"],r["contrast"],r["policy"],r["metric"],r["subset"]):r
                 for r in table("comparisons") if r["policy"] in ("576","672") and r["contrast"] in comparisons}
    rows,h = fr.manifest(PANEL)
    check(h == fp.LOCK[PANEL] and len(rows) == 576 and len({r["category"] for r in rows}) == 24
          and len({r["object_id"] for r in rows}) == 576, "recheck panel")
    visible = np.array([r["visibility"] == "visible" for r in rows])
    data, traces = {}, []
    for key in CELLS:
        z, trace = scores(key, sources[key], metrics[key], rows)
        data[key] = decompose(z, visible)
        traces.append(trace)
    result, matched = analyze(data, rows, reference)
    d.mkdir()
    fc.save(d, "rotation_time", result)
    new(d/"summary.json", dict(parent=str(PARENT), parent_sha256=SHA, stage="post-hoc score-only",
        host=socket.gethostname(), cpu=sorted(os.sched_getaffinity(0)), gpu_hours=0, start=start, end=stamp(),
        command=sys.orig_argv, python=sys.version, numpy=np.__version__, modules=modules,
        base=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
        panel=PANEL, panel_sha256=h, model=REVISION, dataset=REAL, sources=traces, matched=matched,
        seed=fc.SEED, draws=fc.DRAWS, outputs={"rotation_time.csv":digest(d/"rotation_time.csv")}))
    print(d, digest(d/"summary.json"))


if __name__ == "__main__":
    main()
