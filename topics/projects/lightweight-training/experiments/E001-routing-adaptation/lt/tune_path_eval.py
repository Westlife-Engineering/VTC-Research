"""V4 paired development curves from registered, frozen B4 runs."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import tune_audit as ta
from .exposure_audit import DEV, digest, expect, read
from .records import REGISTER, ROOT, labels
from .score import bootstrap, interval
from .score_compare import auc_replicates, tie_sensitivity
from .score_io import check, FIELDS, load_predictions

FEATURES = ("v_peak", "v_delta")
PATHS = ("V2-fresh", "V2-repeat", "V3-fresh", "V3-repeat", "V3-mixed")
PAIRS = {"pool":("V3-mixed", "V3-fresh"), "fresh_order":("V3-fresh", "V2-fresh"),
         "repeat_order":("V3-repeat", "V2-repeat"), "v2_exposure":("V2-fresh", "V2-repeat"),
         "v3_exposure":("V3-fresh", "V3-repeat")}
LOCKS = {
    "tune_order_train": "43eb70a2624c4d713853d7cab340aa0eed0a51dd8cfb8cc0f2cea40c342517d3",
    "tune_prefix": "cd60bfbd2b67c27909af123b3dc387e2f12ae8bd2ef7714ac782436ea2fa3d19",
    "tune_order_quality": "9d2a217d56dab328ea237e69e0ea91c031bd29646dd75e1937eeb87989bc2509",
    "tune_order_quality_ties": "219bc1bc65d8674ba160db883b5841ffb446f38fc4b29f7c3460040a87d910ae",
}


def design(preflight=False):
    mapping = defaultdict(list)
    for feature in FEATURES:
        for tag in PATHS:
            version, mode = tag.split("-")
            for step in (48, 96, 144, 192):
                if step == 192:
                    label = f"{version}-dev-{mode}-{feature}"
                elif step == 48 and version == "V2":
                    label = f"V1-dev-{feature}"
                elif preflight:
                    continue
                else:
                    source = "fresh" if step == 48 and mode == "repeat" else mode
                    label = f"V4-{version.lower()}-{source}-{feature}-{step}"
                mapping[label].append((tag, feature, step))
    return mapping


def table(name):
    path = REGISTER.parent/(name+".csv")
    check(digest(path) == LOCKS[name], "index lock "+name)
    with path.open() as f:
        return list(csv.DictReader(f))


def receipt(d, action, label):
    reg = read(REGISTER/(d.name+".json"))
    expect(reg, status="passed", run_id=d.name, artifact_uri=str(d), action=action,
           label=label, config_hash=digest(d/"config.json"))
    r, = reg["evidence"]
    expect(r, uri=str(d/"evidence.json"), sha256=digest(d/"evidence.json"))
    files = read(d/"evidence.json")
    for name in ("config.json", "result.json", "stdout.log", "exit.json", "request.json"):
        expect(files[name], sha256=digest(d/name))
    return files, r["sha256"]


def train_states():
    """Use the audited train index, then recheck each archived state and model hash."""
    paths = {(r["tag"], r["feature"]):r for r in table("tune_order_train")}
    shared = {r["feature"]:r for r in table("tune_prefix")}
    states = {}
    for f in FEATURES:
        for tag in (*PATHS, "V1"):
            if tag == "V1":
                d = ROOT/"runs"/shared[f]["v1"]
            else:
                d = ROOT/"runs"/paths[tag,f]["run"]
            files, evidence = receipt(d, "train", tag+"-"+f)
            c, result = ta.ea.passed(d, "train")
            expect(c, label=tag+"-"+f, feature=f, init_sha256=ta.A1, routes=["quad"], k=64,
                   objects_per_step=8, lr=.001, fields=list(FIELDS[:3]))
            records = [json.loads(line) for line in (d/"stdout.log").read_text().splitlines()
                       if line.startswith('{"saved":')]
            end = 48 if tag == "V1" else 192
            expect(result, step=end, total_steps=end, stream=digest(d/"stream.json"))
            if tag != "V1":
                expect(paths[tag,f], final=result["model_hash"], stream=result["stream"])
            for step in range(48, end+1, 48):
                path = d/f"step-{step:05d}.pt"
                sha = digest(path)
                expect(files[path.name], sha256=sha)
                saves = [r for r in records if r["saved"] == path.name]
                check(saves and all(r["sha256"] == sha and r["model"] == saves[0]["model"]
                                    for r in saves), "checkpoint receipts")
                if step == end:
                    expect(result, model_hash=saves[0]["model"])
                states[tag,f,step] = dict(init=str(path), init_sha256=sha,
                                          weights=saves[0]["model"], train_receipt=evidence)
        for tag in PATHS[:2]:
            expect(shared[f], **{tag.split("-")[1]:paths[tag,f]["run"]},
                   weights_48=paths[tag,f]["weights_48"])
            check(states[tag,f,48]["weights"] == states["V1",f,48]["weights"], "V2 prefix")
        check(states["V3-repeat",f,48]["weights"] == states["V3-fresh",f,48]["weights"],
              "V3 prefix")
    return states


def load_eval(path, label, keys, states, panels, arms):
    tag, f, step = keys[0]
    files, evidence = receipt(path, "eval", label)
    c, result = ta.common(path, "eval", f)
    used = "V1" if label.startswith("V1-") else tag
    state = states[used,f,step]
    adapter = used.lower().replace("-", "_")+"_"+f
    if label.startswith("V4-"):
        adapter += "_"+str(step)
    expect(c, adapter=adapter, label=label, panels=list(DEV), fields=list(FIELDS),
           init=state["init"], init_sha256=state["init_sha256"])
    check(c.get("micro_eval", 4) == 4 and not c.get("content_control"), "B4 protocol")
    expect(result, processed=384, predictions=1536, layouts=384, panels={d:768 for d in DEV},
           weights=state["weights"])
    expect(files["layouts.jsonl.gz"], sha256=digest(path/"layouts.jsonl.gz"))
    report = dict(label=label, adapter=adapter, run_id=path.name, evidence=evidence,
                  config=digest(path/"config.json"), keys=keys, **state)
    for dev, (rows, qs) in panels.items():
        name = "panel-"+dev+".jsonl"
        data = load_predictions([path/name], qs, [])
        expect(files[name], sha256=digest(path/name))
        check(set(data) == {(adapter, "quad")}, "arm mismatch")
        arm = data[adapter, "quad"]
        check(list(arm) == list(qs), "qid order")
        for i,(qid,(r,_,q)) in enumerate(qs.items()):
            p = arm[qid]
            expect(p, run_id=path.name, object_id=r["object_id"], kq=64, kr=[16], kextra=0,
                   option_order=[q["option_ids"][k] for k in q["letters"]],
                   layout_id=i//4 + 192*DEV.index(dev))
            if p["pred"] in q["letters"]:
                check(p["logits"][q["letters"].index(p["pred"])] == max(p["logits"]),
                      "greedy conflict")
        shared, extra = ta.layout(path, f, dev, rows)
        report[dev] = dict(shared=shared, extra=extra, predictions=files[name]["sha256"])
        for key in keys:
            check(key not in arms[dev] and states[key]["weights"] == result["weights"],
                  "ambiguous path")
            arms[dev][key] = arm
    return report


def metrics(rows, arms):
    """Yield aligned workpiece scores. Only AUC uses a ranking of the whole panel."""
    visible = np.array([r["visibility"] == "visible" for r in rows])
    yes, margin, singles, strict, split, gap = [], [], [], [], [], []
    for r, pos in zip(rows, visible, strict=True):
        q = r["questions"]["vis"]
        logits = [a[q["question_id"]] for a in arms.values()]
        yes.append([q["option_ids"].get(p["pred"]) == "Yes" for p in logits])
        margin.append([p["logits"][p["option_order"].index("Yes")] -
                       p["logits"][p["option_order"].index("No")] for p in logits])
        if not pos:
            continue
        singles.append([all(a[x["question_id"]]["pred"] == x["answer"]
                        for x in (r["questions"][f] for f in FIELDS[:3])) for a in arms.values()])
        ties = []
        for field in ("type", "loc"):
            item = r["questions"][field]
            ties.append(tie_sensitivity(item, [a[item["question_id"]]["logits"] for a in arms.values()]))
        x,y = ties
        strict.append(x["strict_top1"] & y["strict_top1"])
        split.append(x["fractional_top1"] * y["fractional_top1"])
        gap.append(np.minimum(x["truth_margin"], y["truth_margin"]))
    for name, values in (("singles", singles), ("strict", strict), ("split", split), ("margin", gap)):
        yield name, visible, np.asarray(values, dtype=float)
    for v in ("visible", "normal", "invisible"):
        mask = np.array([r["visibility"] == v for r in rows])
        yield v+"_alarm", mask, np.asarray(yes, dtype=float)[mask]
    yield "auc", np.ones(len(rows), bool), np.asarray(margin, dtype=float)


def comparisons(keys):
    idx = {k:i for i,k in enumerate(keys)}
    for name, (a,b) in PAIRS.items():
        for step in (48,96,144,192):
            pair = [(idx[a,f,step], idx[b,f,step]) for f in FEATURES
                    if (a,f,step) in idx and (b,f,step) in idx]
            if not pair:
                continue
            check(len(pair) == 2, "partial feature contrast")
            for f, ids in zip(FEATURES, pair):
                yield name, f, step, *ids
            yield name, "interaction", step, *pair[0], *pair[1]
    if ("V3-mixed", "v_peak", 144) in idx:
        for tag in PATHS:
            for f in FEATURES:
                yield "late_"+tag, f, 192, idx[tag,f,192], idx[tag,f,144]
        yield "late_pool", "interaction", 192, *(idx[tag,f,step] for step in (192,144)
                for f in FEATURES for tag in PAIRS["pool"])


def difference(values, indices):
    """Differences, feature x order, or their change from 144 to 192."""
    selected = values[..., list(indices)]
    check(len(indices) in (2,4,8), "contrast order")
    while selected.shape[-1] > 1:
        selected = selected[..., ::2] - selected[..., 1::2]
    return selected[..., 0]


def score(dev, rows, arms, tables, draws, seed):
    keys = list(arms)
    check(len(rows) == len({r["group_id"] for r in rows}), "duplicate workpiece")
    pos = np.array([r["visibility"] == "visible" for r in rows])
    for metric, mask, values in metrics(rows, arms):
        for unit in ("group_id", "category"):
            ids = np.asarray([r[unit] for r in rows])[mask]
            if metric == "auc":
                means, reps = auc_replicates(values, pos, ids, draws, seed)
            else:
                means, reps = values.mean(0), bootstrap(values, ids, draws, seed)
            check(reps is not None, "missing replicates")
            head = dict(dev=dev, metric=metric, n=len(ids), unit=unit,
                        clusters=len(set(ids)), draws=len(reps))
            for i,(tag,f,step) in enumerate(keys):
                tables["arm"].append(dict(**head, tag=tag, feature=f, step=step, value=means[i],
                     total=None if metric in ("margin","auc") else values[:,i].sum(),
                     **interval(reps[:,i])))
            for name, f, step, *indices in comparisons(keys):
                up = down = None
                if len(indices) == 2 and metric != "auc":
                    diff = difference(values, indices)
                    up, down = int((diff > 0).sum()), int((diff < 0).sum())
                tables["paired"].append(dict(**head, contrast=name, feature=f, step=step,
                     delta=difference(means,indices), up=up, down=down,
                     **interval(difference(reps,indices))))


def check_endpoints(rows):
    totals = {(r["panel"], r["adapter"]):r for r in table("tune_order_quality")}
    ties = {(r["score_panels"], r["adapter"], r["metric"]):r for r in table("tune_order_quality_ties")
            if r["field"] == "type_loc" and r["subset"] == "visible"}
    lookup = dict(singles="visible_singles_accuracy", visible_alarm="visible_vis_accuracy",
                  normal_alarm="normal_vis_alarm", invisible_alarm="invisible_vis_alarm")
    ranking = dict(strict="strict_top1", split="fractional_top1", margin="truth_margin")
    n = 0
    for row in rows:
        if row["step"] != 192 or row["unit"] != "group_id":
            continue
        key = row["dev"], row["tag"].lower().replace("-", "_")+"_"+row["feature"]
        metric = row["metric"]
        if metric in lookup:
            check(row["total"] == int(totals[key][lookup[metric]]), "endpoint total")
        elif metric == "auc":
            check(abs(row["value"] - float(totals[key]["auc_vs_both"])) < 1e-7, "endpoint AUC")
        else:
            saved = float(ties[(*key, ranking[metric])]["value"])
            check(abs(row["value"] - saved) < 1e-10, "endpoint ranking")
        n += 1
    check(n == 160, "endpoint coverage")
    return n


def run(out, preflight, draws=2000, seed=20261228):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and __debug__, "CPU audit only")
    check(out.resolve().parent == (ROOT/"scores").resolve() and out.name.startswith("tune-path-"),
          "dedicated scores directory")
    out.mkdir()
    plan = design(preflight)
    paths = labels(*plan)
    check(len(set(paths)) == len(plan) == (12 if preflight else 36), "run set")
    states = train_states()
    panels, arms, reports = {}, {}, []
    for dev in DEV:
        _, rows, qs, _ = ta.datasets(ROOT, dev)
        panels[dev], arms[dev] = (rows,qs), {}
    check(len({r["group_id"] for rows,_ in panels.values() for r in rows}) == 384, "dev overlap")
    for path, (label,keys) in zip(paths, plan.items(), strict=True):
        reports.append(load_eval(path, label, keys, states, panels, arms))
        print(label, path.name, flush=True)
    tables = dict(arm=[], paired=[])
    for j,dev in enumerate(DEV):
        check(len({r[dev]["shared"] for r in reports}) == 1, "layout mismatch")
        for f in FEATURES:
            check(len({r[dev]["extra"] for r in reports if r["keys"][0][1] == f}) == 1,
                  "extra mismatch")
        score(dev, panels[dev][0], arms[dev], tables, draws, seed+j)
    verified = check_endpoints(tables["arm"])
    outputs = {}
    for name, rows in tables.items():
        path = out/(name+".csv")
        with path.open("x") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        outputs[path.name] = digest(path)
    sources = {p.name:digest(p) for p in Path(__file__).parent.glob("*.py")
               if "lt."+p.stem in sys.modules or p == Path(__file__)}
    report = dict(preflight=preflight, command=sys.orig_argv, python=sys.version,
                  affinity=sorted(os.sched_getaffinity(0)), numpy=np.__version__, sources=sources,
                  inputs=LOCKS, panels=ta.LOCKS, draws=draws, seed=seed, pairs=PAIRS,
                  arms=reports, verified_endpoints=verified, outputs=outputs)
    with (out/"summary.json").open("x") as h:
        json.dump(report, h, indent=2, sort_keys=True, allow_nan=False)
    print(out, digest(out/"summary.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    run(args.out, args.preflight)
