"""DScale5b. Paired changes on the 192 original training views, by revisit window."""
import csv
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

from . import camera_memory as cm, score_io as io
from .camera_memory import ARCHES, ANCHOR, DRAWS, FIELDS, SEED, digest, read_json, verified
from .score_io import check

PLAN = "a5a53c2cb445f8cf16ee55011d1befa547aa855a789acbde801a54a062793226"
SOURCE = "dscale5-select-20261228T104352Z-gpu41-914041a4-a68f-4a46-9d1d-f48107df2f8e"
SUMMARY = "f76b6b89df7a2fc49040f759c937bf3603c8ce4c6644c7b897a446132c3993df"
ARMS = ("replay", "camera")
STEPS = (672, 768, 864, 960, 1056, 1152)
SUFFIX = {
    "replay": "6d532da5e18536667175959ad88f6ff7eb2b3da4bdcdff8473f33eede46cdc70",
    "camera": "03b7be413f7c700911e67907a13ab27770c8e0021985f977006ba0768824664b",
}


def groups(prefix, replay, camera, count):
    index = {r["group_id"]: i for i, r in enumerate(prefix)}
    check(len(index) == len(prefix) and len(set(r["group_id"] for r in replay)) == len(replay),
          "repeated training object")
    g = np.zeros(count, dtype=int)
    for j, (x, y) in enumerate(zip(replay, camera, strict=True)):
        i = index[x["group_id"]]
        check(x == prefix[i] and i % 3 == j % 3 and x["camera"] != y["camera"]
              and x["support_view_ids"] != y["support_view_ids"]
              and all(x[k] == y[k] for k in ("category", "object_id", "group_id", "visibility",
                                              "code", "support_group_ids")), "paired replay")
        for f in FIELDS:
            a, b = x["questions"][f], y["questions"][f]
            check(a["prompt"] == b["prompt"] and a["option_ids"] == b["option_ids"]
                  and (f == "loc" or a["semantic_answer"] == b["semantic_answer"]), "paired menu")
        if i < count:
            g[i] = j // (96*8) + 1
    return g


def training(root):
    anchors = cm.train_rows(root, ANCHOR)
    prefix = cm.train_rows(root, cm.PREFIX) + cm.train_rows(root, "scale_new_2304")
    check(anchors == prefix[:192] == cm.train_rows(root, "warm")[:192] and len(anchors) == 192
          and len({r["category"] for r in anchors}) == 24, "warm anchors")
    suffix = []
    for arm in ARMS:
        files = []
        path = root/"manifests"/f"large_{arm}_3840.jsonl"
        rows, qs, meta = io.load_manifest(path, FIELDS, files, shot=1)
        check(files[0]["sha256"] == SUFFIX[arm] and meta["role"] == "train"
              and meta["groups"] == len(rows) == 3840 and len(qs) == 11520, "suffix manifest")
        suffix.append(rows)
    return anchors, groups(prefix, *suffix, len(anchors))


def losses(root, anchors, src, stats):
    d = root/"runs"/src["run"]
    config = read_json(d/"config.json", src["config"])
    evidence = read_json(d/"evidence.json", src["evidence"])
    check(config["label"] == src["label"] and config["arch"] == src["arch"]
          and config["fit_step"] == int(src["step"]) and config["init_sha256"] == src["checkpoint_sha256"]
          and config["manifests"][str(root/"manifests"/(ANCHOR+".jsonl"))] == cm.TRAIN[ANCHOR]
          and config["routes"] == ["global","div","pool"] and config["slots"] == [0]
          and config["source_hash"] == src["source_hash"] and config["seed"] == 42
          and config["model_revision"] == "cc594898137f460bfe9f0759e9844b3ce807cfb5"
          and config["dataset_revision"] == "6713deac4c5fb286c2139b2d674258a25af5ddde", "eval identity")
    path = d/f"panel-{ANCHOR}.jsonl"
    receipt = evidence[path.name]
    lines = verified(path, receipt["sha256"]).splitlines()
    check(len(lines) == 3*len(anchors), "anchor coverage")
    ce = np.empty((len(anchors), 3))
    for j, line in enumerate(lines):
        i, k = divmod(j, 3)
        row = anchors[i]
        p = json.loads(line, object_pairs_hook=io.unique_keys)
        check(p["run_id"] == d.name and p["panel"] == ANCHOR and p["index"] == i
              and p["layout_id"] == 576+i and p["field"] == FIELDS[k] and p["adapter"] == config["adapter"]
              and p["route"] == config["routes"][i % 3] and (p["kq"], p["kr"], p["kextra"]) == (64, [16], 0)
              and all(p[m] == row[m] for m in ("group_id", "view_id", "object_id", "support_view_ids")),
              "anchor order or input")
        ce[i, k] = cm.decode(row["questions"][FIELDS[k]], p)[2]
    check(abs(ce.mean()-float(stats["ce"])) < 1e-10 and all(
        abs(ce[:,k].mean()-float(stats[f+"_ce"])) < 1e-10 for k,f in enumerate(FIELDS)), "training CE")
    return np.column_stack((ce.mean(axis=1), ce)), dict(**src, train_file=str(path), receipt=receipt)


def collect(root, anchors):
    d = root/"scores"/SOURCE
    summary = read_json(d/"summary.json", SUMMARY)
    check(summary["modules"]["score_io"] == digest(Path(io.__file__).read_bytes()), "menu validator")
    locks = summary["outputs"]
    branches = read_json(d/"branches.json", locks["branches.json"])

    def keyed(name):
        records = list(csv.DictReader(verified(d/name, locks[name]).decode().splitlines()))
        table = {(r["arch"],r["mode"],int(r["step"])):r for r in records}
        check(len(table) == len(records), "duplicate source")
        return table

    sources, metrics = keyed("sources.csv"), keyed("training.csv")
    data, trace = {}, []
    for arch in ARCHES:
        parent = sources[arch, "new", 672]
        panels = {}
        for arm in ("new", *ARMS):
            label = f"DScale3-new-{arch}" if arm == "new" else f"DScale5-{arm}-{arch}"
            branch = branches[label]["evidence"]
            if arm != "new":
                origin = branch["prefix"]
                check(branch["manifest"] == SUFFIX[arm] and origin["parent"] == parent["parent"]
                      and origin["weights"] == parent["weights"] and origin["step"] == 672
                      and origin["checkpoint"] == parent["checkpoint_sha256"], "shared fork")
            for t in ((672,) if arm == "new" else STEPS[1:]):
                src = sources[arch, arm, t]
                point = branch["checkpoints"][str(t)]
                check(src["parent"] == point["run"] and src["checkpoint_sha256"] == point["file"]
                      and src["weights"] == point["model"] and point["candidate"], "candidate")
                panels[arm,t], record = losses(root, anchors, src, metrics[arch, arm, t])
                trace.append(record)
        # Time, piece, arm, question. The first time point is identical in both arms.
        data[arch] = np.stack([np.stack([panels[arm if t > 672 else "new", t] for arm in ARMS],
                                        axis=1) for t in STEPS])
    return data, trace


def paired_draws(products):
    names, idx = np.unique(products, return_inverse=True)
    n = len(names)
    draw = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS)
    return np.vstack((np.ones(n), draw))[:,idx]


def windows(period, g):
    """Return (from, to, latest ineligible control group) as endpoint indices."""
    if period == "at" and 1 <= g <= 5:
        return g-1, g, g
    if period == "before" and 2 <= g <= 4:
        return g-2, g-1, g
    if period == "through_next" and 1 <= g <= 3:
        return g-1, g+1, g+1
    raise ValueError("unexpected event window")


def group_mean(values, mask, weights):
    w = weights[:,mask]
    mass = w.sum(axis=1)
    totals = w @ values[mask].reshape(mask.sum(), -1)
    result = np.full_like(totals, np.nan, dtype=float)
    np.divide(totals, mass[:,None], out=result, where=mass[:,None] > 0)
    return mass, result.reshape(len(mass), *values.shape[1:])


def pool(parts):
    # Resample the whole estimand including its cohort-size weights. Missing
    # windows propagate to the entire draw, never change which g are pooled.
    mass = sum(n for n,x in parts)
    total = sum(n[:,None,None,None]*x for n,x in parts)
    return mass, np.divide(total, mass[:,None,None,None], out=np.full_like(total, np.nan),
                           where=mass[:,None,None,None] > 0)


def estimates(data, g, weights, period, control, *, same_window=False):
    cohorts = {"at": (1,2,3,4), "before": (2,3,4), "through_next": (1,2,3)}[period]
    parts = {}
    for k in cohorts:
        lo, hi, through = windows(period, k)
        delta = data[k]-data[k-1] if same_window else data[hi]-data[lo]
        n, change = group_mean(delta, g == k, weights)
        ref = g > through if control == "future" else g == 0
        _, comparison = group_mean(delta, ref, weights)
        parts[k] = n, np.stack([change, comparison], axis=1)
    parts["pooled"] = pool(parts.values())
    return parts


def report(arch, g, weights, data):
    for period in ("at", "before", "through_next"):
        for control in ("future", "never"):
            parts = estimates(data, g, weights, period, control)
            if period == "at" and control == "future":
                n, final = group_mean(data[5]-data[4], g == 5, weights)
                parts[5] = n, final[:,None]
            for k, (n, values) in parts.items():
                raw = k == 5
                pooled = k == "pooled"
                check(np.isfinite(values[0]).all(), "empty observed cohort")
                valid = np.isfinite(values[1:]).all(axis=(1,2,3))
                if not pooled:
                    a,b,end = windows(period,k)
                    ref = (g > end) if control == "future" else (g == 0)
                for f, field in enumerate(("ce", *FIELDS)):
                    row = dict(arch=arch, period=period, control="none" if raw else control, g=k,
                               start=None if pooled else STEPS[a], stop=None if pooled else STEPS[b],
                               n=int(n[0]), n_ref=None if pooled or raw else int(ref.sum()),
                               field=field, valid=int(valid.sum()))
                    observed = values[0,0,:,f]
                    row.update(replay_raw=observed[0], camera_raw=observed[1])
                    if not raw:
                        row.update(replay_ref=values[0,1,0,f], camera_ref=values[0,1,1,f])
                    else:
                        row.update(replay_ref=None, camera_ref=None)
                    xy = values[:,0,:,f] if raw else values[:,0,:,f]-values[:,1,:,f]
                    for name,x in zip((*ARMS, "gap"), (xy[:,0], xy[:,1], xy[:,0]-xy[:,1])):
                        row[name] = x[0]
                        bounds = np.quantile(x[1:][valid], [.025,.975]) if valid.any() else (None,None)
                        row[name+"_lo"], row[name+"_hi"] = bounds
                    yield row


def sensitivity(arch, g, weights, data):
    """Post hoc diagnostics on the original CE outcome with the same product draws."""
    def gap(x):
        return x[:,0,0,0] - x[:,1,0,0] - x[:,0,1,0] + x[:,1,1,0]

    def row(period, name, values):
        sample = values[1:][np.isfinite(values[1:])]
        lo, hi = np.quantile(sample, [.025,.975]) if sample.size else (None,None)
        return dict(arch=arch, period=period, check=name, gap=values[0], lo=lo, hi=hi, valid=sample.size)

    parts = estimates(data, g, weights, "at", "future")
    fixed = [(np.full_like(n, n[0]), x) for k,(n,x) in parts.items() if k != "pooled"]
    yield row("at", "fixed_counts", gap(pool(fixed)[1]))
    for period in ("before", "through_next"):
        current = estimates(data, g, weights, period, "future", same_window=True)["pooled"][1]
        other = estimates(data, g, weights, period, "future")["pooled"][1]
        yield row(period, "same_groups_at", gap(current))
        yield row(period, "minus_same_groups_at", gap(other-current))


def main():
    root = Path(os.environ["LT_ROOT"])
    out = Path(sys.argv[1])
    check(out.resolve() == out and out.parent == root/"scores" and out.name.startswith("dscale5b-")
          and os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(sys.argv) == 2, "output or device")
    plan = verified(root/"scores/dscale5b-prereg/LARGE-ANCHOR.md", PLAN)
    check(Path("records/LARGE-ANCHOR.md").read_bytes().startswith(plan), "preregistration")
    anchors, g = training(root)
    data, trace = collect(root, anchors)
    products = np.array([r["category"] for r in anchors])
    status = np.array([r["visibility"] for r in anchors])
    weights = paired_draws(products)
    support = [dict(g=k, n=int((g == k).sum()), products=len(set(products[g == k])),
                    **{s:int(((status == s) & (g == k)).sum()) for s in ("normal","visible","invisible")},
                    **{a:float(data[a][0,g == k,0,0].mean()) for a in ARCHES}) for k in range(6)]
    rows = [r for a in ARCHES for r in report(a, g, weights, data[a])]
    path = out/"large_anchor.csv"
    cm.save(path, rows)
    extra = out/"large_anchor_sensitivity.csv"
    cm.save(extra, [r for a in ARCHES for r in sensitivity(a, g, weights, data[a])])
    summary = dict(study="DScale5b", run=out.name, source=SOURCE, source_sha256=SUMMARY, parents=trace,
                   plan=PLAN, suffix=SUFFIX, train={k:cm.TRAIN[k] for k in (cm.PREFIX, "scale_new_2304", ANCHOR, "warm")},
                   cohorts=support, steps=STEPS, seed=SEED, draws=DRAWS, host=platform.node(), gpu_hours=0,
                   cpu=sorted(os.sched_getaffinity(0)), command=sys.orig_argv, python=sys.version, numpy=np.__version__,
                   files={str(p):digest(p.read_bytes()) for p in (Path(__file__), Path(cm.__file__),
                          Path(io.__file__), Path("tests/test_large_anchor.py"), path, extra)})
    with (out/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(support, "sources", len(trace), "rows", len(rows), "summary", digest((out/"summary.json").read_bytes()))


if __name__ == "__main__":
    main()
