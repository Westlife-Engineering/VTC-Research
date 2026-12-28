"""DScale5d. Test a product prevalence explanation on the training side only."""
import csv
import gzip
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

from . import large_anchor as la, camera_memory as cm, score_io as io
from .camera_memory import ARCHES, FIELDS, digest, read_json, verified
from .large_anchor import SOURCE, STEPS
from .score_io import check

PLAN = "1ab11c37c90e4fefbd5baa8e87877e6a624b0eb453fd65a2cdee4c033ea723c2"
ADDENDUM = "399a5b1a2f8e505deb01c9025631cdc286df330e1e16b8667e984c2aac97df79"
FOLD_PLAN = "46d3e67bf6e464cc0614697c4ee3c16aca012489ba3b123fa0656330cb8ac3b5"
LOCKS = {
    "training.csv": "a5001b2f82f5437dfe450e62fa22bcca1bae72f7ae076ff7e9ba9280797d3c4e",
    "sources.csv": "94eb16faa1d8ef4d04b8d352694f6079bbb0adee34741964e1811b5655457a81",
    "branches.json": "3d615c4815b3fa2cea0f49d1803b87c22e90d1d75c6b832da1e8e4e90d793783",
}
SUFFIX = dict(la.SUFFIX, newnormal="9603b4dd4b6a7912ff22dda2cd33da0d3b88f5b9ecb80d413831569417ce28b9")


def alarm(z):
    """Log odds for any positive candidate against the unique negative."""
    neg = "No" if "No" in z else io.NONE
    return np.logaddexp.reduce([v for label, v in z.items() if label != neg]) - z[neg]


def binary(z, visible):
    return np.logaddexp(0., np.where(visible[..., None], -z, z))


def replay(root, anchors, src, stats):
    # This validator opens only the separate train panel. Never open pred.jsonl.
    ce, record = la.losses(root, anchors, src, stats)
    blob = verified(Path(record["train_file"]), record["receipt"]["sha256"])
    z = np.empty((len(anchors), 3))
    for j, line in enumerate(blob.splitlines()):
        i, k = divmod(j, 3)
        scores, _, _ = cm.decode(anchors[i]["questions"][FIELDS[k]], json.loads(line))
        z[i, k] = alarm(scores)
    pos = np.array([a["visibility"] == "visible" for a in anchors])
    conditional = ce[:, 1:] - binary(z, pos)
    check(np.max(np.abs(conditional[~pos])) < 1.e-10 and np.min(conditional) > -1.e-10
          and np.max(np.abs(conditional[:, 0])) < 1.e-10, "CE decomposition")
    return (z, ce[:, 1:]), record


def stream(root, rows, branch):
    segment, = branch["segments"]
    check((segment["first"], segment["last"]) == (673, 1152)
          and {segment["run"]} == {p["run"] for p in branch["checkpoints"].values()}, "train chain")
    d = root/"runs"/segment["run"]

    def get(name):
        return verified(d/name, segment["files"][name])

    log = [json.loads(s) for s in get("updates.jsonl").splitlines()]
    inputs = gzip.decompress(get("inputs.jsonl.gz")).splitlines()
    check(len(inputs) == len(rows) == 8 * len(log) == 3840, "train coverage")
    costs = []
    for j, (line, row) in enumerate(zip(inputs, rows, strict=True)):
        item = json.loads(line, object_pairs_hook=io.unique_keys)
        check(item["i"] == j and item["step"] == 672 + j//8 and item["view_id"] == row["view_id"]
              and item["supports"] == row["support_view_ids"][:1] and item["k"] == 64
              and item["route"] == ("global", "div", "pool")[j % 3]
              and item["qids"] == [row["questions"][f]["question_id"] for f in FIELDS]
              and len(item["ce"]) == 3, "exposure")
        costs.append(item["ce"])
    check(all(u["step"] == 673+i and u["lr"] == .0001 for i,u in enumerate(log)), "step/LR")
    values = np.array([[u[k] for k in ("ce", "grad", "update_norm")] for u in log])
    check(np.isfinite(values).all() and np.min(values) > 0 and np.allclose(
        np.array(costs).reshape(-1, 24).mean(1), values[:, 0], atol=1.e-6, rtol=0), "online CE")
    pos = np.array([r["visibility"] == "visible" for r in rows])
    residual = vis_residual(np.array(costs)[:, 0], pos).reshape(5, 96, 8).mean(2)
    return values.reshape(5, 96, 3), residual, dict(run=segment["run"], files=segment["files"])


def excess(n, v):
    """T by product. Return residual visible counts, prior to centering by time."""
    return v - n * (v.sum(axis=0) / n.sum(axis=0))


def design(rows, anchors, product):
    same = np.array([r["category"] for r in rows])[:, None] == product
    visible = np.array([r["visibility"] == "visible" for r in rows])
    check(same.sum(1).min() == 1 and np.all(visible.reshape(-1,8).sum(1) == 4), "composition")
    n = same.reshape(5, 768, -1).sum(1)
    v = (same & visible[:,None]).reshape(5, 768, -1).sum(1)
    areas = np.array([r["mask_pixels"] if pos else np.nan for r,pos in zip(rows, visible)]).reshape(5,-1)
    visits = {r["group_id"]: j//768 for j,r in enumerate(rows)}
    keep = np.arange(5)[:,None] != [visits.get(a["group_id"], -1) for a in anchors]
    return excess(n, v), keep, np.nanmedian(areas, axis=1)


def slopes(x, y, draws):
    """Recenter each period within each product resample. Fit only periods 1-3."""
    w = draws / draws.sum(axis=1, keepdims=True)
    xc = x[None] - (w @ x.T)[:, :, None]
    yc = y[None] - (w @ y.T)[:, :, None]
    xy = (w[:,None] * xc * yc).sum(2)
    xx = (w[:,None] * xc**2).sum(2)
    check(np.all(xx > 0), "no within-period variation")
    return xy[:,:3].sum(1) / xx[:,:3].sum(1), xy / xx, xc


def movement(z, product, keep):
    diff = np.diff(z.mean(axis=2), axis=0)
    def average(p):
        mask = keep & (product == p)
        check(mask.any(axis=1).all(), "empty product")
        return (diff * mask).sum(axis=1) / mask.sum(axis=1)
    return np.column_stack([average(p) for p in np.unique(product)])


def correction(z, visible, weight, shift):
    # z is period-end logits. The conditional positive losses cancel exactly.
    removed = binary(z, visible) - binary(z[None] - shift[...,None], visible)
    return np.sum(weight * removed.mean(axis=2), axis=1)


def report(arch, arm, design_data, product, visible, draws, panels, online):
    x, keep, areas = design_data
    z, ce = map(np.stack, zip(*panels))
    gate = binary(z, visible)
    cond = ce - gate
    raw = np.diff(ce.mean(axis=2), axis=0)
    y = movement(z, product, np.ones_like(keep))
    fit, slope, xc = slopes(x, y, draws)
    fit_other, other, _ = slopes(x, movement(z, product, keep), draws)
    weight = draws[:,product]
    weight /= weight.sum(axis=1, keepdims=True)
    for t in range(5):
        row = dict(arch=arch, arm=arm, start=STEPS[t], end=STEPS[t+1], kept=int(keep[t].sum()),
                   mask_median=areas[t], excess_sd=x[t].std(), alarm_shift=y[t].mean())
        for suffix, values in (("", online[t]), ("_last12", online[t,-12:])):
            for k, v in zip(("online_ce", "grad", "update"), values.mean(axis=0)):
                row[k+suffix] = v

        def interval(name, values):
            row[name] = values[0]
            row[name+"_lo"], row[name+"_hi"] = np.quantile(values[1:], [.025, .975])

        interval("fit", fit)
        interval("slope", slope[:,t])
        interval("fit_other", fit_other)
        interval("slope_other", other[:,t])
        interval("change", weight @ raw[t])
        interval("gate", weight @ (gate[t+1] - gate[t]).mean(axis=1))
        for k in (1,2):
            interval(FIELDS[k], weight @ (cond[t+1,:,k] - cond[t,:,k]) / 3.)
        removed = correction(z[t+1], visible, weight, fit[:,None] * xc[:,t,product])
        interval("removed", removed)
        interval("minus_half", removed - .5*(weight @ raw[t]))
        yield row


def vis_residual(ce, visible):
    return np.where(visible, 1., -1.) * (-np.expm1(-ce))


def ranking(z, product, visible):
    result = []
    for p in np.unique(product):
        pos = z[:, (product == p) & visible]
        neg = z[:, (product == p) & ~visible]
        check(pos.shape[1] == neg.shape[1] == 4, "4 by 4 pairs")
        diff = pos[:,:,None,:] - neg[:,None,:,:]
        result.append((.5 + .5*np.sign(diff)).mean(axis=(1,2,3)))
    return np.column_stack(result)


def split_adjustment(z, product, visible, normal):
    """All balanced calibration halves within product, evaluated on the complement."""
    result = []
    for p in np.unique(product):
        group = product == p
        pos, ok, inv = [np.flatnonzero(group & m) for m in (visible, normal, ~(visible | normal))]
        check((len(pos),len(ok),len(inv)) == (4,2,2) and not (normal & visible).any(), "strata")
        estimate = np.array([[a,b,c,d] for a,b in combinations(pos,2) for c in ok for d in inv])
        # Reverse order maps each pair and each singleton to its complement.
        target = estimate[::-1]
        shift = np.diff(z[:,estimate].mean(axis=(2,3)), axis=0)
        raw = binary(z[1:,target], visible[target])
        adj = binary(z[1:,target] - shift[:,:,None,None], visible[target])
        result.append((raw - adj).mean(axis=(1,2,3)))
    return np.column_stack(result)


def other_adjustment(y, draws):
    mass = draws.sum(axis=1, keepdims=True) - draws
    check(np.all(mass > 0), "no other product")
    return ((draws @ y)[:,None] - draws*y) / mass


def checks(arch, arm, design_data, product, visible, draws, panels, residual, normal):
    x, keep, _ = design_data
    z, ce = map(np.stack, zip(*panels))
    y = movement(z, product, np.ones_like(keep))
    fit, _, xc = slopes(x, y, draws)
    gate = binary(z, visible)
    auc = ranking(z, product, visible)
    split = split_adjustment(z, product, visible, normal)
    weight = draws[:,product]
    weight /= weight.sum(axis=1, keepdims=True)
    for t in range(5):
        shift = fit[:,None] * xc[:,t,product]
        before = correction(z[t], visible, weight, shift)
        after = correction(z[t+1], visible, weight, shift)
        fixed = correction(z[t+1], visible, weight, y[t, product])
        raw = weight @ (ce[t+1] - ce[t]).mean(axis=1)
        row = dict(arch=arch, arm=arm, end=STEPS[t+1], vis_residual=residual[t].mean(),
                   vis_residual_last12=residual[t,-12:].mean())

        def interval(name, values):
            row[name] = values[0]
            row[name+"_lo"], row[name+"_hi"] = np.quantile(values[1:], [.025,.975])

        interval("removed_start", before)
        interval("removed_diff", after-before)
        interval("after_reset", raw-fixed)
        interval("within_auc_delta", draws @ (auc[t+1] - auc[t]) / draws.sum(axis=1))
        for label, mask in (("positive", visible), ("negative", ~visible)):
            w = weight[:,mask]
            d = (gate[t+1,mask] - gate[t,mask]).mean(axis=1)
            interval(label, (w @ d) / w.sum(axis=1))
        own = draws @ split[t] / draws.sum(axis=1)
        other = correction(z[t+1], visible, weight, other_adjustment(y[t],draws)[:,product])
        interval("after_split", raw-own)
        interval("after_other", raw-other)
        interval("split_gain", own)
        interval("split_minus_other", other-own)
        yield row


def run(root):
    src = root/"scores"/SOURCE
    def index(name):
        data = list(csv.DictReader(verified(src/name, LOCKS[name]).decode().splitlines()))
        keyed = {(r["arch"],r["mode"],int(r["step"])): r for r in data}
        check(len(keyed) == len(data), "duplicate endpoint")
        return keyed

    sources, stats = index("sources.csv"), index("training.csv")
    branches = read_json(src/"branches.json", LOCKS["branches.json"])
    anchors = cm.train_rows(root, cm.ANCHOR)
    names, product = np.unique([r["category"] for r in anchors], return_inverse=True)
    check(len(names) == 24 and np.all(np.bincount(product) == 8), "anchor products")
    draws = la.paired_draws(names)
    visible = np.array([r["visibility"] == "visible" for r in anchors])
    normal = np.array([r["visibility"] == "normal" for r in anchors])
    rows, extra, trace, logs = [], [], [], []
    for arch in ARCHES:
        key = arch, "new", 672
        parent = sources[key]
        first, record = replay(root, anchors, parent, stats[key])
        trace.append(record)
        for arm, lock in SUFFIX.items():
            manifest = root/"manifests"/f"large_{arm}_3840.jsonl"
            training = [json.loads(l, object_pairs_hook=io.unique_keys) for l in verified(manifest, lock).splitlines()]
            check(all(r["role"] == r["support_role"] == "train" for r in training), "training only")
            branch = branches[f"DScale5-{arm}-{arch}"]["evidence"]
            prefix = branch["prefix"]
            check(prefix["step"] == 672 and prefix["parent"] == parent["parent"]
                  and prefix["weights"] == parent["weights"] and prefix["checkpoint"] == parent["checkpoint_sha256"]
                  and branch["manifest"] == lock, "training lineage")
            online, residual, meta = stream(root, training, branch)
            logs.append(dict(arch=arch, arm=arm, **meta))
            panels = [first]
            for t in STEPS[1:]:
                key = arch, arm, t
                s, ck = sources[key], branch["checkpoints"][str(t)]
                check(s["parent"] == ck["run"] and s["checkpoint_sha256"] == ck["file"]
                      and s["weights"] == ck["model"] and ck["candidate"], "endpoint")
                panel, record = replay(root, anchors, s, stats[key])
                trace.append(record)
                panels.append(panel)
            predictors = design(training, anchors, names)
            rows.extend(report(arch, arm, predictors, product, visible, draws, panels, online))
            extra.extend(checks(arch, arm, predictors, product, visible, draws, panels, residual, normal))
    return rows, extra, trace, logs


def main():
    root = Path(os.environ["LT_ROOT"])
    out = Path(sys.argv[1])
    check(out.resolve() == out and out.parent == root/"scores" and out.name.startswith("dscale5d-")
          and os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(sys.argv) == 2, "output or device")
    plan = verified(root/"scores/dscale5d-prereg/LARGE-STREAM.md", PLAN)
    check(Path("records/LARGE-STREAM.md").read_bytes().startswith(plan), "preregistration")
    addendum = verified(root/"scores/dscale5d-check-plan/LARGE-STREAM.md", ADDENDUM)
    check(Path("records/LARGE-STREAM.md").read_bytes().startswith(addendum), "followup")
    fold = verified(root/"scores/dscale5d-fold-plan/LARGE-STREAM.md", FOLD_PLAN)
    check(Path("records/LARGE-STREAM.md").read_bytes().startswith(fold), "fold plan")
    rows, extra, trace, logs = run(root)
    supplement = out/"large_stream_checks.csv"
    cm.save(supplement, extra)
    path = out/"large_stream.csv"
    cm.save(path, rows)
    summary = dict(study="DScale5d", run=out.name, source=SOURCE, locks=LOCKS, training=logs, anchors=trace,
                   plan=PLAN, fold_plan=FOLD_PLAN, addendum=ADDENDUM, suffix=SUFFIX, manifest=cm.TRAIN[cm.ANCHOR], seed=cm.SEED, draws=cm.DRAWS,
                   host=platform.node(), gpu_hours=0, cpu=sorted(os.sched_getaffinity(0)), command=sys.orig_argv,
                   python=sys.version, numpy=np.__version__, files={str(p):digest(p.read_bytes()) for p in
                       (Path(__file__), Path(cm.__file__), Path(la.__file__), Path(io.__file__),
                        Path("tests/test_large_stream.py"), path, supplement)})
    with (out/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(len(rows), len(trace), len(logs), digest((out/"summary.json").read_bytes()))


if __name__ == "__main__":
    main()
