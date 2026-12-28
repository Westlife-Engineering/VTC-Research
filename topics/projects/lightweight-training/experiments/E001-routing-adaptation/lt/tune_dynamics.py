"""V3b CPU audit of archived V2/V3 training streams and optimizer states."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import tune_order as order
from .exposure_audit import digest, expect, read
from .host import tensor_hash
from .records import REGISTER, ROOT
from .score_io import check, FIELDS
from .tune_prefix import state_hash

LOCK = "43eb70a2624c4d713853d7cab340aa0eed0a51dd8cfb8cc0f2cea40c342517d3"
W = 48
STEPS = (0, W, 2*W, 3*W, 4*W)
PARAMS = ("down.weight", "down.bias", "up.weight", "up.bias",
          "content_down.weight", "content_down.bias", "content_up.weight")
STRATA = ("tiny", "larger", "normal", "invisible")
PAIRS = (("V3-mixed", "V3-fresh"), ("V3-fresh", "V2-fresh"), ("V3-repeat", "V2-repeat"))


def stratum(row):
    vis = row["visibility"]
    check(vis in ("visible", "normal", "invisible"), "unexpected class")
    if vis == "visible":
        return "tiny" if row["mask_pixels"] * 400 < 1024**2 else "larger"
    return vis


def summarize(ce, strata, updates):
    """Each row is observed immediately before the update on its own minibatch."""
    check(ce.shape == (8 * len(updates), 3) and np.isfinite(ce).all() and
          (ce >= 0).all(), "online CE")
    means = ce.reshape(-1, 24).mean(1)
    check(np.allclose(means, [u["ce"] for u in updates], rtol=1e-6, atol=1e-7),
          "item loss and update mismatch")
    pos = np.isin(strata, STRATA[:2])
    check((pos.reshape(-1, 8).sum(1) == 4).all(), "per-step balance")
    yes = np.where(pos, np.exp(-ce[:, 0]), -np.expm1(-ce[:, 0]))
    positive = yes[pos].reshape(-1, 4)
    negative = yes[~pos].reshape(-1, 4)
    delta = positive[:, :, None] - negative[:, None, :]
    # FP32 loss for tied logits rounds ln(2), so the two inverses can differ.
    ties = np.abs(delta) <= 1e-7
    grad = np.array([u["grad"] for u in updates])
    check(np.isfinite(grad).all() and (grad > 0).all(), "gradient")
    return dict(ce=ce.mean(), ce_max=means.max(), grad_rms=np.sqrt(np.mean(grad**2)),
                grad_max=grad.max(), p_yes_pos=positive.mean(), p_yes_neg=negative.mean(),
                within_batch_auc=(delta > 1e-7).mean() + .5 * ties.mean(),
                within_batch_ties=ties.mean())


def losses(ce, strata):
    for key in ("all", *STRATA):
        subset = ce if key == "all" else ce[strata == key]
        if len(subset):
            yield dict(stratum=key, n=len(subset), ce=subset.mean(),
                       **dict(zip(FIELDS[:3], subset.mean(0), strict=True)))


def discounted_energy(before, after, n, beta=.999):
    """Return sum(beta**age * ||grad||^2) per parameter tensor."""
    result = (after - beta**n * before) / (1 - beta)
    check(np.isfinite(result).all() and (result >= 0).all(), "optimizer energy")
    return result


def optimizer_state(snapshot, params, step):
    optimizer = snapshot["opt"]
    group, = optimizer["param_groups"]
    expect(group, lr=.001, weight_decay=0., betas=(.9, .999), amsgrad=False,
           params=list(range(len(params))))
    expect(snapshot["scheduler"], last_epoch=step, _last_lr=[.001])
    states = optimizer["state"]
    check(set(states) == (set(group["params"]) if step else set()), "Adam indices")
    energy = np.zeros(len(params))
    for idx, state in states.items():
        check(state["step"].item() == step, "Adam step")
        for key in ("exp_avg", "exp_avg_sq"):
            t = state[key]
            check(t.shape == params[idx].shape and torch.isfinite(t).all(), "Adam state")
        check((state["exp_avg_sq"] >= 0).all(), "negative second moment")
        energy[idx] = state["exp_avg_sq"].sum(dtype=torch.float64).item()
    return energy


def verify_energy(energy, updates):
    # up/down log only the shared weight tensors. Their biases belong in the total.
    errors = []
    for key, actual in (("grad", energy.sum()), ("down", energy[0]), ("up", energy[2])):
        target = sum(.999**j * u[key]**2 for j, u in enumerate(reversed(updates)))
        check(target > 0 and math.isclose(actual, target, rel_tol=1e-4),
              "Adam/log mismatch " + key)
        errors.append(abs(actual / target - 1))
    return max(errors)


def sections(params):
    groups = {"all": params, "map": params[:4]}
    if len(params) > 4:
        groups["content"] = params[4:]
    return groups


def last_update(optimizer, step):
    """AdamW update L2 per channel, before parameter rounding, at a saved step."""
    group, = optimizer["param_groups"]
    expect(group, weight_decay=0., amsgrad=False, maximize=False)
    b1, b2 = group["betas"]
    sums = []
    for idx in group["params"]:
        state = optimizer["state"][idx]
        m = state["exp_avg"].double() / (1 - b1**step)
        v = state["exp_avg_sq"].double() / (1 - b2**step)
        change = group["lr"] * m / (v.sqrt() + group["eps"])
        sums.append(change.square().sum().item())
    return {k:math.sqrt(sum(v)) for k,v in sections(sums).items()}


def snapshots(directory, row, updates, tables):
    before = None
    trajectories = {}
    base_hash = None
    records = [json.loads(line) for line in (directory/"stdout.log").read_text().splitlines()
               if line.startswith('{"saved":')]
    files = read(directory/"evidence.json")
    for step in STEPS:
        name = f"step-{step:05d}.pt"
        snap = torch.load(directory/name, map_location="cpu", weights_only=False)
        expect(snap, arch="m512+" + row["feature"], step=step, stream=row["stream"])
        weights = snap["weights"]
        # Same serialized parameter order as learn.model_hash, without a model instance.
        h = hashlib.sha256()
        for key, tensor in weights.items():
            h.update(key.encode())
            h.update(bytes.fromhex(tensor_hash(tensor)))
        receipts = [r for r in records if r["saved"] == name]
        check(receipts and all(r["model"] == h.hexdigest() and
              r["sha256"] == files[name]["sha256"] for r in receipts), "saved model receipt")
        if step == STEPS[-1]:
            check(row["final"] == h.hexdigest(), "endpoint weights")
        names = PARAMS[:4] if row["feature"] == "map" else PARAMS
        check(tuple(k for k in weights if not k.startswith("base.")) == names,
              "trainable tensor order")
        check(all(torch.isfinite(v).all() for v in weights.values()), "non-finite weight")
        frozen = state_hash({k:v for k,v in weights.items() if k.startswith("base.")})
        if step == 0:
            base_hash = frozen
        check(base_hash == frozen, "frozen weights changed")
        params = [weights[key] for key in names]
        energy = optimizer_state(snap, params, step)
        current = {k:torch.cat([v.flatten() for v in group]).numpy()
                   for k, group in sections(params).items()}
        if step == 0:
            start = current
        else:
            segment = updates[step-W:step]
            peak = max(segment, key=lambda u: u["up"])
            tables["last_step"].append(dict(step=step, up_max=peak["up"],
                                            peak_step=peak["step"], up_final=segment[-1]["up"],
                                            **last_update(snap["opt"], step)))
            diff = discounted_energy(before, energy, W)
            error = verify_energy(diff, segment)
            trajectories[step] = {}
            for key, amounts in sections(diff).items():
                movement = current[key] - previous[key]
                drift = current[key] - start[key]
                trajectories[step][key] = drift
                tables["channels"].append(dict(step=step, channel=key, energy=amounts.sum(),
                                  fraction=amounts.sum()/diff.sum(), max_relative_error=error,
                                  movement=float(np.linalg.norm(movement)),
                                  drift=float(np.linalg.norm(drift))))
        before, previous = energy, current
    return trajectories


def compare(a, b):
    check(a.shape == b.shape, "trajectory shape")
    scale = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
    check(scale > 0, "zero-length drift")
    return dict(distance=float(np.linalg.norm(a-b)), cosine=float(np.dot(a, b))/scale)


def locked(directory, row):
    reg = read(REGISTER/(directory.name+".json"))
    expect(reg, status="passed", action="train", run_id=directory.name,
           label=row["tag"]+"-"+row["feature"], artifact_uri=str(directory))
    expect(reg["acceptance"], model_hash=row["final"], stream=row["stream"])
    receipt, = reg["evidence"]
    index = directory/"evidence.json"
    expect(receipt, uri=str(index), sha256=digest(index))
    files = read(index)
    for name in ["config.json", "updates.jsonl", "inputs.jsonl.gz", "stream.json", "stdout.log",
                 "result.json", "exit.json", "request.json", *(f"step-{s:05d}.pt" for s in STEPS)]:
        expect(files[name], sha256=digest(directory/name))
    return receipt["sha256"]


def online(directory, rows, tables):
    updates = [json.loads(line) for line in (directory/"updates.jsonl").read_bytes().splitlines()]
    check(len(updates) == STEPS[-1], "number of updates")
    for i, u in enumerate(updates, 1):
        expect(u, step=i, lr=.001)
    with gzip.open(directory/"inputs.jsonl.gz", "rt") as h:
        ce = np.array([json.loads(line)["ce"] for line in h])
    examples = rows * (1536 // len(rows))
    strata = np.array([stratum(r) for r in examples])
    for lo, hi in [(s-W,s) for s in STEPS[1:]] + [(180,192), (0,192)]:
        interval = slice(lo*8, hi*8)
        base = dict(start=lo+1, end=hi)
        tables["windows"].append({**base, **summarize(ce[interval], strata[interval], updates[lo:hi])})
        for result in losses(ce[interval], strata[interval]):
            tables["strata"].append({**base, **result})
    return {(i//len(rows),r["group_id"]): x for i,(r,x) in
            enumerate(zip(examples, ce, strict=True))}, updates


def pair(arms, strata, tables, feature):
    for a, b in PAIRS:
        if a not in arms:
            continue
        base = dict(feature=feature, target=a, reference=b)
        (x, path_x), (y, path_y) = arms[a], arms[b]
        check(x.keys() == y.keys(), "item pairing")
        delta = np.array([x[k]-y[k] for k in x])
        for result in losses(delta, np.array([strata[gid] for _,gid in x])):
            tables["paired"].append({**base, **result})
        for step, channels in path_x.items():
            for channel, drift in channels.items():
                tables["geometry"].append(dict(**base, step=step, channel=channel,
                                              **compare(drift, path_y[step][channel])))


def cross_window(inputs, size=W*8):
    """Compare each object under both features at the same two presentation steps."""
    peak, delta = inputs["v_peak"], inputs["v_delta"]
    mixed, fresh = PAIRS[0]
    for tag in (mixed, fresh):
        check(list(peak[tag]) == list(delta[tag]), "feature order mismatch")
    check(peak[mixed].keys() == peak[fresh].keys(), "cross-window item pairing")
    keys = list(peak[mixed])
    mixed_window = np.arange(len(keys)) // size + 1
    rank = {k:i for i,k in enumerate(peak[fresh])}
    fresh_window = np.array([rank[k]//size + 1 for k in keys])
    change = np.array([(peak[mixed][k]-peak[fresh][k]) - (delta[mixed][k]-delta[fresh][k])
                       for k in keys])
    for i in sorted(set(mixed_window)):
        for j in sorted(set(fresh_window)):
            selected = change[(mixed_window == i) & (fresh_window == j)]
            if len(selected):
                yield dict(mixed_window=i, fresh_window=j, n=len(selected), ce=selected.mean(),
                           **dict(zip(FIELDS[:3], selected.mean(0), strict=True)))


def run(out):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and __debug__, "CPU-only")
    check(out.resolve().parent == (ROOT/"scores").resolve() and
          out.name.startswith("tune-dynamics-"), "dedicated scores directory")
    out.mkdir()
    source = REGISTER.parent/"tune_order_train.csv"
    check(digest(source) == LOCK, "training index")
    panels = order.training_panels(ROOT)
    for r in panels["tune_plus_1536"]:
        q = r["questions"]["vis"]
        expected = "Yes" if r["visibility"] == "visible" else "No"
        check(sorted(q["option_ids"].values()) == ["No", "Yes"] and
              q["option_ids"][q["letters"][q["target"]]] == expected, "binary target")
    strata = {r["group_id"]: stratum(r) for r in panels["tune_plus_1536"]}
    tables = {k:[] for k in ("windows", "strata", "channels", "paired", "geometry", "last_step")}
    receipts, inputs = {}, {}
    with source.open() as f:
        rows = list(csv.DictReader(f))
    for feature in ("v_peak", "v_delta", "map"):
        arms, raw, signatures = {}, {}, {}
        for row in rows:
            if feature != row["feature"]:
                continue
            tag = row["tag"]
            directory = ROOT/"runs"/row["run"]
            receipts[row["run"]] = locked(directory, row)
            raw[tag], audit, signatures[tag] = order.observe(directory, tag, feature, panels)
            check({k:str(v) for k,v in audit.items()} == row, "index row mismatch")
            per_arm = {k:[] for k in ("channels", "windows", "strata", "last_step")}
            items, updates = online(directory, panels[row["panel"]], per_arm)
            paths = snapshots(directory, row, updates, per_arm)
            arms[tag] = items, paths
            for name, records in per_arm.items():
                tables[name].extend(dict(feature=feature, tag=tag, **v) for v in records)
            print(feature, tag, directory.name, flush=True)
        order.confirm(signatures, raw)
        pair(arms, strata, tables, feature)
        if feature != "map":
            inputs[feature] = {k:arms[k][0] for k in PAIRS[0]}
    check(len(receipts) == len(rows) == 14, "training runs")
    tables["cross_window"] = list(cross_window(inputs))
    check(sum(r["n"] for r in tables["cross_window"]) == 1536, "cell coverage")
    outputs = {}
    for name, data in tables.items():
        path = out/(name+".csv")
        with path.open("x") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        outputs[path.name] = digest(path)
    sources = {p.name:digest(p) for p in Path(__file__).parent.glob("*.py")
               if "lt."+p.stem in sys.modules or p == Path(__file__)}
    summary = dict(command=sys.orig_argv, affinity=sorted(os.sched_getaffinity(0)),
                   python=sys.version, torch=torch.__version__, numpy=np.__version__,
                   training_index=LOCK, evidence=receipts, inputs=order.PANELS,
                   sources=sources, outputs=outputs)
    with (out/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False, sort_keys=True)
    print(out, digest(out/"summary.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
