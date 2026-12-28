"""A6 training-only audit of matched A1 prefixes and A2/A6 extensions on gpu41."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, median
import sys

import torch

from .continuation import protocol
from .exposure_audit import LOCKS, expect, read
from .host import Adapter, tensor_hash
from .locks import REAL, REVISION, ROOT, digest
from .pretrain_summary import chain
from .records import EXP, REGISTER, RUNS, new
from .score_io import FIELDS, check, load_manifest, unique_keys
from .tune_prefix import state_hash


TRAIN = {"warm": 768, "a2_original_3072": 3072}
PARAMS = {"m128": 921216, "m512": 3674112, "m1536": 11015168, "t320": 3694720}
ROUTES = ["global", "div", "pool"]
LR = 0.0001
A6 = "cecdd8d5a42c16a40ee49bb0eb7c4d08e55e543ef75d916d2cbc4cb10dec846f"
HOST = "d5ae6d047eb43b626580d2cf82cfdd9ac681711b8f00a7e3ec7d37bf20abfcb9"
ENV = "eeaba959fe56e30c4abdb4bbd8db245087e20cda47df45c6392eeecf75f16f14"
METRICS = ("step", "ce", "lr", "grad", "up", "down")


def cases(preflight):
    names = {"A1-"+arch: (arch, "warm") for arch in PARAMS}
    for mode in ("original", "repeat"):
        names["A2-"+mode] = ("m512", mode)
        if not preflight:
            for arch in ("m128", "m1536", "t320"):
                names[f"A6-{mode}-{arch}"] = (arch, mode)
    return names


def registered(names):
    found = {}
    for p in REGISTER.glob("*.json"):
        rec = read(p)
        name = rec.get("label")
        if name in names and rec["status"] == "passed":
            check(name not in found and p.stem == rec["run_id"], "ambiguous training label "+name)
            found[name] = RUNS/p.stem
    check(set(names) == set(found), "missing registered labels "+str(sorted(set(names)-set(found))))
    return [found[name] for name in names]


def training():
    panels = {}
    for name, size in TRAIN.items():
        files = []
        rows, _, meta = load_manifest(ROOT/"manifests"/(name+".jsonl"), FIELDS[:3], files)
        expect(files[0], sha256=LOCKS[name])
        expect(meta, groups=size, views=size, objects=size, questions=3*size, role="train")
        for j in range(0, size, 8):
            check(Counter(r["visibility"] for r in rows[j:j+8]) ==
                  Counter(normal=2, visible=4, invisible=2), "unbalanced training step")
        panels[name] = rows
    check(panels["warm"] == panels["a2_original_3072"][:768], "warm prefix changed")
    return panels


def config(c, label, arch, mode):
    panel = "a2_original_3072" if mode == "original" else "warm"
    save = [96, 192, 288, 384] if mode != "warm" else [96]
    if not label.startswith("A2-"):
        save = [24, 48] + save
    fields = dict(action="train", label=label, arch=arch, model_revision=REVISION,
                  dataset_revision=REAL, env_hash=ENV, precision="BF16 host / FP32 adapter",
                  attention="sdpa", start=0, stop=None, stride=1, seed=42, side=448, taps=[16],
                  slots=[0], ref_k=[16], k=64, routes=ROUTES, fields=list(FIELDS[:3]),
                  objects_per_step=8, lr=LR, deterministic=True, panels=[panel],
                  manifests={str(ROOT/"manifests"/(panel+".jsonl")): LOCKS[panel]},
                  require_cache=label != "A2-original", save_steps=save)
    expect(c, **fields)
    allowed = {"commit", "parents", "source_dir", "source_hash", "soft_limit", "timeout_seconds",
               "epochs", "resume", "resume_sha256"}
    unknown = c.keys()-fields.keys()-allowed
    check(not unknown, "unexpected training options "+str(sorted(unknown)))
    check(c.get("epochs", 1) == (4 if mode == "repeat" else 1), "epochs")
    return panel, [0, *save]


def source(c):
    src = Path(c["source_dir"])
    check(digest(src/"sha256.json") == c["source_hash"], "source index")
    index = read(src/"sha256.json")
    if c["label"].startswith("A6-"):
        check(index["configs/a6-train.json"] == digest(src/"configs/a6-train.json") == A6, "A6 spec")
        spec = read(src/"configs/a6-train.json")
        job, = [v for v in spec["jobs"] if v["label"] == c["label"]]
        expect(c, **spec["common"])
        expect(c, **{k: v for k, v in job.items() if k != "parents"})
        check(set(job["parents"]) <= set(c["parents"]), "A6 parent links")
    # The worker snapshots differ. Check the relevant source invariants on each recorded version.
    evidence = {
        "host": (".eval().requires_grad_(False)", "i == len(slots)-1"),
        "learn": ("assert all(p.grad is None for p in host.model.parameters())",
                  "assert versions == [p._version for p in host.model.parameters()]",
                  "ce = task_ce(logits, examples)", "(loss/n_obj).backward()", "loss = ce.mean()"),
        "worker": ("torch.optim.AdamW(", "weight_decay=0.", "LambdaLR(opt, lambda _: 1.)",
                   "losses.append(-vals.log_softmax(-1)[question['target']])"),
        "routes": (),
    }
    for module, checks in evidence.items():
        name = f"lt/{module}.py"
        path = src/name
        check(digest(path) == index[name], "training source "+name)
        text = path.read_text()
        check(all(key in text for key in checks), "review changed training path "+name)


def receipt(d, c, complete):
    path = REGISTER/(d.name+".json")
    reg = read(path)
    status = "passed" if complete else "incomplete"
    expect(reg, experiment_id="E001", label=c["label"], action="train", run_id=d.name,
           artifact_uri=str(d), status=status, model_revision=REVISION, dataset_revision=REAL,
           parent_run_ids=c["parents"], config_hash=digest(d/"config.json"), environment=ENV,
           snapshot_uri=c["source_dir"], working_tree_hash=c["source_hash"], git_commit=c["commit"])
    audit = d/"evidence.json"
    expect(reg["evidence"][0], uri=str(audit), sha256=digest(audit))
    ledger = read(audit)
    files = ["config.json", "request.json", "result.json", "exit.json", "stdout.log",
             "inputs.jsonl.gz", "stream.json", "updates.jsonl"]
    if "resume" in c:
        files.append("continuation.json")
    for name in files:
        expect(ledger[name], sha256=digest(d/name))
    req = read(d/"request.json")
    expect(req, config_sha256=reg["config_hash"], command=reg["command"])
    expect(reg["hardware"], host="gpu41", uuid=req["state"]["uuid"], device="NVIDIA GeForce RTX 3090")
    expect(read(d/"exit.json"), status=status, rc=0 if complete else 75)
    log = (d/"stdout.log").read_text().splitlines()
    check(f"Frozen BF16 SDPA host ready {HOST} side 448 taps (16,)" in log, "host lock")
    source(c)
    info = dict(run=d.name, register=digest(path), evidence=digest(audit), config=reg["config_hash"],
                source=c["source_hash"], commit=c["commit"], uuid=reg["hardware"]["uuid"],
                command=req["command"], files={name: ledger[name]["sha256"] for name in files})
    return info, ledger, log


def snapshot(state, arch, step, stream, shapes):
    expect(state, arch=arch, step=step, stream=stream)
    w, opt, sched = (state[k] for k in ("weights", "opt", "scheduler"))
    check(list(w) == list(shapes), "adapter parameters")
    group, = opt["param_groups"]
    indices = list(range(len(w)))
    expect(group, lr=LR, initial_lr=LR, weight_decay=0., betas=(0.9, 0.999), eps=1e-8,
           amsgrad=False, maximize=False, params=indices)
    expect(sched, last_epoch=step, _step_count=step+1, base_lrs=[LR], _last_lr=[LR])
    check(set(opt["state"]) == (set(indices) if step else set()), "optimizer coverage")
    model = sha256()
    second = dict(grad=0., up=0., down=0.)
    for i, (name, p) in enumerate(w.items()):
        check(p.shape == shapes[name] and p.dtype == torch.float32 and torch.isfinite(p).all(),
              "adapter shape or values "+name)
        model.update(name.encode())
        model.update(bytes.fromhex(tensor_hash(p)))
        if step:
            moment = opt["state"][i]
            check(moment["step"].item() == step, "optimizer step")
            for k in ("exp_avg", "exp_avg_sq"):
                t = moment[k]
                check(t.shape == p.shape and t.dtype == p.dtype and torch.isfinite(t).all(), "Adam moments")
            check(moment["exp_avg_sq"].min() >= 0, "Adam variance")
            total = moment["exp_avg_sq"].sum(dtype=torch.float64).item()
            second["grad"] += total
            if name in ("up.weight", "down.weight"):
                second[name.split(".")[0]] = total
        elif name.startswith("up."):
            check(not torch.count_nonzero(p), "nonzero initial residual")
    return dict(weights=model.hexdigest(), opt=state_hash(opt), scheduler=state_hash(sched), second=second)


def verify_norms(second, updates):
    """Cross-check the logged norms against the cumulative AdamW second moment at a save."""
    errors = {}
    for k in ("grad", "up", "down"):
        expected = 0.
        for u in updates:
            expected = .999*expected + .001*u[k]**2
        check(math.isclose(second[k], expected, rel_tol=1e-4), "Adam/log mismatch "+k)
        errors[k] = abs(second[k]/expected - 1) if expected else 0.
    return errors


def checkpoints(d, arch, start, end, stream, ledger, log):
    with torch.device("meta"):
        shapes = {k: v.shape for k, v in Adapter(arch).state_dict().items()}
    check(sum(s.numel() for s in shapes.values()) == PARAMS[arch], "trainable count")
    saved = {}
    for line in log:
        if not line.startswith('{"saved"'):
            continue
        event = json.loads(line)
        name = event["saved"]
        check(re.fullmatch(r"step-\d{5}\.pt", name), "checkpoint name")
        step = int(name[5:10])
        check(start <= step <= end and event["sha256"] == ledger[name]["sha256"], "save record")
        if step not in saved:
            check(digest(d/name) == event["sha256"], "checkpoint hash")
            state = torch.load(d/name, map_location="cpu", weights_only=False)
            saved[step] = dict(run=d.name, file=event["sha256"],
                               **snapshot(state, arch, step, stream, shapes))
            del state
        expect(saved[step], weights=event["model"])
    return saved


def presentation(row, i, epoch, route):
    return dict(i=i, epoch=epoch, route=route, k=64, view_id=row["view_id"],
                supports=row["support_view_ids"][:1],
                qids=[row["questions"][f]["question_id"] for f in FIELDS[:3]])


def observed(item, expected, step):
    expect(item, step=step, **expected)
    check(set(item)-set(expected) == {"step", "ce", "lengths", "slots"}, "extra inputs")
    check(len(item["lengths"]) == 3 and min(item["lengths"]) > 80, "prompt length")
    ce = item["ce"]
    check(len(ce) == 3 and all(math.isfinite(x) and x >= 0 for x in ce), "per-question CE")
    for slot, name, k in zip(item["slots"], ("pool", expected["route"]), (16, 64), strict=True):
        expect(slot["meta"], name=name, k=k, hw=[16, 16])
        check(set(slot) == {"idx", "sources", "meta", "feature_sha256"} and
              re.fullmatch("[a-f0-9]{64}", slot["feature_sha256"]), "visual evidence")
        ids = slot["idx"]
        check(len(set(ids)) == len(ids) == k and min(ids) >= 0 and max(ids) < 256, "visual budget")
        groups = slot["sources"]
        if name == "pool":
            check([s[0] for s in groups] == ids and sorted(x for s in groups for x in s) == list(range(256))
                  and all(len(s) == 256//k for s in groups), "pool sources")
        else:
            check(groups == [[i] for i in ids], "selection sources")
    return state_hash([item["slots"], item["lengths"], item["qids"], item["supports"]]), ce


def update(u, step, losses):
    expect(u, step=step, lr=LR)
    check(len(losses) == 8 and math.isclose(fmean(map(fmean, losses)), u["ce"], rel_tol=1e-5,
                                           abs_tol=1e-6), "step CE")
    g, up, down = u["grad"], u["up"], u["down"]
    check(all(map(math.isfinite, (g, up, down))) and up > 0 and down >= 0 and
          g*(1+1e-5) >= math.hypot(up, down), "gradient norm")
    check(step != 1 or down == 0, "first down gradient")
    return {k: u[k] for k in METRICS}


def segment(updates, losses, start, stop):
    part = updates[start:stop]
    summary = dict(start=start+1, end=stop, presentations=8*len(part), labels=24*len(part),
                   ce=fmean(u["ce"] for u in part),
                   down_zeros=sum(u["step"] > 1 and u["down"] == 0 for u in part))
    for f, vals in zip(FIELDS[:3], zip(*losses[start*8:stop*8], strict=True), strict=True):
        summary["ce_"+f] = fmean(vals)
    for k in ("grad", "up", "down"):
        mid = median(u[k] for u in part)
        peak = max(part, key=lambda u: u[k])
        summary.update({k+"_median": mid, k+"_max": peak[k], k+"_step": peak["step"],
                        k+"_flags": " ".join(str(u["step"]) for u in part if u[k] > 10*mid)})
    return summary


def events(d, rows, stream, start, end, raw, losses, updates):
    actual = Counter()
    durations = []
    with gzip.open(d/"inputs.jsonl.gz", "rt") as h:
        for j, line in zip(range(start*8, end*8), h, strict=True):
            epoch, i = divmod(j, len(rows))
            route = ROUTES[j % len(ROUTES)]
            item = presentation(rows[i], i, epoch, route)
            check(item == stream[j], f"stream order {j}")
            fingerprint, ce = observed(json.loads(line, object_pairs_hook=unique_keys), item, j//8)
            if epoch:
                check(raw[i] == fingerprint, "repeated input changed")
            raw.append(fingerprint)
            losses.append(ce)
            actual[route] += 1
    with (d/"updates.jsonl").open() as h:
        for i, line in zip(range(start, end), h, strict=True):
            u = json.loads(line, object_pairs_hook=unique_keys)
            updates.append(update(u, i+1, losses[8*i:8*i+8]))
            check(0 < u["seconds"] < 1740, "update time")
            durations.append(u["seconds"])
    return actual, durations


def inspect_run(d, label, arch, mode, panels):
    cfg = read(d/"config.json")
    panel, required = config(cfg, label, arch, mode)
    rows = panels[panel]
    total = required[-1]
    raw, losses, updates, runs, durations, saved = [], [], [], [], [], {}
    stream = read(d/"stream.json")
    sid = digest(d/"stream.json")
    check(len(stream) == total*8, "training exposure")
    for part in chain(d):
        c = read(part/"config.json")
        check(protocol(c) == protocol(cfg) and digest(part/"stream.json") == sid, "resume protocol")
        info, ledger, log = receipt(part, c, part == d)
        result = read(part/"result.json")
        start, end = len(updates), result["step"]
        expect(result, arch=arch, trainable=PARAMS[arch], initial_step=start, total_steps=total,
               complete=part == d, items=len(rows), stream=sid, teacher_calls=0)
        check(start < end <= total and (end == total) == (part == d), "training coverage")
        if start:
            resume = read(part/"continuation.json")
            expect(resume, parent=runs[-1]["run"], model=saved[start]["weights"],
                   step=start, checkpoint=saved[start]["file"])
            check(len(resume["checks"]) == 7 and all(resume["checks"].values()), "restored state")
        batch, seconds = events(part, rows, stream, start, end, raw, losses, updates)
        expect(result, training_routes=dict(batch))
        if c["require_cache"]:
            expect(result, cache_writes=0)
        check(math.isclose(result["mean_ce"], fmean(u["ce"] for u in updates[start:])), "mean CE")
        saved.update(checkpoints(part, arch, start, end, sid, ledger, log))
        expect(saved[end], weights=result["model_hash"])
        initial, = [json.loads(line) for line in log if line.startswith('{"arch":')]
        expect(initial, arch=arch, trainable=PARAMS[arch], stream=sid, initial=saved[start]["weights"],
               initial_step=start, total=total, lr=LR)
        runs.append(dict(info, **{k: result[k] for k in ("cache_hits", "cache_writes", "optimizer_s",
                                                         "wall_s", "peak_bytes", "step")}))
        durations.extend(seconds)
    check(set(required) <= set(saved) and len(updates) == total, "incomplete checkpoints")
    check(len(set(v["weights"] for v in saved.values())) == len(saved), "unchanged weights")
    for step, state in saved.items():
        state["relative_errors"] = verify_norms(state["second"], updates[:step])
    check(len(set(raw)) == len(rows), "distinct inputs")
    exposure = Counter(qid for item in stream for qid in item["qids"])
    check(len(exposure) == 3*len(rows) and set(exposure.values()) == {total*8//len(rows)},
          "label exposure")
    by_step = [dict(label=label, **u, seconds=seconds)
               for u, seconds in zip(updates, durations, strict=True)]
    segments = []
    windows = [(i, i+24) for i in range(0, 96, 24)] + [(i, i+96) for i in range(0, total, 96)]
    for start, end in windows:
        counts = Counter(s["route"] for s in stream[start*8:end*8])
        check(counts == Counter({k: (end-start)*8//3 for k in ROUTES}), "route counts")
        segments.append(dict(label=label, arch=arch, mode=mode, trainable=PARAMS[arch],
                             **segment(updates, losses, start, end),
                             unique_to_date=min(end*8, len(rows)), each_route=counts["global"],
                             lr=LR, update_seconds=sum(durations[start:end]),
                             peak_bytes=max(r["peak_bytes"] for r in runs),
                             wall_s=sum(r["wall_s"] for r in runs),
                             optimizer_s=sum(r["optimizer_s"] for r in runs)))
    summary = dict(arch=arch, mode=mode, panel=panel, stream=sid, steps=total, unique=len(rows),
                   presentations=total*8, labels=sum(exposure.values()), unique_labels=len(exposure),
                   label_counts=state_hash(exposure),
                   inputs=state_hash(raw), first_ce=state_hash(losses[:8]),
                   prefix_inputs=state_hash(raw[:768]), prefix_ce=state_hash(losses[:768]),
                   prefix_updates=state_hash(updates[:96]), saved=saved, runs=runs)
    return summary, by_step, segments


def compare(reports):
    keys = ("prefix_inputs", "first_ce")
    for key in keys:
        check(len({r[key] for r in reports.values()}) == 1, "shared "+key)
    for name, r in reports.items():
        arch, mode = r["arch"], r["mode"]
        if mode == "warm":
            continue
        a1 = reports["A1-"+arch]
        a2 = reports["A2-"+mode]
        for key in ("inputs", "stream", "label_counts"):
            check(r[key] == a2[key], f"full {key} {name}")
        for key in ("prefix_ce", "prefix_updates"):
            check(r[key] == a1[key], f"{name} {key}")
        steps = [0, 96] if arch == "m512" else [0, 24, 48, 96]
        for step in steps:
            for key in ("weights", "opt", "scheduler"):
                check(r["saved"][step][key] == a1["saved"][step][key], f"{name} {key} at {step}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "" and __debug__, "CPU-only audit")
    check(a.out.resolve().parent == (ROOT/"scores").resolve() and not a.out.exists(), "new scores dir")
    check(digest(EXP/"configs/a6-train.json") == A6, "A6 configuration")
    check(digest(ROOT/"provenance/model.json") == HOST and digest(ROOT/"provenance/pip.freeze") == ENV,
          "host/environment receipt")
    panels = training()
    names = cases(a.preflight)
    reports, steps, segments = {}, [], []
    for label, d in zip(names, registered(names), strict=True):
        print("checking", label, d.name, flush=True)
        reports[label], u, v = inspect_run(d, label, *names[label], panels)
        steps.extend(u)
        segments.extend(v)
    compare(reports)
    a.out.mkdir()
    outputs = {}
    for filename, rows in (("updates.csv", steps), ("segments.csv", segments)):
        with (a.out/filename).open("x", newline="") as h:
            writer = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        outputs[filename] = digest(a.out/filename)
    new(a.out/"summary.json", dict(preflight=a.preflight, argv=sys.argv, script=digest(__file__),
                                  config=A6, model=HOST, environment=ENV, runs=reports, outputs=outputs,
                                  manifests={name: LOCKS[name] for name in TRAIN}))
    print("verified", len(names), "trajectories", a.out, digest(a.out/"summary.json"))


if __name__ == "__main__":
    main()
