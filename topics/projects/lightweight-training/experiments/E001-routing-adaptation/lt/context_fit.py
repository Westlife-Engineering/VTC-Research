"""K8b. Frozen training-set alignment at decoder block 14, with a real half-write control."""
import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

from . import core_context, hidden_delta as delta, hidden_reference as ref
from .host import tensor_hash
from .learn import frozen_init, inputs, model_hash, stream
from .locks import ROOT, digest, disk
from .score_io import check
from .worker import SINGLES, dump, note, put

VERSION = "context-fit-v1"
AUDIT = ROOT / "scores/hidden-delta-train-20261228T062105Z-gpu41-164862c2-6c94-4dd4-8fb7-0e35c7727c07/summary.json"
SHA = "900b5bdff5e11633d085e98bdba0d3a524068eaf20dbd8c2e11ca25eec46a99c"
N = 384
GAINS = (1., .5)
PARTS = ("total", "common", "spatial")


def validate(c):
    """Bind both parents to the accepted training audit, including the actual step-48 state."""
    check(digest(AUDIT) == SHA and c["fit_mode"] in delta.TARGETS, "K8b parent audit")
    audit = json.loads(AUDIT.read_bytes())
    mode = c["fit_mode"]
    old = audit["training"][mode]
    d = ROOT / "runs" / old["run"]
    check(digest(d/"config.json") == old["config"] and digest(d/"evidence.json") == old["evidence"],
          "K8b training parent")
    train = json.loads((d/"config.json").read_bytes())
    delta.validate(train)
    state = old["states"]["48"]
    expected = dict(train, action="prepare", label="K8b-"+mode, context_fit=VERSION, fit_mode=mode,
                    parents=[audit["reference"]["run"], d.name], init=str(d/"step-00048.pt"),
                    init_sha256=state["checkpoint"])
    for k in ("delta_version", "hidden_delta", "lr", "objects_per_step", "save_steps"):
        del expected[k]
    for k in ("source_dir", "source_hash", "commit", "soft_limit"):
        expected[k] = c[k]
    check(c == expected and c["soft_limit"] <= 1580 and digest(c["init"]) == c["init_sha256"],
          "K8b scope, checkpoint or protocol drift")
    # Only the eval path restores both trained projections, never the training initializer.
    deploy = dict(c, action="eval")
    core_context.validate(deploy)
    return train, deploy, state["weights"]


def endpoint(host, deploy, weights):
    model = frozen_init(deploy, host).eval().requires_grad_(False)
    check(model_hash(model) == weights and not any(p.requires_grad for p in model.parameters()),
          "K8b model restore")
    return model


def layout(meta):
    core = meta["short"][-1]["idx"]
    keys = sorted(set(meta["long"][-1]["idx"]) - set(core))
    check(len(keys) == 48 and core == sorted(set(core)) and len(core) == 16, "K8b coordinates")
    return keys, sum(i < keys[0] for i in core)


@torch.no_grad()
def example(host, row, deploy, model, meta, teacher, first):
    routes = host.images(row, [0], must_hit=True)
    support, query = inputs(routes, "wide", 16, deploy, model)
    keys, blind = layout(meta)
    ctx = query["meta"]["core_context"]
    write = query["extra"]
    questions = [row["questions"][k] for k in SINGLES]
    check(ctx["keys"] == keys and ctx["control"] == "aligned" and not write[:blind].count_nonzero()
          and all(tensor_hash(x["z"]) == t["feature_sha256"] and x["idx"].tolist() == t["idx"]
                  for x, t in zip((support, query), meta["short"], strict=True))
          and [q["question_id"] for q in questions] == meta["qids"], "K8b layout or identity")
    loc = meta["short_pack"]
    indices = torch.arange(*loc["spans"][-1], device=host.device)
    traces, states = [], []
    for gain in (0., *GAINS):
        slots = [support, dict(query, extra=write*gain)]
        packed = [host.pack(slots, q, model) for q in questions]
        trace = ref.packed_trace(packed)
        trace["spans"] = [list(s) for s in trace["spans"]]
        check(all(trace[k] == loc[k] for k in ("lengths", "spans", "positions"))
              and (gain or trace["embedded"] == loc["embedded"]), "K8b packed input drift")
        if not gain and not first:
            continue
        with ref.capture(host.lm.layers, indices) as hidden:
            logits = host.logits(packed)
        h = hidden[ref.TARGET].cpu()
        check(torch.equal(h, h[:1].expand_as(h)) and torch.equal(h[:, :blind], teacher[0, :, :blind])
              and torch.isfinite(h).all(), "K8b question spread or inaccessible prefix changed")
        if not gain:
            check(torch.equal(h, teacher[0]) and tensor_hash(logits) == meta["logits"]["short"],
                  "K8b zero replay")
        else:
            states.append(h[0])
        traces.append(dict(gain=gain, hidden=tensor_hash(h), logits=tensor_hash(logits),
                           embedded=trace["embedded"], write=tensor_hash(slots[-1]["extra"])))
    return dict(group=row["group_id"], view=row["view_id"], questions=meta["qids"],
                support=meta["support"], blind=blind, donor=ctx["donor_sha256"],
                attention=ctx["attention_sha256"], traces=traces), torch.stack(states)


@torch.no_grad()
def freeze(host, rows, c, out, start):
    train, deploy, weights = validate(c)
    disk(128 << 20)
    bank, metas, energy = delta.reference(train, rows, stream(rows, train))
    model = endpoint(host, deploy, weights)
    cache = torch.empty(N, len(GAINS), 16, 3584, dtype=torch.bfloat16)
    with gzip.open(out/"fit.jsonl.gz", "xt", compresslevel=1) as f:
        for i, row in enumerate(rows):
            if time.monotonic()-start >= c["soft_limit"]:
                return dict(complete=False, processed=i, weights=weights)
            info, cache[i] = example(host, row, deploy, model, metas[i], bank[i], i == 0)
            dump(f, info)
            if i == 0 or (i+1) % 32 == 0:
                note(processed=i+1, elapsed=time.monotonic()-start, mode=c["fit_mode"])
    check(host.hits == 2*N and host.writes == 0 and model_hash(model) == weights, "K8b cache or weight")
    with (out/"fit.pt").open("xb") as f:
        torch.save(cache, f)
    return dict(complete=True, processed=N, weights=weights, model_hash=weights, block=ref.TARGET,
                gains=list(GAINS), mode=c["fit_mode"], energy=energy, student_calls=2*N+1,
                teacher_calls=0, training_audit=SHA, tensor_sha256=tensor_hash(cache))


# CPU audit starts here. Fit one scalar across all objects outside a product.
def moments(d, u, v, blind):
    check(d.shape == u.shape == v.shape and d.ndim == 2 and len(d) == 16 and 0 <= blind <= 16,
          "K8b contrast dimensions")
    x = torch.stack((d, u, v)).double()
    check(torch.isfinite(x).all() and not x[:, :blind].count_nonzero(), "K8b nonfinite or blind movement")
    common = x.mean(dim=1, keepdim=True).expand_as(x)

    def dot(a, b):
        return float((a*b).sum(-1).mean())

    result = {}
    for name, (a, b, h) in zip(PARTS, (x, common, x-common), strict=True):
        shifted = torch.cat((a[:blind], a[blind:].roll(1, dims=0)))
        err = h-.5*b
        result[name] = dict(d2=dot(a,a), u2=dot(b,b), dot=dot(a,b),
                            v2=dot(h,h), half_dot=dot(a,h), nonlinear=dot(err,err),
                            perm_dot=dot(a[list(delta.permutation())], b), shift_dot=dot(shifted,b))
    for k, value in result["total"].items():
        check(math.isclose(value, result["common"][k]+result["spatial"][k], abs_tol=1e-12),
              "K8b decomposition")
    return result


def aggregate(items):
    sums = {k:math.fsum(x[k] for x in items) for k in ("d2","u2","dot","v2","half_dot","nonlinear",
                                                        "perm_dot","shift_dot")}
    d, u, dot = sums["d2"], sums["u2"], sums["dot"]
    check(d > 0, "K8b zero target energy")
    def error(x, a):
        return x["d2"] + a*a*x["u2"] - 2*a*x["dot"]
    def fitted(k, positive):
        return math.fsum(error(x, max(0, x[k]) if positive else x[k]) for x in items) / d
    return dict(n=len(items), **{k:t/len(items) for k,t in sums.items()},
                cosine=dot/math.sqrt(d*u) if u else None, zero=1., raw=error(sums, 1.)/d,
                half_linear=error(sums, .5)/d, half_actual=(d+sums["v2"]-2*sums["half_dot"])/d,
                relative_nonlinear=4*sums["nonlinear"]/u if u else None,
                cv=fitted("alpha", True), cv_signed=fitted("alpha", False),
                cv_shared=fitted("shared", True), cv_shared_signed=fitted("shared", False),
                min_alpha=min(x["alpha"] for x in items), max_alpha=max(x["alpha"] for x in items))


def crossfit(records):
    products = sorted({x["product"] for x in records})
    check(len(products) >= 2, "K8b need multiple products")
    folds, totals = [], []
    for part in PARTS:
        items = [x for x in records if x["part"] == part]
        for p in products:
            other = [x for x in items if x["product"] != p]
            held = [x for x in items if x["product"] == p]
            den = math.fsum(x["u2"] for x in other)
            a = math.fsum(x["dot"] for x in other)/den if den else 0.
            for x in held:
                x["alpha"] = a
            if part == "total":
                for x in records:
                    if x["product"] == p:
                        x["shared"] = a
            folds.append(dict(product=p, part=part, trained=len(other), **aggregate(held)))
        totals.append(dict(part=part, **aggregate(items)))
    return folds, totals


def verify_trace(item, h, teacher, meta, source, first):
    keys, blind = layout(meta)
    ctx = source["slots"][-1]["meta"]["core_context"]
    check(item["group"] == meta["group"] and item["view"] == meta["view"] == source["view_id"]
          and item["support"] == meta["support"] and item["questions"] == meta["qids"]
          and item["donor"] == ctx["donor_sha256"] and keys == ctx["keys"] and item["blind"] == blind,
          "K8b row pairing")
    traces = item["traces"]
    if first:
        zero, *traces = traces
        check(zero["gain"] == 0 and zero["hidden"] == tensor_hash(teacher[0])
              and zero["logits"] == meta["logits"]["short"] and zero["embedded"] == meta["short_pack"]["embedded"]
              and len(zero["write"]) == 64, "K8b zero control")
    for t, gain, state in zip(traces, GAINS, h, strict=True):
        check(t["gain"] == gain and t["hidden"] == tensor_hash(state.expand(3,-1,-1)), "K8b student hash")
    check(torch.equal(teacher, teacher[:,:1].expand_as(teacher)), "K8b teacher questions")
    x = torch.cat((teacher[:,0], h)).double()
    short, core, opened, full, half = x/x.norm(dim=-1, keepdim=True)
    return moments(opened-core, full-short, half-short, blind)


def audit(runs, out):
    from hashlib import sha256
    from .data import load_rows
    from .swap_brief import receipt
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "K8b CPU only")
    path = ROOT/"manifests/tune.jsonl"
    check(digest(path) == ref.TUNE and digest(AUDIT) == SHA, "K8b sources")
    rows = load_rows(path)
    accepted = json.loads(AUDIT.read_bytes())
    check(len(rows) == len({r["group_id"] for r in rows}) == N
          and list(delta.permutation()) == accepted["permutation"], "K8b panel")
    tables = dict(objects=[], folds=[], summary=[])
    pins = {}
    for d in runs:
        check(d == ROOT/"runs"/d.name and not d.is_symlink(), "K8b noncanonical run")
        c, ledger, info = receipt(d, "prepare")
        train, _, weights = validate(c)
        mode = c["fit_mode"]
        check(mode not in pins and info["label"] == c["label"], "K8b duplicate or mislabeled run")
        src = Path(c["source_dir"])
        hashes = json.loads((src/"sha256.json").read_bytes())
        check(digest(src/"sha256.json") == c["source_hash"] and all(
            digest(src/f) == hashes[f] for f in ("lt/context_fit.py","lt/worker.py","lt/learn.py",
              "lt/hidden_reference.py","lt/hidden_delta.py","lt/core_context.py","lt/host.py","configs/k8b.json")),
              "K8b source snapshot")
        code = (src/"lt/context_fit.py").read_bytes().split(b"# CPU audit starts here")[0].rstrip()+b"\n"
        check(sha256(code).hexdigest() == "3894cf7ec1f68496e059460946b4ac65320c0fd85a2232022a8257b7f30a68cf",
              "K8b unknown worker")
        files = {f:digest(d/f) for f in ("fit.pt","fit.jsonl.gz","result.json","request.json","exit.json","config.json")}
        check(all(ledger[f]["sha256"] == h for f,h in files.items()), "K8b evidence")
        if not pins:
            bank, metas, energy = delta.reference(train, rows, stream(rows, train))
            check(sum(layout(m)[1] for m in metas) == 88, "K8b blind count")
        res = json.loads((d/"result.json").read_bytes())
        cache = torch.load(d/"fit.pt", weights_only=True, map_location="cpu", mmap=True)
        check(cache.shape == (N,2,16,3584) and cache.dtype == torch.bfloat16
              and res["tensor_sha256"] == tensor_hash(cache) and res["items"] == res["processed"] == N
              and res["complete"] and res["block"] == 13 and res["gains"] == list(GAINS)
              and res["student_calls"] == 2*N+1 and res["teacher_calls"] == res["cache_writes"] == 0
              and res["cache_hits"] == 2*N and res["training_audit"] == SHA and res["mode"] == mode
              and res["weights"] == res["model_hash"] == weights and res["energy"] == energy, "K8b result")
        old = accepted["training"][mode]
        inputs_path = ROOT/"runs"/old["run"]/"inputs.jsonl.gz"
        check(digest(inputs_path) == old["hashes"]["inputs.jsonl.gz"], "K8b input ledger")
        records = []
        with gzip.open(d/"fit.jsonl.gz","rt") as trace, gzip.open(inputs_path,"rt") as source:
            for i, (row, line, prev) in enumerate(zip(rows,trace,source,strict=True)):
                t = json.loads(line)
                stats = verify_trace(t, cache[i], bank[i], metas[i], json.loads(prev), i == 0)
                for p, values in stats.items():
                    records.append(dict(group=t["group"], product=row["category"], blind=t["blind"], part=p, **values))
        folds, totals = crossfit(records)
        check(all(math.isclose(x["d2"], accepted["mean_targets"]["delta" if x["part"] == "total" else x["part"]],
                               abs_tol=1e-12) for x in totals), "K8b reference energy")
        for k, data in zip(tables, (records,folds,totals), strict=True):
            tables[k].extend(dict(mode=mode, **x) for x in data)
        pins[mode] = dict(**info, weights=weights, source=c["source_hash"], files=files)
        note(mode=mode, raw=totals[0]["raw"], cv=totals[0]["cv"], half_actual=totals[0]["half_actual"])
    check(set(pins) == set(delta.TARGETS), "K8b arm coverage")
    outputs = {}
    for k, data in tables.items():
        file = out/(k+".csv")
        with file.open("x", newline="") as f:
            w = csv.DictWriter(f, list(data[0]))
            w.writeheader()
            w.writerows(data)
        outputs[file.name] = digest(file)
    put(out, "summary.json", dict(version=VERSION, runs=pins, outputs=outputs, training_audit=SHA,
        command=sys.orig_argv, cpus=sorted(os.sched_getaffinity(0)), code=digest(__file__),
        reference=accepted["reference"], permutation=accepted["permutation"], tune=ref.TUNE,
        groups=N, blind_positions=88, products=len({r["category"] for r in rows})))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs=8, type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    try:
        audit(args.runs, args.out)
    except Exception as e:
        put(args.out, "failure.json", dict(error=repr(e), command=sys.orig_argv))
        raise
