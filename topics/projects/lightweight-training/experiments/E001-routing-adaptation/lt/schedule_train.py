"""A8. Only the original 3,072 training objects, with an optional read-only fork."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
import torch

from . import continuation, learn
from .host import slot_info
from .locks import ROOT, digest
from .worker import dump, note, optimizer, put, restore, snapshot, task_ce

# Pin the entire historical evidence index, including stream, inputs, updates and snapshots.
ORIGINAL = {
    "m512": ("20261227T234132Z-gpu41-16b6b35b0376488aa740355a90d62dd8",
             "5c433ba27bc466f92d8d0a39536fbfdd10fb836bae1355dabe4e3a2c61796277"),
    "t320": ("20261228T061046Z-gpu41-78674eeac3a843b9846614273001a9ce",
             "decefa0facc3bb14c6983532ca51373d2ac7d9d52a075c61d7109f44fe699e41"),
}


def rates(c, total):
    """One rate per optimizer call. List offset zero is update 1."""
    peak = c["lr"]
    w, t = c.get("warmup_steps", 0), c.get("tail_steps", 0)
    assert type(w) is type(t) is int and 0 <= w < total and 0 <= t < total
    assert math.isfinite(peak) and peak > 0
    kind = c["schedule"]
    assert kind in ("constant", "tail_cosine", "warm_constant", "warm_cosine")
    assert (w > 0) == kind.startswith("warm_") and (t > 0) == (kind == "tail_cosine")
    decay = total - w if kind == "warm_cosine" else t
    values = [peak * (i/w) for i in range(1, w+1)] + [peak] * (total-w-decay)
    values += [peak * ((1 + math.cos(math.pi*i/decay))/2) for i in range(1, decay+1)]
    return values


def identical(x, y):
    """Compare serialized values, including signed zero, independent of device and storage."""
    if torch.is_tensor(x):
        return (torch.is_tensor(y) and x.dtype == y.dtype and x.shape == y.shape
                and torch.equal(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
                                y.detach().cpu().contiguous().reshape(-1).view(torch.uint8)))
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(identical(x[k], y[k]) for k in x)
    if isinstance(x, (tuple, list)):
        return len(x) == len(y) and all(identical(a, b) for a, b in zip(x, y))
    if isinstance(x, np.ndarray):
        return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    if isinstance(x, float):
        return struct.pack("d", x) == struct.pack("d", y)
    return x == y


def read(path):
    return json.loads(path.read_bytes())


def original(c, order):
    name, sha = ORIGINAL[c["arch"]]
    parent = ROOT/"runs"/name
    assert name in c["parents"] and digest(parent/"evidence.json") == sha
    evidence = read(parent/"evidence.json")
    for f in ("config.json", "stream.json", "updates.jsonl", "inputs.jsonl.gz",
              "result.json", "request.json", "exit.json"):
        assert digest(parent/f) == evidence[f]["sha256"]
    old = read(parent/"config.json")
    assert read(parent/"request.json")["config_sha256"] == evidence["config.json"]["sha256"]
    assert read(parent/"exit.json")["status"] == "passed"
    assert read(parent/"result.json")["complete"] and read(parent/"stream.json") == order
    allowed = {"schedule", "warmup_steps", "tail_steps", "schedule_fork", "schedule_fork_sha256",
               "resume", "resume_sha256", "parents", "source_dir", "source_hash", "commit", "label",
               "lr", "save_steps", "checkpoint_interval", "require_cache", "epochs", "soft_limit"}
    assert {k:v for k,v in c.items() if k not in allowed} == {
        k:v for k,v in old.items() if k not in allowed}
    assert c["require_cache"] is True and c.get("epochs", 1) == 1
    assert 0 < c["soft_limit"] <= 1580 and c["timeout_seconds"] == 1740
    assert c["action"] == "train" and len(order) == 3072 and c["objects_per_step"] == 8
    assert all(digest(p) == h for p,h in c["manifests"].items())
    fork = c.get("schedule_fork")
    if fork:
        assert c["schedule"] in ("constant", "tail_cosine") and c["lr"] == old["lr"]
        assert Path(fork) == parent/"step-00288.pt"
        assert c["schedule_fork_sha256"] == evidence["step-00288.pt"]["sha256"]
        if c["schedule"] == "tail_cosine":
            assert c["tail_steps"] == 96
    else:
        assert "schedule_fork_sha256" not in c
    actual = continuation.inputs(parent, old, order, 0, 384)
    assert actual["routes"] == read(parent/"result.json")["training_routes"]
    return parent, evidence


def checkpoint(parent, evidence, step):
    file = parent/f"step-{step:05d}.pt"
    assert digest(file) == evidence[file.name]["sha256"]
    state = torch.load(file, map_location="cpu", weights_only=False)
    assert state["stream"] == evidence["stream.json"]["sha256"] and state["step"] == step
    assert state["scheduler"]["last_epoch"] == step and state["scheduler"]["_step_count"] == step+1
    group, = state["opt"]["param_groups"]
    assert group["weight_decay"] == 0 and group["lr"] == 1e-4
    assert set(state["opt"]["state"]) == (set(group["params"]) if step else set())
    for v in state["opt"]["state"].values():
        assert v["step"].item() == step and torch.isfinite(v["exp_avg"]).all()
        assert torch.isfinite(v["exp_avg_sq"]).all()
    return state


def apply_update(m, opt, sched, step, lr):
    """Mirror learn.train. Preserve AdamW's state advance even at the zero endpoint."""
    grad = float(torch.nn.utils.clip_grad_norm_(m.parameters(), float("inf"), error_if_nonfinite=True))
    up, down = float(m.up.weight.grad.norm()), float(m.down.weight.grad.norm())
    assert grad > 0 and up > 0
    params = list(m.parameters())
    before = [p.detach().clone() for p in params]
    group, = opt.param_groups
    group["lr"] = lr
    assert sched.last_epoch == step-1
    opt.step()
    sched.step()
    assert sched.last_epoch == step and group["lr"] == lr == sched.get_last_lr()[0]
    norm = math.hypot(*(float(p.norm()) for p in before))
    delta = math.hypot(*(float((p.detach()-v).norm()) for p,v in zip(params,before)))
    assert math.isfinite(norm) and math.isfinite(delta) and (delta > 0) == (lr > 0)
    return dict(lr=lr, grad=grad, up=up, down=down, param_norm=norm,
                update_norm=delta, relative_update=delta/norm)


def save(out, m, opt, sched, step, sid):
    path = out/f"step-{step:05d}.pt"
    assert not path.exists() and not path.with_suffix(".tmp").exists()
    learn.save(out, m, opt, sched, step, sid)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert identical(saved, snapshot(m, opt, sched, step, sid))


def train(host, rows, c, out, start):
    """Independent worker branch for learn.train's per-object Task CE, without global patches."""
    assert __debug__ and out.parent == ROOT/"runs" and out.resolve() == out
    assert all(not (out/f).exists() for f in ("stream.json", "result.json", "inputs.jsonl.gz"))
    assert not host.model.training and all(not p.requires_grad for p in host.model.parameters())
    assert len({r["group_id"] for r in rows}) == len(rows)
    assert all(r["role"] == r["support_role"] == "train" for r in rows)
    order = learn.stream(rows, c)
    parent, evidence = original(c, order)
    put(out, "stream.json", order)
    sid = digest(out/"stream.json")
    assert sid == evidence["stream.json"]["sha256"]
    n = c["objects_per_step"]
    total = len(order)//n
    plan = rates(c, total)
    m = learn.frozen_init(c, host).train()
    assert all(p.dtype == torch.float32 and p.requires_grad for p in m.parameters())
    opt, sched = optimizer(m, c["lr"])
    # LambdaLR captures no function body in state_dict. Rebind to the resolved plan.
    # After each update, the scheduler records the rate just consumed.
    sched.lr_lambdas[0] = lambda i: plan[i-1] / c["lr"] if i else 1.
    first = 288 if c.get("schedule_fork") else 0
    state = checkpoint(parent, evidence, first)
    assert state["arch"] == m.name
    fork_weights = state["weights"] if first else None
    if c.get("resume"):
        path = Path(c["resume"])
        assert path.parent.parent == ROOT/"runs" and path.parent.name in c["parents"]
        assert digest(path) == c["resume_sha256"]
        state = torch.load(path, map_location="cpu", weights_only=False)
        restore(state, m, opt, sched)
        continuation.verify(c, out, state, m, opt, sched, order, sid)
        assert first < state["step"] < total
        first = state["step"]
    elif first:
        restore(state, m, opt, sched)
    loaded = snapshot(m, opt, sched, first, sid)
    checks = {k:identical(loaded[k],v) for k,v in state.items()}
    if not first and c["lr"] != 1e-4:
        # A fresh sweep may change only the initial peak, without inherited moments.
        assert not opt.state and all(v for k,v in checks.items() if k not in ("opt", "scheduler"))
    else:
        assert all(checks.values()), checks
    assert not first or opt.param_groups[0]["lr"] == plan[first-1]
    del state, loaded
    initial = learn.model_hash(m)
    trainable = sum(p.numel() for p in m.parameters())
    meta = dict(parent=parent.name, evidence_sha256=ORIGINAL[m.name][1], initial=initial,
                initial_step=first, stream=sid, schedule=c["schedule"], rates=plan, checks=checks)
    put(out, "schedule.json", meta)
    note(arch=m.name, trainable=trainable, stream=sid, initial=initial,
         initial_step=first, total=total, lr=plan[first], schedule=c["schedule"])
    if not first:
        save(out, m, opt, sched, first, sid)
    versions = [p._version for p in host.model.parameters()]
    begin = time.monotonic()
    reference = [json.loads(line) for line in (parent/"updates.jsonl").read_bytes().splitlines()]
    replay = c["schedule"] == "constant" and c["lr"] == 1e-4
    different = Counter()
    history, seen = [], Counter()
    with (out/"updates.jsonl").open("x") as log, gzip.open(out/"inputs.jsonl.gz", "xt", compresslevel=1) as audit, \
            gzip.open(parent/"inputs.jsonl.gz", "rt") as originals:
        for _ in range(first*n):
            next(originals)
        for step in range(first+1, total+1):
            t0 = time.monotonic()
            opt.zero_grad(set_to_none=True)
            losses = []
            for item in order[(step-1)*n:step*n]:
                row = rows[item["i"]]
                routes = host.images(row, c["slots"], must_hit=True)
                slots = learn.inputs(routes, item["route"], item["k"], c, m)
                examples = [(host.pack(slots, q, m), q) for f in c["fields"] if (q := row["questions"].get(f))]
                logits = host.logits([packed for packed,q in examples])
                ce = task_ce(logits, examples)
                loss = ce.mean()
                (loss/n).backward()
                losses.append(float(ce.detach().mean()))
                seen[item["route"]] += 1
                entry = dict(**item, step=step-1, lengths=[len(p[0]) for p,q in examples], slots=slot_info(slots))
                expected = json.loads(next(originals))
                old_ce = expected.pop("ce")
                assert entry == expected, (step, item["i"])
                entry["ce"] = ce.detach().tolist()
                if replay and not identical(entry["ce"], old_ce):
                    different["object_ce"] += 1
                dump(audit, entry)
                del loss, ce, logits, examples
            assert all(p.grad is None for p in host.model.parameters())
            update = apply_update(m, opt, sched, step, plan[step-1])
            torch.cuda.synchronize()
            stats = dict(step=step, ce=float(np.mean(losses)), **update, seconds=time.monotonic()-t0,
                         peak=torch.cuda.max_memory_allocated(), elapsed=time.monotonic()-start)
            if replay:
                for key in ("step", "ce", "lr", "grad", "up", "down"):
                    if not identical(stats[key], reference[step-1][key]):
                        different[key] += 1
            dump(log, stats)
            history.append(stats)
            if step == first+1 or step % 4 == 0:
                note(**stats)
                log.flush()
            stop = step == total or time.monotonic()-start >= c["soft_limit"]-30
            if stop or step in c.get("save_steps", []) or step % c.get("checkpoint_interval",96) == 0:
                save(out, m, opt, sched, step, sid)
            if stop:
                break
    assert versions == [p._version for p in host.model.parameters()]
    assert all(torch.isfinite(p).all() for p in m.parameters()) and not host.writes
    actual = continuation.inputs(out, c, order, first, step)
    assert actual["routes"] == dict(seen)
    if fork_weights is not None:
        # Always compare with the historical parent, including across worker shards.
        displacement = {k:float((p.detach().cpu().double()-fork_weights[k].double()).norm())
                        for k,p in m.named_parameters()}
        put(out, "fork_delta.json", dict(parent=parent.name, step=step, initial_step=288,
            checkpoint=c["schedule_fork_sha256"], displacement=displacement,
            norm=math.hypot(*displacement.values()),
            parent_norm=math.hypot(*(float(p.double().norm()) for p in fork_weights.values()))))
    exact = None
    if replay:
        comparison = {}
        if step == total:
            old = checkpoint(parent, evidence, total)
            new = snapshot(m, opt, sched, step, sid)
            comparison = {k:identical(new[k],v) for k,v in old.items()}
            exact = not different and all(comparison.values())
        put(out, "replay.json", dict(parent=parent.name, actual=actual, exact=exact,
                                     differences=dict(different), state=comparison))
        assert not different and exact is not False, (different, comparison)
    return dict(complete=step == total, step=step, initial_step=first, total_steps=total,
                trainable=trainable, arch=m.name, model_hash=learn.model_hash(m), stream=sid,
                optimizer_s=time.monotonic()-begin, training_routes=dict(seen), frozen=True,
                mean_ce=float(np.mean([v["ce"] for v in history])), teacher_calls=0,
                schedule=c["schedule"], replay_exact=exact)
