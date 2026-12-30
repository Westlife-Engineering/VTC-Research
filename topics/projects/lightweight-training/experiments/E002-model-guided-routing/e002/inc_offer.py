"""M10. Hot full-W a/c crossover with T5's decision fixed.

Patch setup is outside the service interval. It is installed once per
request for isolation. Only the seven actual forward calls change. All
timing runs are independent. Diagnostic type completions and projection
audits occur only after timing both arms on the same image.
"""
import argparse
from contextlib import ExitStack, contextmanager
from functools import partial
from hashlib import sha256
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import inc_hot as hot, inc_compact_vision as mlp
from .cohort import Sample
from .config import digest, load_pilot, run_dir
from .images import load
from .inc_native import identity
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

MANIFEST = "5a7779058177611b2fd39e69795eedb853375e5b42ed38937ece6d048991ee21"
IDS = "e47ec8f98b685b8e3b97027d42f1bef0b29523ece2c80918c316875b60e72860"
ARMS = ("a", "c")
CHOICE = "fixed28"
WARM = 8
REPS = 3


def order(view, support, rep):
    key = lambda a: sha256(f"M10/42/{view}/{support}/{rep//2}/{a}".encode()).digest()
    return sorted(ARMS, key=key, reverse=bool(rep%2))


@contextmanager
def branch(vi, arm):
    """Allow a real H16 early return. Validate layer count after timing."""
    assert arm in ARMS and len(vi.blocks) == 32 and vi.spatial_merge_unit == mlp.UNIT
    seen = []
    with ExitStack() as stack:
        if arm == "c":
            for layer in mlp.LAYERS:
                f = vi.blocks[layer-1].mlp
                if "forward" in vars(f):
                    stack.callback(setattr, f, "forward", vars(f)["forward"])
                else:
                    stack.callback(delattr, f, "forward")
                f.forward = partial(mlp._step, f, f.forward, layer, "c", seen, None)
        yield seen


def check_path(arm, early, layers, hooks):
    assert layers == ([] if early or arm == "a" else list(mlp.LAYERS))
    assert hooks == ([] if early else ["tail", "merger"])


def decision(binary, g, rules):
    f = rules[hot.INPUT[CHOICE]]
    m = binary["scores"]["Yes"] - binary["scores"]["No"]
    return float(((np.array([m,g])-f["mean"])/f["sd"]).sum()) > f["t"]


def answer_live(host,inputs,q):
    r,ri,v,vi,_=inputs
    lm=host.lm
    ids=lm.ids_for(lm.template(q["body"]),[576,576])
    pos=lm.positions(ids,hot.grid(host.device))
    packed=lm.assemble(ids,pos,[r,v],[ri,vi],prompt=q["body"])
    a=lm.answer(packed,q["max_new_tokens"],candidates=hot.candidates(q))
    names=["Yes","No"] if q["kind"]=="binary" else list(q["options"])
    response=dict(ids=a.ids,text=lm.tok.decode(a.ids,skip_special_tokens=True),scores=dict(zip(names,a.scores.tolist(),strict=True)),
                  length=int(packed.embeds.shape[1]),tie=a.bf16_tie,library=a.library_token,stop=a.stop)
    return response, (packed.pos, a, packed.index, ids, packed.embeds)


def evidence(value):
    """Measured responses have exactly the T8 schema. Keep audit details separate."""
    pos, a, indices, ids, embeds = value
    return dict(positions=tensor_digest(pos), end=int(pos.max()), candidates=a.candidates,
                template=tensor_digest(ids), embeds=tensor_digest(embeds),
                top=list(a.top), decode=a.decode_positions, anchors=[x.tolist() for x in indices])


def one(host, cpu, ref, rule, q, arm, events, forced=False):
    hooks = []

    def mark(name, *args):
        hooks.append(name)
        events[name].record()

    with ExitStack() as stack:
        seen = stack.enter_context(branch(host.vi, arm))
        stack.enter_context(host.vi.blocks[24].register_forward_pre_hook(partial(mark, "tail")))
        stack.enter_context(host.vi.merger.register_forward_hook(partial(mark, "merger")))
        start = hot.clock()
        events["begin"].record()
        px = tuple(t.to(host.device) for t in cpu)
        threshold = -np.inf if forced else hot.threshold(CHOICE, rule)
        z, layers, signals = hot.live.query(host, px, ref, threshold)
        g = signals["g16"]["score"]
        early = z is None
        coords = {}
        alarm = False
        layout = vote = binary = kind = None
        if not early:
            layout = hot.build(CHOICE, layers, z, ref)
            vote = hot.plurality([signals[k]["quadrant"] for k in hot.ORDER])
        events["visual"].record()
        if not early:
            binary, coords["binary"] = answer_live(host, layout, q["binary"])
            alarm = decision(binary, g, rule)
            if alarm or forced:
                kind, coords["type"] = answer_live(host, layout, q["type"])
        response = dict(depth=16 if early else 32, g=g, alarm=alarm,
                        quadrant=vote if alarm else None, binary=binary, type=kind)
        stop = hot.clock()
    check_path(arm, early, seen, hooks)
    detail = {k:evidence(v) for k,v in coords.items()}
    response.update(row_hashes=[] if early else identity(layout),
                    positions={k:x['positions'] for k,x in detail.items()})
    visual = events["begin"].elapsed_time(events["visual"])
    tail = None if early else events["tail"].elapsed_time(events["merger"])
    record = dict(arm=arm, start=start, elapsed=stop-start, visual_ms=visual, tail_ms=tail,
                  hooks=hooks, mlp=seen, response=response, detail=detail)
    return record, signals, layout


def replay(host, cpu, ref, rule, expected, signals):
    """For a real continuation verify all three projection calls on all seven layers."""
    with mlp.patch(host.vi, "c", audit=True) as trace:
        px = tuple(t.to(host.device) for t in cpu)
        z, layers, measured = hot.live.query(host, px, ref, hot.threshold(CHOICE, rule))
    assert measured == signals and z is not None
    hashes = identity(hot.build(CHOICE, layers, z, ref))
    assert hashes == expected["row_hashes"]
    return dict(trace=trace, rows=hashes)


@torch.no_grad()
def run(source, pairs, frozen, support):
    from .qwen import QwenHost
    folder = run_dir()
    root = folder.parents[2]
    assert source.resolve() == root/"dataset" and pairs.resolve() == folder/"pairs.json"
    sample = Sample(source)
    assert sample.manifest_sha256 == MANIFEST and digest(root/"config/all.json") == IDS
    members = {z["pair_id"]:z for z in sample.pairs}
    ids = json.loads(pairs.read_bytes())
    assert members.keys() == set(json.loads((root/"config/all.json").read_bytes()))
    assert ids and len(set(ids)) == len(ids) and set(ids) <= members.keys()
    rules = hot.calibrate(frozen, members, support)
    plan = dict(manifest=MANIFEST, source=str(source), pairs=digest(pairs), warm=WARM, repeats=REPS,
                model=load_pilot()["revisions"]["qwen"], module=digest(__file__), torch=str(torch.__version__),
                pid=os.getpid(), support=support, frozen=str(frozen), rules=rules, gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    ledger = Ledger("inc-offer", run=folder, extra=dict(support=support))
    store = Store(folder/"answers/offer.jsonl")
    assert not store.keys
    with stage(ledger, pairs=len(ids)):
        host = QwenHost()
        assert host.lm.text.config._attn_implementation == "sdpa"
        plan.update(gpu_name=torch.cuda.get_device_name(), dtype="bfloat16", backend="sdpa", batch=1)
        cache, refs, inputs = {}, {}, []
        for pid in ids:
            p = members[pid]
            rid = p["support"][support]
            if rid not in cache:
                cache[rid], refs[rid] = hot.build_ref(host, sample, rid)
            for _, item in sample.sides(p):
                inputs.append((pid,item["view_id"],p["product"],rid,item["image"]))
        plan.update(references=refs)
        events = {k:torch.cuda.Event(enable_timing=True) for k in ("begin","visual","tail","merger")}
        warm = []
        for j in range(WARM+1):
            pid, view, product, rid, path = inputs[j%len(inputs)]
            cpu = load(sample.data/path)
            q = hot.requested(sample, view, host)
            for a in order(view, support, j):
                rec, _, _ = one(host, cpu, cache[rid], rules[product], q, a, events, forced=j==0)
                d = rec["response"]
                warm.append(dict(view=view, arm=a, forced=j==0, depth=d["depth"],
                                 binary=bool(d["binary"]), type=bool(d["type"])))
        hot.clock()
        plan["clock"] = [time.perf_counter_ns(),time.time_ns(),time.perf_counter_ns()]
        plan["warmups"] = warm
        proof = folder/"provenance/offer.json"
        write_json(proof, plan)
        fingerprint = digest(proof)
        ledger.add(supports=len(refs), warm=len(warm))
        audited = False
        for slot, (pid,view,product,rid,path) in enumerate(inputs):
            cpu = load(sample.data/path)
            q = hot.requested(sample, view, host)
            ref, rule = cache[rid], rules[product]
            seq, same = [], {}
            signals = keep = None
            for rep in range(REPS):
                for pos, a in enumerate(order(view, support, rep)):
                    rec, geom, layout = one(host, cpu, ref, rule, q, a, events)
                    if signals is None:
                        signals = geom
                    assert signals == geom
                    d = rec["response"]
                    assert same.setdefault(a,d) == d
                    if a == "c" and rep == REPS-1:
                        keep = layout
                    seq.append(dict(rep=rep, index=pos, **rec))
            audit = diag = None
            if keep is not None:
                assert same["a"]["depth"] == same["c"]["depth"] == 32
                if same["c"]["type"] is None:
                    answer, coords = answer_live(host, keep, q["type"])
                    diag = dict(answer=answer, detail=evidence(coords), rows=identity(keep))
                    ledger.add(diagnostics=1)
                if not audited:
                    audit = replay(host, cpu, ref, rule, same["c"], signals)
                    ledger.add(audits=1)
                    audited = True
            store.put((support,view), dict(pid=pid, view=view, rid=rid, fingerprint=fingerprint,
                      pixels=tensor_digest(cpu[0]), geometry=signals, seq=seq, diagnostic=diag, audit=audit))
            ledger.add(queries=1, executions=len(seq))
            if slot%10 == 0:
                progress(f"{slot+1}/{len(inputs)} {support} offer")
        assert audited and len(store.keys) == 2*len(ids)
        ledger.notes(sha=digest(store.path), manifest=MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "pairs", "frozen"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--support", choices=("R1","R2"), required=True)
    run(**vars(parser.parse_args()))
