"""Single-view H16 exit, core12.pool and fixed normal-only X calibration.

One support per process. No evaluation feature caches or prior answers are
inputs. The offline checker can replay every visited geometry tap from them.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import inc_context, inc_direct, inc_fuse, inc_search, signals
from .cohort import Sample, view_key
from .config import PILOT, digest, load_pilot, run_dir
from .features import TAPS
from .images import load
from .inc_cheapgeo import ORDER, plurality
from .inc_geom_fuse import fit
from .inc_native import assemble, identity
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

ARM = "core12.pool"
X_INPUTS = "8b28b5d4112a4da367b8d9ef660d1fbe91d4a00d9937581bfb2120f7757f3699"
X_MANIFEST = "b6bcb14f8cca54be59ebecdb64ce914bf377cbe2de8ae68b2a25d7ad5f10283e"


def fit_normal(train):
    """Two columns in F6 order, ascending pair ID, population SD, no refit of z."""
    assert train.shape == (340, 2)
    scores, cuts, mean, sd = fit(train, train)
    median = float(np.median(train[:, 1]))
    stopped = train[:, 1] < median
    scores[stopped] = -np.inf
    paired = {"original_"+k: v for k, v in cuts.items()}
    for t in inc_fuse.TARGETS:
        paired["retarget_t"+str(t)] = inc_fuse.cutoff(scores, t)
    return dict(means=mean.tolist(), sd=sd.tolist(), g16_median=median,
                n_fit=len(train), stopped=int(stopped.sum()), cuts=paired)


def calibrate(folder, pairs, support):
    old, groups, manifest = inc_fuse.cohort(folder.parents[1]/"dataset/data", {})
    raw = (folder/"inputs.csv").read_bytes()
    assert manifest == X_MANIFEST and inc_fuse.sha(raw) == X_INPUTS
    assert set(pairs).isdisjoint(old)
    assert groups.isdisjoint(p[r]["group_id"] for p in pairs.values() for r in ("normal", "visible"))
    assignment = {}
    for p in (*old.values(), *pairs.values()):
        key = p["product"], p["camera"]
        assert assignment.setdefault(key, p["support"]) == p["support"]
    cols = {ARM: {}, "g16": {}}
    for row in csv.DictReader(raw.decode().splitlines()):
        if row["support"] == support and row["key"] in cols:
            col, pid = cols[row["key"]], row["pair_id"]
            assert pid not in col and row["support_view"] == old[pid]["support"][support]
            col[pid] = float(row["n"])
    assert all(col.keys() == old.keys() for col in cols.values())
    result = {}
    for product in sorted({p["product"] for p in pairs.values()}):
        ids = sorted(pid for pid, p in old.items() if p["product"] != product)
        assert len({old[i]["product"] for i in ids}) == 17
        train = np.array([[cols[ARM][i], cols["g16"][i]] for i in ids])
        result[product] = dict(fit_normal(train), fit_sha=inc_fuse.sha("\n".join(ids).encode()))
    return result


def decide(rule, margin, g16):
    stopped = g16 < rule["g16_median"]
    assert stopped == (margin is None) and np.isfinite(g16)
    score = None
    if not stopped:
        score = float(((np.array([margin, g16])-rule["means"])/rule["sd"]).sum())
        assert np.isfinite(score)
    flags = {name: score is not None and score > cut for name, cut in rule["cuts"].items()}
    return dict(early=stopped, margin=margin, score=score, alarms=flags,
                verdict="Yes" if flags["original_t10"] else "No")


class _Exit16(Exception):
    """Terminate only this query's current tower call."""


@contextmanager
def monitor(host):
    """Count actual module entries, including prefill and all incremental token steps."""
    trace = dict(blocks=[], merger=0, text_lengths=[], head=0)
    hooks = []

    def count(name):
        def record(module, args):
            trace[name] += 1
        return record

    def text(module, args, kwargs):
        trace["text_lengths"].append(int(kwargs["inputs_embeds"].shape[1]))

    try:
        for i, block in enumerate(host.vi.blocks, 1):
            hooks.append(block.register_forward_pre_hook(lambda m, a, i=i: trace["blocks"].append(i)))
        hooks.append(host.vi.merger.register_forward_pre_hook(count("merger")))
        hooks.append(host.lm.text.register_forward_pre_hook(text, with_kwargs=True))
        hooks.append(host.lm.model.lm_head.register_forward_pre_hook(count("head")))
        yield trace
    finally:
        for hook in hooks:
            hook.remove()


def check_trace(trace, depth, answers):
    expected = []
    for record in answers:
        expected.extend([record["input"]["length"]]+[1]*(record["answer"]["steps"]-1))
    assert trace == dict(blocks=list(range(1, depth+1)), merger=int(depth==32),
                         text_lengths=expected, head=len(expected))


def measure(q, r, layer):
    """Same matrix products, dtype, order, and stable top four as extract and G7."""
    dev, cell, sub, dist = signals.local_deviation(q, r, (24, 24))
    worst = dist.argmax(-1)
    pos, cos = signals.top5_neighbors(q, r, worst)
    arrays = dict(dev=dev, match_cell=cell, match_sub=sub, worst=worst,
                  top5_pos=pos, top5_cos=cos)
    idx = TAPS.index(layer)
    name = "g"+str(layer)
    # inc_search indexes a dense tap axis. Unvisited slots cannot supply a score.
    top5 = cos.new_full((len(TAPS), *cos.shape), torch.nan)
    top5[idx] = cos
    g = inc_search.signal({"dev": {idx: dev}, "top5_cos": top5}, name)
    summaries = {}
    for tag, value in ((name, g), ("h"+str(layer), dev)):
        score, loc, order = inc_direct.summarize(inc_direct.at(value.cpu()), 4)
        summaries[tag] = dict(score=score, quadrant=loc, cells=order.tolist())
    return arrays, summaries


def query(host, pixels, ref, threshold):
    px, thw = pixels
    assert thw.tolist() == [[1, 48, 48]] and px.shape == (2304, 1176)
    layers, summaries, hooks = {}, {}, []

    def tap(layer):
        def capture(module, args, out):
            assert layer not in layers and out.dtype == torch.bfloat16 and out.shape == (2304, 1280)
            raster = out.reshape(576, 4, 1280).index_select(0, host.inverse)
            layers[layer], measured = measure(raster, ref["h"+str(layer)], layer)
            summaries.update(measured)
            if layer == 16 and measured["g16"]["score"] < threshold:
                raise _Exit16()
        return capture

    try:
        for layer in (16, 24):
            hooks.append(host.vi.blocks[layer-1].register_forward_hook(tap(layer)))
        z = host.vi(px, grid_thw=thw)
    except _Exit16:
        assert list(layers) == [16] and summaries["g16"]["score"] < threshold
        z = None
    finally:
        for hook in hooks:
            hook.remove()
    if z is not None:
        assert list(layers) == [16, 24] and z.shape == (576, 3584)
        assert z.dtype == torch.bfloat16 and bool(torch.isfinite(z).all())
    return z, layers, summaries


def ask(host, inputs, question, support):
    # answer_record normally echoes scoring metadata. Give it no labels.
    q = {k: question[k] for k in ("body", "kind", "options", "question_id", "max_new_tokens")}
    private = ("view_id", "pair_id", "product", "camera", "role", "small_batch",
               "defect_code", "area_bin", "truth_letter", "truth_semantic")
    q.update(dict.fromkeys(private))
    lm = host.lm
    assert question["prefix"] == lm.prefix
    ids = lm.ids_for(lm.template(q["body"]), [576, 576])
    packed = assemble(host, q, ids, lm.positions(ids, grid(host.device)), inputs)
    sel = dict(inputs[-1], row_hashes=identity(inputs), template_sha256=tensor_digest(ids),
               pos_sha256=tensor_digest(packed.pos))
    variant = "base" if support == "R1" else "r2"
    record = answer_record(lm, packed, q, sel, variant, support)
    for key in private:
        del record[key]
    assert record["answer"]["decode_ok"]
    return dict(record, test="inc-cascade", arm=ARM)


def infer(host, pixels, ref, rule, support, question):
    answers, vote, margin, inputs = [], None, None, None
    with monitor(host) as trace:
        z, layers, summaries = query(host, pixels, ref, rule["g16_median"])
        if z is not None:
            dev = {TAPS.index(k): data["dev"] for k, data in layers.items()}
            inputs = inc_context.route(ARM, {"dev": dev, "z": z}, ref["z"], None)
            answers.append(ask(host, inputs, question("binary"), support))
            margin = answers[0]["margin"]
            vote = plurality([summaries[k]["quadrant"] for k in ORDER])
        decision = decide(rule, margin, summaries["g16"]["score"])
        if decision["alarms"]["original_t10"]:
            type_q = question("type")
            if type_q is not None:
                answers.append(ask(host, inputs, type_q, support))
    check_trace(trace, 16 if decision["early"] else 32, answers)
    return dict(**decision, trace=trace, geometry=summaries, answers=answers,
                z=None if z is None else tensor_digest(z), vote=vote,
                quadrant=vote if decision["alarms"]["original_t10"] else None), layers


def reference(host, path):
    start = time.perf_counter()
    pixels = load(path, host.device)
    with monitor(host) as trace:
        ref = host.features(*pixels, taps=(16, 24))
    check_trace(trace, 32, [])
    return ref, dict(trace=trace, pixels_sha256=tensor_digest(pixels[0]),
                     hashes={k: tensor_digest(v) for k, v in ref.items()},
                     bytes=sum(v.numel()*v.element_size() for v in ref.values()),
                     seconds=time.perf_counter()-start)


@torch.no_grad()
def run(source, pairs, frozen, support):
    from .qwen import QwenHost
    root, source, frozen = run_dir(), source.resolve(strict=True), frozen.resolve(strict=True)
    assert root.parents[2]/"dataset" == source and pairs.resolve() == root/"pairs.json"
    sample, ids = Sample(source), json.loads(pairs.read_bytes())
    lookup = {p["pair_id"]: p for p in sample.pairs}
    assert ids and len(ids) == len(set(ids)) and set(ids) <= lookup.keys()
    rules = calibrate(frozen, lookup, support)
    meta = dict(source=str(source), manifest=sample.manifest_sha256, pairs_sha=digest(pairs),
                module=digest(__file__), pilot=digest(PILOT), revisions=load_pilot()["revisions"],
                support=support, arm=ARM, frozen=str(frozen), inputs=X_INPUTS, rules=rules,
                vote_order=list(ORDER), torch=str(torch.__version__), numpy=np.__version__)
    provenance = root/"provenance/cascade.json"
    if provenance.exists():
        assert json.loads(provenance.read_bytes()) == meta
    else:
        write_json(provenance, meta)
    fingerprint = digest(provenance)
    ledger = Ledger("inc-cascade", run=root, extra=dict(fingerprint=fingerprint))
    store = Store(root/"answers/cascade.jsonl")
    expected = {(support, lookup[i][r]["view_id"]) for i in ids for r in ("normal", "visible")}
    assert len(expected) == len(ids)*2
    for row in store.all():
        assert row["fingerprint"] == fingerprint and tuple(row["key"]) in expected and row["status"] == "passed"
        assert digest(root/row["tensors"]) == row["sha256"]
    with stage(ledger, pairs=len(ids), previous=len(store.keys)):
        host, cache = QwenHost(), {}
        for index, pid in enumerate(ids):
            pair = lookup[pid]
            refid = pair["support"][support]
            for _, item in sample.sides(pair):
                view = item["view_id"]
                if store.has(support, view):
                    continue
                cold = refid not in cache
                if cold:
                    cache[refid] = reference(host, sample.support_image(refid))
                    ledger.add(ref_vision=1, ref_bytes=cache[refid][1]["bytes"])
                ref, info = cache[refid]

                def question(kind):
                    found = [q for q in sample.questions_of(view) if q["kind"] == kind]
                    assert len(found) <= 1 and (found or kind == "type")
                    return found[0] if found else None

                start = time.perf_counter()
                pixels = load(sample.data/item["image"], host.device)
                record, layers = infer(host, pixels, ref, rules[pair["product"]], support, question)
                path = root/"signals"/(view_key(view)+".pt")
                path.parent.mkdir(exist_ok=True)
                torch.save({k: {name: v.cpu() for name, v in arr.items()} for k, arr in layers.items()}, path)
                record.update(pair_id=pid, view_id=view, support=support, support_view=refid,
                              reference=info, cold=cold, image=item["image_sha256"],
                              pixels_sha256=tensor_digest(pixels[0]), fingerprint=fingerprint,
                              tensors=str(path.relative_to(root)), sha256=digest(path),
                              query_audit_seconds=time.perf_counter()-start)
                store.put((support, view), record)
                ledger.add(queries=1, early=int(record["early"]), query_blocks=len(record["trace"]["blocks"]),
                           binary=int(bool(record["answers"])), types=int(len(record["answers"])==2),
                           generated_tokens=record["trace"]["head"])
            progress(f"{index+1}/{len(ids)} {support} {len(store.keys)} cascade records", run=root)
        assert store.keys == expected
        ledger.notes(expected=len(expected), answers_sha=digest(store.path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pairs", "frozen"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--support", required=True, choices=("R1", "R2"))
    run(**vars(parser.parse_args()))
