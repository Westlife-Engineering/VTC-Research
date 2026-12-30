"""D6-2 binary direct-read cuts, fixed full images, 1-based layers 15–21.

The 72 cells come from native h16 local deviation, shared across models and raw
image slots. Controls use the remaining 504 cells. Match the seven pre-cut
attention masses separately for each reader and slot. AD comparison rows use
two disjoint random halves with no spatial interpretation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import inc_relay, signals
from .cohort import Sample, view_key
from .config import PILOT, digest, run_dir
from .images import load
from .lm import EdgeBlock
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

LAYERS = tuple(range(15, 22))
READERS = ("last", "pred", "stem")
BASE = {"qwen": "qwen", "ad": "ad-paired"}
RAW = ("query_raw", "ref_raw")
CMP = ("query_cmp", "ref_cmp")
WIDTH = {"qwen": 576, "ad": 676}
STEM = [21468, 419, 2168, 1473, 264, 63803, 1985, 476, 7329, 30, 21806, 9834, 476, 902, 1172, 13]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def settings(model):
    for reader in READERS:
        yield reader, "none", "empty"
        for slot in RAW:
            for kind in ("target", "random", "mass"):
                yield reader, slot, kind
        if model == "ad":
            for slot in CMP:
                for kind in ("half_a", "half_b"):
                    yield reader, slot, kind


def slot_indices(model):
    width = WIDTH[model]
    result = {}
    for name, first in (("ref", 15), ("query", 17 + width)):
        result[name+"_raw"] = torch.arange(first, first+576)
        if model == "ad":
            result[name+"_cmp"] = torch.arange(first+576, first+width)
    return result


def readers(stem, pred):
    return {"last": stem[-1:], "pred": [pred], "stem": stem}


def match(profile, target, initial):
    """Deterministic one-out one-in exchange on relative 7-layer SSE. No labels or answers."""
    x = np.asarray(profile, dtype=np.float64)
    require(x.shape == (7, 576) and np.isfinite(x).all() and x.min() >= 0, "bad matching profile")
    require(len(target) == len(set(target)) == len(initial) == len(set(initial)) == 72
            and not set(target) & set(initial) and min(target+initial) >= 0 and max(target+initial) < 576,
            "invalid target or initial matching control")
    goal = x[:, target].sum(1)
    require(goal.sum() > 0, "empty target mass")
    z = (x / np.maximum(goal[:, None], goal.mean()*.1)).T
    aim = z[target].sum(0)
    chosen = np.array(sorted(initial))
    available = np.array(sorted(set(range(576)) - set(target) - set(initial)))
    for _ in range(48):
        error = z[chosen].sum(0) - aim
        a, b = error - z[chosen], z[available]
        cost = (np.square(a).sum(1)[:, None] + np.square(b).sum(1)[None, :]
                + 2*np.einsum("ij,kj->ik", a, b))
        i, j = np.unravel_index(cost.argmin(), cost.shape)
        if cost[i,j] >= np.square(error).sum()-1e-14:
            break
        chosen[i], available[j] = available[j], chosen[i]
    return sorted(chosen.tolist())


def controls(profile, target, seed):
    random = signals.random_control(seed, "inc-cut-raw", 576, target, 72)
    return {"target": target, "random": random, "mass": match(profile, target, random)}


def contrast(profile, target, chosen):
    x = np.asarray(profile, dtype=np.float64)
    goal = x[:, target].sum(1)
    actual = x[:, chosen].sum(1)
    scale = float(goal.sum())
    require(scale > 0, "zero pre-cut attention")
    free = np.sort(np.delete(x.sum(0), target))
    total = float(abs(actual.sum()-scale)/scale)
    l1 = float(abs(actual-goal).sum()/scale)
    return dict(total_rel=total, layer_l1_rel=l1, matched=total <= .05 and l1 <= .10,
                attainable_total=[float(free[:72].sum()), float(free[-72:].sum())])


def selections(model, profile, target, seed):
    slots = slot_indices(model)
    groups = {}
    if model == "ad":
        a = signals.random_control(seed, "inc-cut-cmp", 100, [], 50)
        halves = {"half_a": a, "half_b": sorted(set(range(100))-set(a))}
    for reader, slot, kind in settings(model):
        if slot == "none":
            yield (reader, slot, kind), [], [], None
            continue
        attn = profile[reader][:, slots[slot]].numpy()
        if slot in RAW:
            if (reader, slot) not in groups:
                groups[reader, slot] = controls(attn, target, seed)
            cells = groups[reader, slot][kind]
            quality = contrast(attn, target, cells)
            quality["overlap_random"] = len(set(cells) & set(groups[reader, slot]["random"]))
        else:
            cells = halves[kind]
            quality = None
        yield (reader, slot, kind), cells, slots[slot][cells].tolist(), quality


def parent_rows(source, ids, model):
    bases, selections = {}, {}
    with (source / "answers/main.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["pair_id"] not in ids or row["kind"] != "binary" or row["variant"] != "base":
                continue
            if row["arm"] not in (BASE[model], "q16-global"):
                continue
            table = bases if row["arm"] == BASE[model] else selections
            qid = row["question_id"]
            require(row["status"] == "passed" and row["support"] == "R1" and qid not in table,
                    "bad or duplicate parent")
            table[qid] = row
    require(bases.keys() == selections.keys() and len(bases) == 2*len(ids), "missing parent")
    return bases, selections


def provenance(source, sample, pair_path, model):
    return dict(schema="e002/cut-v1", source=str(source), model=model, pairs=str(pair_path.resolve()),
                pairs_sha=digest(pair_path), manifest=sample.manifest_sha256, pilot=digest(PILOT),
                main=digest(source / "answers/main.jsonl"), layers=list(LAYERS),
                implementation={key: digest(Path(__file__).with_name(key+".py")) for key in
                                ("inc_cut", "inc_relay", "signals", "main_table", "lm", "adcopilot", "qwen")})


def baseline_attention(lm, packed, source, model, q):
    """Fresh tap needed for the terminal stem token. Compare the other two with the frozen tap."""
    path = source / "answers/attention" / f"{model}-base-{view_key(q['question_id'])}.pt"
    old = torch.load(path, map_location="cpu", weights_only=True)
    idx = packed.stem_rows
    require(old["question_id"] == q["question_id"] and old["pred_row"] == packed.pred_row
            and torch.equal(old["ref_rows"], packed.ref_rows.cpu())
            and torch.equal(old["query_rows"], packed.query_rows.cpu())
            and packed.input_ids[0, idx].tolist() == STEM and not len(packed.option_rows), "reader or slot mismatch")
    tapped = lm.attention(packed, torch.cat((idx.new_tensor([packed.pred_row]), idx)))[14:21]
    profile = dict(pred=tapped[:,0].mean(1).cpu(), last=tapped[:,-1].mean(1).cpu(),
                   stem=tapped[:,1:].mean((1,2)).cpu())
    for reader in ("pred", "stem"):
        require(torch.allclose(profile[reader], old[reader][14:21], atol=2e-7, rtol=1e-5), "parent attention changed")
    return dict(**profile, ids=packed.input_ids.cpu(), pos=packed.pos.cpu(), stem_rows=idx.cpu()), digest(path)


def packed_item(host, sample, model, ref, item, prompt, ledger):
    image = load(sample.data / item["image"], host.device)
    if model == "ad":
        feats = host.pair(ref[0], image[0], taps=())
        ledger.add(vision_passes=2, comparison_encodes=1, comparison_aggregates=1)
        return host.pack(prompt, (feats["ref"]["z"], feats["cmp_ref"]), (feats["qry"]["z"], feats["cmp_qry"]))
    z = host.features(*image, taps=())["z"]
    ledger.add(vision_passes=1)
    ids = host.lm.ids_for(host.lm.template(prompt), [576,576])
    return host.lm.assemble(ids, host.lm.positions(ids, grid(host.device)), [ref, z], prompt=prompt)


def evaluate(host, packed, q, parent, control, model, source, root, support, seed, store, ledger, fingerprint):
    qid = q["question_id"]
    lm = host.lm
    profile, old_hash = baseline_attention(lm, packed, source, model, q)
    ledger.add(taps=1)
    profile_path = root / "profiles" / (view_key(qid)+".pt")
    if profile_path.exists():
        prior = torch.load(profile_path, weights_only=True, map_location="cpu")
        require(all(torch.equal(prior[k], x) for k, x in profile.items()), "changed attention on resume")
    else:
        torch.save(profile, profile_path)
    target = control["selection"]["query_cells"]
    require(target == sorted(set(target)) and len(target) == 72, "expected 72 q16 cells")
    read = readers(packed.stem_rows.tolist(), packed.pred_row)
    signature = dict(profile_sha=digest(profile_path), parent_attention_sha=old_hash,
                     embeddings_sha=tensor_digest(packed.embeds), pos_sha=tensor_digest(packed.pos),
                     template_sha=tensor_digest(packed.input_ids), support_view_id=support,
                     base_key=parent["key"], selector_key=control["key"])
    for setting, cells, cols, quality in selections(model, profile, target, seed):
        reader, slot, kind = setting
        arm = ".".join((model, *setting))
        key = (arm, "base", qid)
        if store.has(*key):
            continue
        rows = read[reader]
        mass = profile[reader][:, cols].double().sum(1).tolist()
        sel = dict(signature, reader=reader, slot=slot, control=kind, layers=list(LAYERS), reader_rows=rows,
                   source_rows=cols, cells=cells if slot in RAW else [], cmp_indices=cells if slot in CMP else [],
                   edges=len(cols)*len(rows)*len(LAYERS), pre_mass=mass, match=quality)
        block = EdgeBlock(frozenset(LAYERS), torch.tensor(rows, device=host.device),
                          torch.tensor(cols, dtype=torch.long, device=host.device))
        row = answer_record(lm, packed, q, sel, "base", "R1", block=block)
        actual = lm.last_block
        require(set(actual) == (set(LAYERS) if cols else set()) and row["answer"]["decode_ok"], "block failed")
        if not cols:
            require(inc_relay.same(row, parent) and row["input"] == parent["input"], "empty cut changed parent")
        row.update(arm=arm, test="inc-cut", fingerprint=fingerprint, model=model, in_forward=actual,
                   baseline_margin=parent["margin"], loss=parent["margin"]-row["margin"])
        store.put(key, row)
        ledger.add(answers=1, generated_tokens=row["answer"]["steps"])


def arguments(cpu=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--pairs", required=True, type=Path)
    p.add_argument("--model", choices=BASE, required=True)
    if cpu:
        p.add_argument("--runs", type=Path, nargs="+", required=True)
        p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


@torch.no_grad()
def run(args):
    from .adcopilot import ADHost
    from .qwen import QwenHost

    source, root = args.source.resolve(strict=True), run_dir()
    require(source != root and source not in root.parents and root not in source.parents, "need independent shard")
    for folder in ("profiles", "answers", "provenance", "logs", "progress"):
        sub = root / folder
        require(sub.resolve() == sub, "symlinked shard directory")
        sub.mkdir(exist_ok=True)
    sample = Sample(source)
    pairs = inc_relay.selected(sample, args.pairs)
    ids = {p["pair_id"] for p in pairs}
    model = args.model
    bases, selected = parent_rows(source, ids, model)
    meta = provenance(source, sample, args.pairs, model)
    info = root / "provenance/cut.json"
    if info.exists():
        require(json.loads(info.read_bytes()) == meta, "incompatible resume")
    else:
        write_json(info, meta)
    fp = digest(info)
    store = Store(root / "answers/cut.jsonl")
    expected = {(".".join((model, *setting)), "base", qid) for setting in settings(model) for qid in bases}
    for row in store.all():
        require(row["fingerprint"] == fp and row["status"] == "passed" and tuple(row["key"]) in expected,
                "stale shard answers")
    ledger = Ledger("inc-cut:"+model, run=root, extra=dict(fingerprint=fp))
    with stage(ledger, pairs=len(pairs), previous=len(store.keys)):
        host = QwenHost() if model == "qwen" else ADHost()
        for pair in pairs:
            support = pair["support"]["R1"]
            ref = load(sample.support_image(support), host.device)
            if model == "qwen":
                ref = host.features(*ref, taps=())["z"]
                ledger.add(vision_passes=1)
            for _, item in sample.sides(pair):
                q, = [r for r in sample.questions_of(item["view_id"]) if r["kind"] == "binary"]
                qid = q["question_id"]
                if all(store.has(".".join((model, *s)), "base", qid) for s in settings(model)):
                    continue
                packed = packed_item(host, sample, model, ref, item, q["body"], ledger)
                evaluate(host, packed, q, bases[qid], selected[qid], model, source, root, support,
                         item["resized_sha256"], store, ledger, fp)
            progress(f"cut {model} {pair['pair_id']} {len(store.keys)}/{len(expected)}", run=root)
        require(store.keys == expected, "missing answers")
        ledger.notes(answers_sha=digest(store.path), expected=len(expected))


if __name__ == "__main__":
    run(arguments())
