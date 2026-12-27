"""R137. Replay the same two towers on fixed R69 positions and cross their outputs."""
from __future__ import annotations

import torch

from anchor_mix_verify import (ARM, KEYS, SIDES, history, records, validate)
from carrier_verify import load_layouts
from carrier_worker import Reader, switch
from control import append, digest
from frontend import Host, prompt_signature
from propagation_worker import donors, original, rerun, same, _same_score
import propagation_input as pi
from runio import Shard, grouped, product, rows, sha_tensor
from worker import balanced


def make_view(q, changed, pair, key):
    """Use the requested outer view; explicitly set each of the two inner blocks."""
    a, b = key
    y = changed[b].clone() if b != "Q" else q.clone()
    for symbol, side in SIDES.items():
        idx = torch.tensor(pair[side], device=y.device, dtype=torch.long)
        src = changed[symbol] if a == symbol else q
        y.index_copy_(0, idx, src.index_select(0, idx))
    return y


def attend(host_input, ids, q, changed, pair, key):
    """Independently test the active prompt by *selected* membership, including signs of zeros."""
    idx = torch.tensor(ids, device=q.device, dtype=torch.long)
    active = host_input.hidden[0, host_input.qpos.index_select(0, idx)]
    assert active.shape == (192, q.shape[-1])
    same(active, host_input.query.index_select(0, idx))
    used = torch.zeros(len(ids), device=q.device, dtype=torch.bool)
    for symbol, side in SIDES.items():
        keep = torch.isin(idx, torch.tensor(pair[side], device=q.device, dtype=torch.long))
        assert not (used & keep).any()
        ref = q if key[0] != symbol else changed[symbol]
        same(active[keep], ref[idx[keep]])
        used |= keep
    other = q if key[1] == "Q" else changed[key[1]]
    same(active[~used], other[idx[~used]])
    return {"inner": sha_tensor(active[used]) if used.any() else None,
            "outer": sha_tensor(active[~used]) if (~used).any() else None,
            "active": sha_tensor(active)}


def trial(host, reader, p, src, carrier, layout, old, donor, target, base):
    ids = layout["R"]
    cost = pi.cost(src.pixels, carrier.pixels)
    pair = pi.choose_cost(cost, ids, layout["M"], target)
    assert donor == old["donor"] and cost.tolist() == old["cost_sq"]
    assert all(pair[k] == old[k] for k in pair)
    rec = dict(donor=donor, status=old["status"], reference=digest(old))
    if pair["status"] != "ok":
        assert pair["status"] == "insufficient_controls"
        return rec
    changed, energy, hashes, scores, proof = {}, {}, {}, {}, {}
    for a, side in SIDES.items():
        z, record = rerun(host, src, carrier, pair[side], p.query)
        assert record == old[side+"_tower"]
        hashes[a] = digest(record)
        changed[a] = z
        indices = sorted(set(ids).intersection(pair[side]))
        diff = z[indices].double() - p.query[indices].double()
        energy[side+"_energy"] = (diff * diff).sum().item()
    for key in KEYS:
        if key == "QQ":
            use = p
            r = base
        else:
            use = switch(p, make_view(p.query, changed, pair, key))
        witness = attend(use, ids, p.query, changed, pair, key)
        if key != "QQ":
            r = reader.read(use, ids, f"{donor}/{key}")
            if "Q" in key:
                side = SIDES[key.replace("Q", "")]
                setting = "common" if key[0] == "Q" else "local"
                _same_score(r, old[side+"_scores"]["R"][setting])
        assert witness["active"] == r["active_sha"] and r["position_hash"] == base["position_hash"]
        scores[key], proof[key] = r, witness
    return dict(**rec, towers=hashes, energy=energy, scores=scores, blocks=proof)


@torch.inference_mode()
def main():
    ex = Shard()
    cfg = ex.cfg
    validate(cfg)
    data = balanced(records(cfg), ex.i, ex.n)
    ids = [s["id"] for s in data]
    old = history(cfg, ids)
    layouts = load_layouts(cfg, ids)
    support = grouped(rows(["support"]))
    host = Host()
    path, meta = ex.w/"predictions.jsonl", ex.w/"donors.jsonl"
    audited = cfg["audit"]
    name = None
    calls = swaps = 0
    for i, sample in enumerate(data):
        sid, current = sample["id"], product(sample)
        if current != name:
            carriers, note = donors(host, current, support[current], audited)
            append(meta, note)
            name = current
        ref, layout = old.pop(sid), layouts.pop(sid)
        assert layout["branch"] == ref["branch"]
        assert layout["sha256"] == sample["sha256"] == ref["sha256"]
        p, src = original(host, sample, audited)
        sig = prompt_signature(p)
        assert src.tower == ref["tower"] and all(ref[k] == val for k, val in sig.items())
        reader = Reader(host, audited)
        base = reader.read(p, layout["R"], "R")
        _same_score(base, ref["base"]["R"])
        active = sample["label"] if audited else sample["tiny"]
        assert len(ref["swaps"]) == 2*int(active)
        notes = [trial(host, reader, p, src, carriers[j], layout, w, j, sample["target"][0], base)
                 for j, w in enumerate(ref["swaps"])]
        same(p.hidden[0, p.qpos], p.query)
        assert sha_tensor(p.query) == src.tower["visual_sha"]
        res = dict(id=sid, role=sample["role"], sha256=sample["sha256"], arm=ARM, reference=digest(ref),
                   base=base, swaps=notes, primary=reader.calls, branch=layout["branch"])
        append(path, res)
        calls += reader.calls
        swaps += 2*sum(n["status"] == "ok" for n in notes)
        if i == 0 or (i+1)%5 == 0 or i+1 == len(data):
            ex.progress(rows=i+1, total=len(data), id=sid, primary_forwards=calls,
                        interventions=swaps, peak=torch.cuda.max_memory_allocated())
        del p, src, reader
    assert not old and not layouts
    ex.finish([path, meta], study="R137", audit=audited, images=len(data), rows=len(data),
              id_hash=digest(ids), primary_forwards=calls, interventions=swaps)


if __name__=="__main__":
    main()
