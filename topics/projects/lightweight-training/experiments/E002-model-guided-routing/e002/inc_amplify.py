"""M6. Restore one subpatch's contribution more strongly at a fixed merger row.

H24 chooses cells and slots. H32 supplies four leave-one-slot-out endpoints
per selected cell. The natural merger direction is the pole. Neither masks
nor the opposite query enter any intervention. All control seeds are local.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from . import inc_native as native, inc_routes as routes, signals
from .cohort import Sample, view_key
from .config import EXP, digest, hkey, run_dir
from .extract import TAPS
from .images import load
from .inc_readers import MANIFEST as P
from .inc_readers_x import MANIFEST as X, VARIANT
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

BASE = "late24.avg64"
ARMS = ("target", "reverse", "sibling", "cycle")
FILES = ("pilot.json", *("e002/"+s+".py" for s in (
    "inc_amplify", "inc_native", "inc_routes", "inc_options", "inc_readers", "inc_readers_x",
    "lm", "main_table", "qwen", "images", "signals", "extract", "config", "cohort", "runlog", "records")))


def slots(cells, worst, seed):
    """Blind sibling differs by construction. Cycle preserves slot frequencies, including collisions."""
    assert len(cells) == len(worst) == 24 and cells == sorted(set(cells)) and set(worst) <= set(range(4))
    def key(domain, i):
        return hkey(42, "M6-"+domain, [seed, str(cells[i])])
    sibling = [(w+1+int.from_bytes(key("sibling", i), "big") % 3) % 4 for i,w in enumerate(worst)]
    order = sorted(range(24), key=lambda i: key("cycle", i))
    donor = [0]*24
    for i,j in zip(order, order[5:] + order[:5]):
        donor[i] = j
    return dict(target=worst, reverse=worst, sibling=sibling, cycle=[worst[j] for j in donor]), donor


def ablate(h):
    """[cell, ablated slot, original slot, hidden]. Preserve the three untouched BF16 slots."""
    assert h.ndim == 3 and h.shape[1] == 4 and torch.isfinite(h).all()
    x = h.float()
    others = (x.sum(1, keepdim=True)-x)/3
    norms = x.norm(dim=-1, keepdim=True)
    valid = ((others.norm(dim=-1) > 1e-6) & (norms.squeeze(-1) > 1e-6)).all(1)
    changed = (F.normalize(others, dim=-1)*norms).to(h.dtype)
    copies = h[:, None].expand(-1, 4, -1, -1).clone()
    idx = torch.arange(4, device=h.device)
    copies[:, idx, idx] = torch.where(valid[:, None, None], changed, h)
    return copies, valid


def rotate(raw, ablated, valid, assignments):
    """Equal angular dose, independent of slot choice. Any degenerate direction disables the cell for every arm."""
    assert raw.ndim == 2 and ablated.shape == (len(raw), 4, raw.shape[-1])
    assert raw.dtype == ablated.dtype == torch.bfloat16 and valid.shape == (len(raw),)
    x, y = raw.float(), ablated.float()
    assert torch.isfinite(x).all() and torch.isfinite(y).all() and (x.norm(dim=-1) > 0).all()
    u = F.normalize(x, dim=-1)
    pole = u[:, None]
    v = F.normalize(y, dim=-1)
    angles = 2*torch.atan2((v-pole).norm(dim=-1), (v+pole).norm(dim=-1))
    # The projection of x-y points away from the ablated output.
    tangent = (v*pole).sum(-1, keepdim=True)*pole-v
    tangent -= (tangent*pole).sum(-1, keepdim=True)*pole
    valid = valid & (tangent.norm(dim=-1) > 1e-6).all(1)
    theta = angles.sort(1).values[:, 1:3].mean(1)/2
    theta = torch.where(valid, theta, 0.)[:, None]
    outputs = {}
    for arm in ARMS:
        t = tangent[torch.arange(len(raw), device=x.device), assignments[arm]]
        direction = F.normalize(t, dim=-1) * (-1 if arm == "reverse" else 1)
        out = x.norm(dim=-1, keepdim=True)*(u*theta.cos()+direction*theta.sin())
        outputs[arm] = torch.where(valid[:, None], out, x).to(raw.dtype)
        assert torch.isfinite(outputs[arm]).all()
    return outputs, theta.flatten()


def read(path):
    return json.loads(Path(path).read_bytes())


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--support", choices=VARIANT, default="R1")
    p.add_argument("--kinds", nargs="+", choices=("binary", "type", "location"), default=["binary"])
    p.add_argument("--audit", type=Path, help="accepted inc_score audit for these native endpoints")
    args = p.parse_args(argv)
    assert "binary" in args.kinds and len(args.kinds) == len(set(args.kinds))
    return args


def setup(args, sample, shard):
    assert __debug__ and args.pairs == shard/"pairs.json" and sample.run == args.source
    root = shard.parents[2]
    assert shard.is_relative_to(root/"work") and not shard.is_relative_to(sample.run)
    if sample.manifest_sha256 == P:
        assert args.support == "R1" and len(sample.pairs) == 180
        audit = args.audit or root/"summary/a2full/audit.json"
    else:
        assert sample.manifest_sha256 == X and len(sample.pairs) == 360 and args.audit
        audit = args.audit
    ids = read(args.pairs)
    assert ids and len(set(ids)) == len(ids) and set(ids) <= {p["pair_id"] for p in sample.pairs}
    meta = dict(source=str(sample.run), manifest=sample.manifest_sha256, pairs_sha=digest(args.pairs),
                audit=str(audit), audit_sha=digest(audit), support=args.support, kinds=args.kinds,
                arms=list(ARMS), taps=[24,32], depth=32, baseline=BASE,
                files={name:digest(EXP/name) for name in FILES})
    return ids, meta


def endpoints(meta, wanted):
    """Use only already accepted native shards with exact support, variant and question keys."""
    audit = read(meta["audit"])
    assert audit["source"] == meta["source"] and audit["manifest"] == meta["manifest"]
    old = {}
    for file, proof in audit["shards"].items():
        path = Path(file)
        if path.name != "native.jsonl":
            continue
        config = path.parents[1]/"provenance/native.json"
        job = read(config)
        if (BASE not in job["arms"] or job["support"] != meta["support"] or job["shift"]
                or set(job["kinds"]).isdisjoint(meta["kinds"])):
            continue
        assert digest(path) == proof["sha256"] and job["manifest"] == meta["manifest"]
        fingerprint = digest(config)
        with path.open() as f:
            for i,line in enumerate(f, 1):
                row = json.loads(line)
                qid = row["question_id"]
                if row["arm"] != BASE or qid not in wanted:
                    continue
                assert row["support"] == meta["support"] and row["status"] == "passed"
                assert row["key"] == [BASE, VARIANT[meta["support"]], qid]
                assert row["fingerprint"] == fingerprint and qid not in old
                old[qid] = row, dict(file=file, line=i, sha256=proof["sha256"])
    assert old.keys() == wanted, "missing accepted late24.avg64 endpoints"
    return old


def prepare_view(host, sample, item, ref, old, ledger):
    """Recompute the two requested taps. Check all 576 original rows and H24 matches against cache."""
    sel = old["selection"]
    fp = Path(sel["source"])
    view, seed = item["view_id"], item["resized_sha256"]
    assert fp.name == view_key(view)+".pt" and digest(fp) == sel["source_hash"]
    cached = torch.load(fp, map_location="cpu", weights_only=True)
    assert cached["view_id"] == view and tuple(cached["taps"]) == TAPS
    assert cached["support_view_id"] == sel["support_view_id"] and cached["support"] == sel["support"]
    query = host.features(*load(sample.data/item["image"], host.device), taps=(24,32))
    ledger.add(query_vision=1)
    dev, mc, ms, sub = signals.local_deviation(query["h24"], ref["h24"], (24,24))
    for k,val in (("dev", dev), ("match_cell", mc), ("match_sub", ms)):
        assert torch.equal(val.cpu(), cached[k][TAPS.index(24)]), k
    assert torch.equal(cached["z"], query["z"].cpu())
    verified = dict(z=query["z"], dev=cached["dev"].to(host.device))
    r, ri, raw, vi, info = routes.route(BASE, verified, ref["z"], seed)
    assert native.identity((r,ri,raw,vi,info)) == sel["row_hashes"]
    h = query["h32"][vi]
    ablations, valid = ablate(h)
    # Contiguous groups of four at the merger. The unchanged first column
    # tests the grouping on every cell, alongside all four ablated endpoints.
    groups = torch.cat((h[:,None], ablations), dim=1)
    merged = host.vi.merger(groups.reshape(-1, h.shape[-1])).reshape(24,5,-1)
    ledger.add(merger_replays=1, merger_rows=120)
    # A different GEMM shape can change BF16 rounding. Retry at the
    # original row count, with all comparisons sharing the same kernel.
    padded = not torch.equal(merged[:,0], raw)
    if padded:
        replay = query["h32"].clone()
        replay[:120] = groups.flatten(0,1)
        merged = host.vi.merger(replay.flatten(0,1))[:120].reshape(24,5,-1)
        ledger.add(merger_replays=1, merger_rows=576, padded_retries=1)
        assert torch.equal(merged[:,0], raw), "merger identity column changed"
    choice, donor = slots(vi.tolist(), sub[vi].argmax(1).tolist(), seed)
    values, theta = rotate(raw, merged[:,1:], valid, choice)
    evidence = dict(h32=h, replaced=ablations[:,range(4),range(4)], sub=sub[vi],
                    ablated=merged[:,1:], theta=theta, outputs=torch.stack([values[a] for a in ARMS]))
    trace = dict(padded=padded, h24=tensor_digest(query["h24"]), ref24=tensor_digest(ref["h24"]),
                 h32=tensor_digest(query["h32"]), identity=tensor_digest(merged[:,0]),
                 slots=choice, cycle_donor=donor, cells=vi.tolist(), source_hash=sel["source_hash"])
    return (r,ri,raw,vi,info), values, trace, {k:v.detach().cpu().contiguous() for k,v in evidence.items()}


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    shard = run_dir()
    sample = Sample(args.source)
    ids, meta = setup(args, sample, shard)
    pairs = {p["pair_id"]:p for p in sample.pairs}
    wanted = {q["question_id"] for q in sample.questions if q["pair_id"] in ids and q["kind"] in args.kinds}
    old = endpoints(meta, wanted)
    manifest = shard/"provenance/amplify.json"
    if manifest.exists():
        assert read(manifest) == meta
    write_json(manifest, meta)
    fp = digest(manifest)
    ledger = Ledger("inc-amplify", run=shard, extra=dict(fingerprint=fp))
    store = Store(shard/"answers/amplify.jsonl")
    variant = VARIANT[args.support]
    expected = {(a,variant,qid) for qid in wanted for a in (BASE,*ARMS)
                if a != BASE or sample.by_question[qid]["pair_id"] == ids[0]}
    for row in store.all():
        assert row["fingerprint"] == fp and row["status"] == "passed" and tuple(row["key"]) in expected
    with stage(ledger, pairs=len(ids), previous=len(store.keys)):
        host = QwenHost()
        lm = host.lm
        for i,pid in enumerate(ids):
            pair = pairs[pid]
            refid = pair["support"][args.support]
            ref = host.features(*load(sample.support_image(refid), host.device), taps=(24,))
            ledger.add(ref_vision=1)
            for _, item in sample.sides(pair):
                view = item["view_id"]
                baseline = old[view+"::binary"][0]
                assert baseline["selection"]["support_view_id"] == refid
                inp, values, trace, evidence = prepare_view(host, sample, item, ref, baseline, ledger)
                r,ri,raw,vi,info = inp
                file = shard/"evidence"/(view_key(view)+".pt")
                file.parent.mkdir(exist_ok=True)
                if file.exists():
                    prior = torch.load(file, map_location="cpu", weights_only=True)
                    assert prior.keys() == evidence.keys() and all(torch.equal(v, prior[k]) for k,v in evidence.items())
                else:
                    tmp = file.with_suffix(".tmp")
                    torch.save(evidence, tmp)
                    tmp.replace(file)
                trace["sha256"] = digest(file)
                for q in sample.questions_of(view):
                    if q["kind"] not in args.kinds:
                        continue
                    qid = q["question_id"]
                    parent, source = old[qid]
                    full = lm.ids_for(lm.template(q["body"]), [576,576])
                    pos = lm.positions(full, grid(host.device))
                    control = parent["selection"]
                    assert control["row_hashes"] == native.identity(inp)
                    assert control["template_sha256"] == tensor_digest(full)
                    for arm in ((BASE,*ARMS) if i == 0 else ARMS):
                        key = (arm,variant,qid)
                        if store.has(*key):
                            continue
                        v = raw if arm == BASE else values[arm]
                        edited = (r,ri,v,vi,info)
                        packed = native.assemble(host, q, full, pos, edited)
                        assert tensor_digest(packed.pos) == control["pos_sha256"]
                        sel = dict(control, row_hashes=native.identity(edited), query_stats=routes.descriptor(v),
                                   expression=None if arm == BASE else arm)
                        row = answer_record(lm, packed, q, sel, variant, args.support)
                        assert row["answer"]["decode_ok"] and row["input"] == parent["input"]
                        if arm == BASE:
                            assert native.same(row, parent)
                        row.update(arm=arm, test="inc-amplify", fingerprint=fp, trace=trace, baseline=source)
                        store.put(key, row)
                        ledger.add(generations=1, generated_tokens=row["answer"]["steps"], replays=int(arm == BASE))
            progress(f"{i+1}/{len(ids)} pairs, {len(store.keys)}/{len(expected)} records", run=shard)
        assert store.keys == expected
        ledger.notes(expected=len(expected), answers_sha=digest(store.path))


if __name__ == "__main__":
    run(arguments())
