"""P1 location diagnostic: change query M-RoPE, reorder whole rows, or substitute R1 content.

Packed.index and query_index always name ORIGINAL slots, not moved coordinates.
Only the intact input has a task label. The other conditions test responses.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from .config import digest, run_dir
from .inc_relay import pair_list, safe_output
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest

QUADS = ("upper-left", "upper-right", "lower-left", "lower-right")
AXES = ("x", "y")
ARMS = ("intact", "x", "y", "x-sort", "y-sort", "support")
NATIVE = "late24.avg64"
VARIANTS = ("base", "shift")


def records(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def questions(source):
    return {(x["pair_id"], x["role"]): x for x in records(Path(source)/"data/questions.jsonl")
            if x["kind"] == "location"}


def eligible(source):
    q = questions(source)
    return [pid for pid,s in q if s == "visible" and (pid,"normal") in q]


def evidence(source, root, ids):
    """Require the exact native base arm on both sides."""
    files, rows = {}, {}
    manifest = digest(Path(source)/"data/MANIFEST.sha256")
    for path in sorted(Path(root).glob("late-*/answers/native.jsonl")):
        spec = path.parents[1]/"provenance/native.json"
        meta, sha = json.loads(spec.read_text()), digest(spec)
        if NATIVE not in meta["arms"] or meta["shift"]:
            continue
        if meta["manifest"] != manifest or meta["source"] != str(Path(source).resolve()):
            raise ValueError("wrong late parent")
        files[str(path.resolve())] = digest(path)
        for row in records(path):
            if (row["pair_id"] not in ids or row["kind"] != "location"
                    or row["variant"] != "base" or row["arm"] != NATIVE):
                continue
            key = row["pair_id"],row["role"]
            if key in rows or row["status"] != "passed" or row["fingerprint"] != sha or row["support"] != "R1":
                raise ValueError("duplicate or invalid native row")
            rows[key] = row
    if set(rows) != {(pid,s) for pid in ids for s in ("normal","visible")}:
        raise ValueError("missing native controls")
    return rows, dict(files=files, manifest=manifest, source=str(Path(source).resolve()), implementation=digest(__file__))


def quadrant(cell):
    y,x = divmod(cell,24)
    return QUADS[2*(y >= 12)+(x >= 12)]


def vote(ranked):
    labels = [quadrant(i) for i in ranked]
    counts = Counter(labels)
    return max(labels,key=counts.get), [counts[k] for k in QUADS]


def flip(label, axis):
    return QUADS[QUADS.index(label) ^ {"x":1,"y":2}[axis]]


def mapping(cells, arm):
    if arm not in ARMS or cells != sorted(set(cells)) or len(cells) != 24 or not 0 <= min(cells) <= max(cells) < 576:
        raise ValueError("invalid slot map")
    def transform(cell):
        y,x = divmod(cell,24)
        return ((y+12*(arm[0]=="y"))%24)*24+(x+12*(arm[0]=="x"))%24
    perm = list(range(len(cells)))
    moved = list(map(transform,cells))
    if arm.endswith("-sort"):
        perm.sort(key=moved.__getitem__)
    src = [cells[i] for i in perm]
    dest = [moved[i] for i in perm]
    return dict(src=src,dest=dest,permutation=perm, moved=sum(a != b for a,b in zip(src,dest)),
                reordered=sum(i != j for i,j in enumerate(perm)), changed_positions=sum(a != b for a,b in zip(cells,dest)),
                value_source="R1" if arm == "support" else "query")


def transform(packed, original_pos, cells, query, support, arm):
    """Select M-RoPE from the full, unpruned coordinate tensor, never from packed offsets."""
    import torch
    m = mapping(cells, arm)
    rows = packed.query_rows
    indices = packed.index[1]
    origin = int(indices[0])-cells[0]
    if (indices-origin).tolist() != cells or len(rows) != 24:
        raise ValueError("unexpected original row offsets")
    embeds, pos = packed.embeds.clone(), packed.pos.clone()
    values = (support if arm == "support" else query)[m["src"]]
    coords = original_pos.to(pos.device)[:, :, [origin+i for i in m["dest"]]]
    embeds[0, rows] = values
    pos[:, :, rows] = coords
    changed = (pos != packed.pos).any(0).any(0)
    content = (embeds[0] != packed.embeds[0]).any(-1)
    if (int(changed.sum()) != m["changed_positions"] or int(content.sum()) != int(content[rows].sum())
            or not torch.equal(pos[:, :, rows],coords) or not torch.equal(embeds[0, rows],values)
            or not torch.equal(pos[0],packed.pos[0]) or int(pos.max()) != int(packed.pos.max())):
        raise ValueError("position/content leakage")
    m.update(changed_values=int(content.sum()), positions=tensor_digest(pos), values=tensor_digest(values))
    return replace(packed, embeds=embeds, pos=pos), m


def execute(host, sample, pair, item, ref, late, store, ledger, meta, witness):
    import torch
    from .features import TAPS
    from .inc_native import assemble, identity, load_query, same
    from .inc_routes import route
    from .main_table import answer_record, asked_questions, grid
    from .signals import topk_stable
    refid = pair["support"]["R1"]
    f,fp = load_query(host,sample,item,"R1",ref,refid,ledger,None)
    native = route(NATIVE,f,ref["z"],item["resized_sha256"])
    cells = native[3].tolist()
    ranked = topk_stable(f["dev"][TAPS.index(24)],24)
    base = late["selection"]
    if (sorted(ranked) != cells or cells != base["query_cells"] or base["support_view_id"] != refid
            or identity(native) != base["row_hashes"] or base["source_hash"] != digest(fp)):
        raise ValueError("input differs from native H24")
    qvote,counts = vote(ranked)
    lm = host.lm
    for variant in VARIANTS:
        q, = [q for q in asked_questions(sample,item,variant) if q["kind"] == "location"]
        ids = lm.ids_for(lm.template(q["body"]), [576,576])
        pos = lm.positions(ids, grid(host.device))
        pack = assemble(host,q,ids,pos,native)
        if variant == "base" and (base["pos_sha256"] != tensor_digest(pack.pos)
                                  or base["template_sha256"] != tensor_digest(ids)
                                  or late["body_sha256"] != hashlib.sha256(q["body"].encode()).hexdigest()):
            raise ValueError("template mismatch")
        cache = {}
        for arm in ARMS:
            key = (q["question_id"],variant,arm)
            if store.has(*key):
                continue
            mixed,m = transform(pack,pos,cells,f["z"],ref["z"],arm)
            m.update(ranked=ranked,cells=cells,vote=qvote,votes=counts,template=tensor_digest(ids),
                     base_positions=tensor_digest(pack.pos), row_hashes=base["row_hashes"], R1=refid,
                     ref_query_hash=tensor_digest(ref["z"][cells]))
            signature = m["positions"],m["values"]
            reuse = None
            if arm == "intact" and variant == "base" and not witness:
                row = {k:v for k,v in late.items() if k not in ("key","status","fingerprint","reused_from")}
                reuse = NATIVE
            elif signature in cache:
                row, reuse = cache[signature]
                row = dict(row)
            else:
                row = answer_record(lm,mixed,q,m,variant,"R1")
                ledger.add(generations=1, generated_tokens=row["answer"]["steps"])
                if arm == "intact" and variant == "base" and not same(row,late):
                    raise ValueError("base witness differs from native")
                cache[signature] = row,arm
            if reuse:
                row.update(seconds=0.,reused_from=reuse)
                ledger.add(reused=1)
            if arm == "intact":
                cache[signature] = row,arm
            else:
                row.pop("truth_letter",None)
                row.pop("truth_semantic",None)
            row.update(arm=arm,selection=m,menu=q["menu"],test="inc-place",provenance=meta)
            store.put(key,row)
            ledger.add(rows=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","pairs","late"):
        parser.add_argument("--"+name,required=True,type=Path)
    args = parser.parse_args()
    source,run = args.source.resolve(strict=True),run_dir()
    safe_output(source,run)
    if (run/"answers/place.jsonl").resolve().parent != run/"answers":
        raise ValueError("unexpected output link")
    ids = pair_list(args.pairs)
    if not set(ids) <= set(eligible(source)):
        raise ValueError("need pairs with visible and normal location questions")
    rows,meta = evidence(source,args.late,ids)
    meta["shard"] = digest(args.pairs)
    store = Store(run/"answers/place.jsonl")
    expected = {(r["question_id"],v,s) for r in rows.values() for v in VARIANTS for s in ARMS}
    for x in store.all():
        if x["provenance"] != meta or tuple(x["key"]) not in expected:
            raise ValueError("stale or unexpected records")
    if store.keys == expected:
        return
    import torch
    from .cohort import Sample
    from .images import load
    from .qwen import QwenHost
    sample = Sample(source)
    pairs = {pair["pair_id"]:pair for pair in sample.pairs}
    ledger = Ledger("inc-place:qwen",run=run)
    with torch.no_grad(),stage(ledger):
        host = QwenHost()
        for i,pid in enumerate(ids):
            pair = pairs[pid]
            if all(store.has(rows[pid,x]["question_id"],v,s) for x in ("normal","visible") for v in VARIANTS for s in ARMS):
                continue
            ref = host.features(*load(sample.support_image(pair["support"]["R1"]),host.device))
            ledger.add(ref_vision=1)
            for side,item in sample.sides(pair):
                execute(host,sample,pair,item,ref,rows[pid,side],store,ledger,meta,i==0 and side=="normal")
            progress(f"inc-place {pid} complete",run=run)
        if store.keys != expected:
            raise ValueError("incomplete shard")


if __name__ == "__main__":
    main()
