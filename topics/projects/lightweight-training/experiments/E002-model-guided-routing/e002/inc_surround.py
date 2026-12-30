"""A9. Native binary judgments with physical or replicated query values and M-RoPE.

The first letter controls values and the second controls coordinates. Every dense
arm has 576 causal slots in raster order. The reference and all text retain their
A8 inputs. Original dense and core12 endpoints are regenerated on the first
pair of each shard and read from the accepted A8 records elsewhere.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch

from . import inc_context, inc_native
from .cohort import Sample, view_key
from .config import EXP, digest, run_dir
from .images import load
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

REFS = ("pool", "full")
MODES = ("core12", "pp", "cc", "pc", "cp")
ARMS = tuple(f"{mode}.{ref}" for ref in REFS for mode in MODES)
PARENTS = {f"{m}.{r}": f"{a}.{r}" for r in REFS for m, a in (("pp", "full"), ("core12", "core12"))}
AUDIT = "fa03a42ebc44088db869ca807074fc8c9b5086507430b85bfac16713c09d6f3a"
CORNERS = "545cf918c2f1520cd47e4e3a7fd2fbaa50e16e4dc75f487224139008acec06fe"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def squared(i, j):
    return (i // 24 - j // 24)**2 + (i % 24 - j % 24)**2


def assignment(core):
    """Reserve all original core slots, then greedily fill 47 more slots per donor."""
    require(len(core) == 12 and sorted(set(core)) == list(core) and 0 <= core[0] <= core[-1] < 576,
            "expected twelve distinct sorted core cells")
    free = {j: 47 for j in core}
    donors = [i if i in free else -1 for i in range(576)]
    pairs = sorted((squared(i, j), i, j) for i in range(576) if donors[i] < 0 for j in core)
    for _, i, j in pairs:
        if donors[i] < 0 and free[j]:
            donors[i] = j
            free[j] -= 1
    require(Counter(donors) == {j: 48 for j in core}, "unbalanced assignment")
    return donors


def geometry(core, donors):
    dist = [math.sqrt(squared(i, j)) for i, j in enumerate(donors) if i != j]
    first = list(dict.fromkeys(donors))
    inversions = sum(a > b for i, a in enumerate(first) for b in first[i+1:])
    return dict(core=core, first_order=first, first_slots=[donors.index(j) for j in core],
                inversions=inversions, inversion_rate=inversions / 66,
                mean_distance=math.fsum(dist) / 564, max_distance=max(dist),
                donor_sha256=tensor_digest(torch.tensor(donors, dtype=torch.long)))


def metadata(source, split, cache, support):
    files = ["pilot.json"] + [f"e002/{name}.py" for name in (
        "inc_surround", "inc_context", "inc_native", "inc_routes", "inc_rank",
        "signals", "lm", "main_table", "qwen", "cohort")]
    return dict(source=str(source), pairs_sha=digest(split), cache=str(cache), support=support,
                manifest=digest(source/"data/MANIFEST.sha256"), arms=list(ARMS), kinds=["binary"],
                audit=AUDIT, corners=CORNERS, files={name: digest(EXP/name) for name in files})


def parents(root, support, pids, manifest):
    """Filter the pinned A8 shards to exactly four endpoints per requested binary question."""
    folder = root/"summary/corners"
    require(digest(folder/"audit.json") == AUDIT and digest(folder/"corner-identity.json") == CORNERS,
            "unexpected A8 source")
    checked = json.loads((folder/"corner-identity.json").read_text())
    audit = json.loads((folder/"audit.json").read_text())
    require(checked["passed"] and checked["audit"] == AUDIT and audit["manifest"] == manifest
            and Path(audit["source"]) == root/"dataset", "inconsistent A8 audit")
    labels = {a: k for k, a in PARENTS.items()}
    old = {}
    for filename, sha in checked["sources"].items():
        file = Path(filename)
        split = file.parents[1]/"pairs.json"
        meta = json.loads((file.parents[1]/"provenance/native.json").read_text())
        if meta["support"] != support:
            continue
        require(meta["pairs_sha"] == digest(split) and meta["manifest"] == manifest, "bad A8 split")
        if not pids.intersection(json.loads(split.read_text())):
            continue
        require(sha == audit["shards"][filename]["sha256"] == digest(file), "changed A8 answers")
        with file.open("rb") as rows:
            for line_no, raw in enumerate(rows, 1):
                if b"::binary" not in raw:
                    continue
                row = json.loads(raw)
                if row["pair_id"] not in pids or row["arm"] not in labels:
                    continue
                key = labels[row["arm"]], row["question_id"]
                require(key not in old and row["support"] == support and row["status"] == "passed"
                        and row["kind"] == "binary" and row["variant"] == ("base" if support == "R1" else "r2")
                        and row["key"] == [row["arm"], row["variant"], row["question_id"]], "wrong A8 row")
                old[key] = row, dict(path=filename, sha256=sha, line=line_no, key=row["key"])
    require(len(old) == len(pids)*8, "missing A8 endpoints")
    return old


def pack(host, q, ids, pos, base, mode, donors):
    """Keep the physical assembly indices intact. Change only selected values and visual positions."""
    ref, anchors, values, physical, info = base
    content = donors if mode in ("cc", "cp") else physical
    coords = donors if mode in ("cc", "pc") else physical
    sent = values.index_select(0, donors) if mode in ("cc", "cp") else values
    packed = inc_native.assemble(host, q, ids, pos, (ref, anchors, sent, physical, info))
    rows = packed.query_rows
    if mode in ("cc", "pc"):
        original = packed.pos[:, :, rows]
        replacement = original.index_select(2, donors)
        require(int((original != replacement).any(0).sum()) == 564, "coordinate intervention failed")
        packed.pos[:, :, rows] = replacement
    if mode in ("cc", "cp"):
        require(int((sent != values).any(1).sum()) == 564, "content intervention failed")
    require(int(packed.pos.max()) == int(pos.max()), "decode position changed")
    sel = dict(info, query_mode=mode, content_cells=content.tolist(), query_cells=coords.tolist(),
               row_hashes=inc_native.identity((ref, anchors, sent, coords, None)),
               template_sha256=tensor_digest(ids), pos_sha256=tensor_digest(packed.pos),
               endpoint=int(packed.pos.max()))
    if mode in ("cc", "cp"):
        sel["query_stats"] = inc_native.routes.descriptor(sent)
    return packed, sel


def emit_view(host, q, x, ref, item, cache_meta, old, replay, fingerprint, store, ledger):
    sup = cache_meta["support"]
    variant = "base" if sup == "R1" else "r2"
    lm = host.lm
    ids = lm.ids_for(lm.template(q["body"]), [576, 576])
    pos = lm.positions(ids, grid(host.device))
    seed = item["resized_sha256"]
    core = inc_context.context_rows("core12", x, seed).tolist()
    donor_list = assignment(core)
    geo = geometry(core, donor_list)
    donors = torch.tensor(donor_list, device=x["z"].device)
    for ref_mode in REFS:
        endpoints = {mode: inc_context.route(arm, x, ref["z"], seed)
                     for mode, arm in (("core12", f"core12.{ref_mode}"), ("pp", f"full.{ref_mode}"))}
        require(endpoints["core12"][3].tolist() == core, "core changed with reference budget")
        for mode in MODES:
            arm = f"{mode}.{ref_mode}"
            key = (arm, variant, q["question_id"])
            if store.has(*key):
                continue
            base = endpoints["core12" if mode == "core12" else "pp"]
            packed, sel = pack(host, q, ids, pos, base, mode, donors)
            sel.update(cache_meta, geometry=geo)
            link = prior = None
            if arm in PARENTS:
                prior, link = old[arm, q["question_id"]]
                require(all(sel[k] == prior["selection"][k] for k in (
                    "source", "source_hash", "support", "support_view_id", "row_hashes",
                    "query_cells", "ref_anchors", "pos_sha256", "template_sha256")), "A8 input drift")
            if prior is not None and not replay:
                row = {k: v for k, v in prior.items() if k not in ("key", "status")}
                row.update(selection=sel, seconds=0., reused_from=prior["key"])
                ledger.add(reused=1)
            else:
                row = answer_record(lm, packed, q, sel, variant, sup)
                require(row["answer"]["decode_ok"], "decode position mismatch")
                if prior is not None:
                    require(inc_native.same(row, prior), "A8 replay mismatch")
                    ledger.add(replays=1)
                ledger.add(generations=1, generated_tokens=row["answer"]["steps"])
            row.update(arm=arm, test="inc-surround", fingerprint=fingerprint, parent=link,
                       replay=prior is not None and replay)
            store.put(key, row)
            ledger.add(records=1)


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    shard, src = run_dir(), args.source.resolve(strict=True)
    root, split, cache = src.parent, args.pairs.resolve(strict=True), args.cache.resolve(strict=True)
    require(shard.parents[1] == root/"work" and split == shard/"pairs.json" and cache == root/"cache"
            and src == root/"dataset", "wrong run layout")
    support = args.support
    meta = metadata(src, split, cache, support)
    pids = json.loads(split.read_text())
    require(len(pids) == len(set(pids)) > 0, "bad pair list")
    sample = Sample(src)
    lookup = {p["pair_id"]: p for p in sample.pairs}
    old = parents(root, support, set(pids), sample.manifest_sha256)
    provenance = shard/"provenance/surround.json"
    if provenance.exists():
        require(json.loads(provenance.read_text()) == meta, "different configuration on resume")
    write_json(provenance, meta)
    fingerprint = digest(provenance)
    ledger = Ledger("inc-surround", run=shard, extra=dict(fingerprint=fingerprint))
    path = shard/"answers/surround.jsonl"
    store = Store(path)
    variant = "base" if support == "R1" else "r2"
    expected = {(a, variant, q["question_id"]) for q in sample.questions
                if q["kind"] == "binary" and q["pair_id"] in pids for a in ARMS}
    for row in store.all():
        require(row["status"] == "passed" and row["fingerprint"] == fingerprint
                and tuple(row["key"]) in expected, "foreign resumed answer")
    with stage(ledger, pairs=len(pids), previous=len(store.keys)):
        host = QwenHost()
        for i, pid in enumerate(pids):
            pair = lookup[pid]
            refid = pair["support"][support]
            ref = host.features(*load(sample.support_image(refid), host.device))
            ledger.add(ref_vision=1)
            for _, item in sample.sides(pair):
                q, = [q for q in sample.questions_of(item["view_id"]) if q["kind"] == "binary"]
                fp = cache/("features" if support == "R1" else "features-r2")/"qwen"/(view_key(item["view_id"])+".pt")
                require(fp.is_file(), "A9 requires the A8 cache")
                x, actual = inc_native.load_query(host, sample, item, support, ref, refid, ledger, cache)
                require(actual == fp, "unexpected cache location")
                info = dict(support=support, support_view_id=refid, source=str(fp), source_hash=digest(fp))
                emit_view(host, q, x, ref, item, info, old, i == 0, fingerprint, store, ledger)
            progress(f"{i+1}/{len(pids)} {pid} {len(store.keys)}/{len(expected)} answers", run=shard)
        require(store.keys == expected, "incomplete A9 shard")
        ledger.notes(expected=len(expected), answers_sha=digest(path), replay_pair=pids[0])


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "pairs", "cache"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--support", choices=("R1", "R2"), required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(arguments())
