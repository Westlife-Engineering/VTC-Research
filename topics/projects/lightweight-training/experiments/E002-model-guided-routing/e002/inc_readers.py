"""D6.3, frozen Qwen. Which suffix rows benefit from a full R1 prefix?

Bits A, Q, T select full (1) or sparse (0) reference access at every layer
for the inter-image delimiters, the 24 H24 rows, and the entire remainder
(including the final vision_end and the prediction row). Both SDPA calls
use the same live Q and suffix KV. Generation after the first token always
uses the full cache. This intervention does not reduce inference costs.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from . import inc_kv as kv, inc_native as native, inc_routes as routes
from .cohort import Sample
from .config import EXP, IMAGE_TOKEN, VISION_END, VISION_START, digest, run_dir
from .images import load
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

ARMS = tuple(f"{i:03b}" for i in range(8))
ENDS = {"000": "kv24.thin", "111": "kv24.dense"}
ANCHORS = [24*i+j for i in range(0, 24, 3) for j in range(0, 24, 3)]
SPANS = (slice(0, 2), slice(2, 26), slice(26, 65))
MANIFEST = "178b9b970484a7ab4590f8ecea96302b70fbd397f8d339aacff3e853c8aec236"
PARENT = "20261229-gpu41-deep"
FILES = ("pilot.json", *("e002/"+s+".py" for s in (
    "inc_readers", "inc_kv", "inc_routes", "inc_native", "extract", "images",
    "cohort", "lm", "main_table", "qwen", "config", "records", "runlog")))


def layout(pack, cells):
    """Check actual packed and unpacked positions before assigning the roles."""
    assert pack.embeds.size(1) == 656 and pack.pred_row == 655
    assert pack.ref_rows.tolist() == list(range(15, 591))
    assert pack.query_rows.tolist() == list(range(593, 617))
    assert pack.index[0].tolist() == list(range(15, 591))
    assert pack.index[1].tolist() == [593+i for i in cells]
    ids = pack.input_ids[0].tolist()
    assert len(ids) == 1208 and ids[591:593] == [VISION_END, VISION_START]
    assert ids[593:1169] == [IMAGE_TOKEN]*576 and ids[1169] == VISION_END
    assert pack.stem_rows.numel() == 16 and int(pack.stem_rows.min()) > 617
    assert int(pack.stem_rows.max()) < pack.pred_row
    return dict(A=[591, 593], Q=[593, 617], T=[617, 656], prediction=pack.pred_row,
                markers=[ids[591], ids[592], ids[1169]])


def columns(device):
    return torch.tensor([*range(15), *(15+i for i in ANCHORS), *range(591, 656)], device=device)


def mix(sdpa, arm, keep, q, k, v, groups, scale):
    assert arm in ARMS and q.size(2) == 65 and k.size() == v.size() and k.size(2) == 656
    full = sdpa(q, k, v, groups, scale)
    thin = sdpa(q, k.index_select(2, keep), v.index_select(2, keep), groups, scale)
    out = torch.cat([(full if bit == "1" else thin)[:, s] for bit, s in zip(arm, SPANS)], dim=1)
    # Count changed rows relative to both alternatives on the current trajectory.
    changes = torch.stack([(out != other).flatten(2).any(2)[0] for other in (thin, full)])
    return out, changes


@contextmanager
def readers(lm, pack, cache, arm):
    # Single process, single sequence. R9 checks the tracker, lengths and layer
    # order, and invokes suffix_sdpa only on the prefill, never on decode.
    keep = columns(pack.embeds.device)
    original = kv.suffix_sdpa
    records, rows = [], []

    def routed(*args):
        out, changed = mix(original, arm, keep, *args)
        records.append(changed)
        rows.append(out[:, :26])
        return out

    with kv.suffix(lm, pack, cache["data"]) as trace:
        kv.suffix_sdpa = routed
        try:
            yield trace
        finally:
            kv.suffix_sdpa = original
    assert len(records) == 28
    changes = torch.stack(records)
    counts = torch.stack([changes[:, :, s].sum(-1) for s in SPANS], -1)
    history = torch.stack(rows)
    trace.update(full_hash=cache["full_hash"], prefix_sha256=list(cache["prefix"]),
                 thin_columns=tensor_digest(keep), changed_vs_thin_full=counts.tolist(),
                 A_sha256=tensor_digest(history[:, :, :2]), Q_sha256=tensor_digest(history[:, :, 2:]))


def metadata(src, pairs):
    return dict(source=str(src), manifest=MANIFEST, split=digest(pairs), arms=list(ARMS),
                kinds=["binary"], support="R1", roles="AQT", decode="dense", replay_pair_index=0,
                files={s: digest(EXP/s) for s in FILES})


@torch.no_grad()
def run(source, pairs):
    from .qwen import QwenHost
    root, src = run_dir(), source.resolve(strict=True)
    assert root.parents[1].name == "work" and src == root.parents[3]/PARENT
    assert pairs.resolve() == root/"pairs.json" and not root.is_relative_to(src)
    assert digest(src/"data/MANIFEST.sha256") == MANIFEST
    ids = json.loads(pairs.read_text())
    sample = Sample(src)
    lookup = {p["pair_id"]: p for p in sample.pairs}
    assert ids and len(set(ids)) == len(ids) and set(ids) <= set(lookup)
    expected = {(a, "base", q["question_id"]) for pid in ids for q in sample.by_pair[pid]
                if q["kind"] == "binary" for a in ARMS if a not in ENDS or pid == ids[0]}
    assert len(expected) == len(ids)*12+4
    path = root/"provenance/readers.json"
    meta = metadata(src, pairs)
    if path.exists():
        assert json.loads(path.read_text()) == meta
    else:
        write_json(path, meta)
    fp = digest(path)
    store = Store(root/"answers/readers.jsonl")
    for row in store.all():
        assert row["status"] == "passed" and row["fingerprint"] == fp and tuple(row["key"]) in expected
    ledger = Ledger("inc-readers", run=root, extra=dict(fingerprint=fp))
    with stage(ledger, pairs=len(ids), previous=len(store.keys)):
        host = QwenHost()
        lm = host.lm
        for i, pid in enumerate(ids):
            pair = lookup[pid]
            refid = pair["support"]["R1"]
            ref = host.features(*load(sample.support_image(refid), host.device))
            ledger.add(ref_vision=1)
            cache = None
            for _, item in sample.sides(pair):
                x, file = native.load_query(host, sample, item, "R1", ref, refid, ledger, None)
                spec = routes.route("late24.full", x, ref["z"], item["resized_sha256"])
                q, = [q for q in sample.questions_of(item["view_id"]) if q["kind"] == "binary"]
                full = lm.ids_for(lm.template(q["body"]), [576, 576])
                pack = native.assemble(host, q, full, lm.positions(full, grid(host.device)), spec)
                if cache is None:
                    cache = kv.construct(lm, pack)
                    ledger.add(prefix=1, prefix_tokens=591)
                assert kv.signature(pack) == cache["prefix"]
                sel = dict(spec[-1], row_hashes=native.identity(spec), support="R1", support_view_id=refid,
                           source=str(file), source_hash=digest(file), template_sha256=tensor_digest(full),
                           pos_sha256=tensor_digest(pack.pos), layout=layout(pack, spec[-1]["query_cells"]))
                for arm in ARMS:
                    key = arm, "base", q["question_id"]
                    if key not in expected or store.has(*key):
                        continue
                    with readers(lm, pack, cache, arm) as trace:
                        rec = answer_record(lm, pack, q, sel, "base", "R1")
                    assert trace["steps"] == rec["answer"]["steps"] and rec["answer"]["decode_ok"]
                    store.put(key, dict(rec, arm=arm, test="inc-readers", fingerprint=fp, readers=trace))
                    ledger.add(generations=1, records=1, suffix_tokens=65, suffix_sdpa=56,
                               generated_tokens=trace["steps"])
            progress(f"readers {i+1}/{len(ids)} {pid} {len(store.keys)}/{len(expected)}", run=root)
        assert store.keys == expected
        ledger.notes(expected=len(expected), answers_sha=digest(store.path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    run(**vars(p.parse_args()))
