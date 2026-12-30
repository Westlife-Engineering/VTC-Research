"""B10. Answer X binary questions from verified Qwen M7 rows and Gram packets."""
import argparse
import json
import os
from pathlib import Path

# The launcher sets OMP and MKL to 2. Override before importing either BLAS
# consumer in the CLI process. Importing the module must not change other jobs.
if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import torch

from . import inc_gram_input as gram, inc_native, inc_subspace as b8, inc_subspace_design as design
from .cohort import Sample
from .config import EXP, digest, run_dir
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, write_json

FILES = b8.FILES + ["e002/"+k+".py" for k in ("inc_gram", "inc_gram_input", "inc_gram_op", "inc_gram_audit", "inc_gram_completion")]
KEEP = b8.KEEP
SEED = {"a": None, "g": 42, "d": 42, "h": 43, "e": 43}


def metadata(source, pairs, support, files=None):
    base = source.parent/"summary"
    return dict(schema="e002/B10-v1", source=str(source), manifest=X_MANIFEST, model="qwen",
                support=support, pairs=digest(pairs), arms=list(gram.ARMS), seed=SEED,
                length=gram.LENGTH, threads=1, ticket=digest(base/"gram-complete/audit.json"),
                design=digest(base/"subspace-design/audit.json"), proof=digest(base/"subspace-proof/audit.json"),
                mlp=digest(base/"mlp/audit.json"),
                files={f:digest(EXP/f) if files is None else files[f] for f in FILES})


def unpack(root, rows, packets, entry, packet):
    require(all(entry[k] == packet[k] for k in gram.IDENTITY), "B10 M7 join")
    ref, values = design.read_rows(root, rows, entry)
    return ref, gram.read_rows(packets, packet, ref, values["a"], complete=True)


def process(host, q, packet, old, ref, values, first, fp, ledger, store):
    lm, support = host.lm, packet["support"]
    require(q["prefix"] == lm.prefix and q["kind"] == "binary" and
            q["question_id"] == old["question_id"] == old["asked_id"] == packet["view_id"]+"::binary",
            "B10 binary template")
    ids = lm.ids_for(lm.template(q["body"]), [576,576])
    pos = lm.positions(ids, grid(host.device))
    cells = packet["query_cells"]
    ri = torch.tensor(design.POOL, device=host.device)
    qi = torch.tensor(cells, device=host.device)
    ref = ref.to(host.device)
    previous = {}
    for arm in gram.ARMS:
        inp = ref, ri, values[arm].to(host.device), qi, dict(ref_anchors=design.POOL, query_cells=cells)
        actual = inc_native.identity(inp)
        expected = list(packet["row_hashes"])
        expected[2] = packet["arms"][arm]
        require(actual == expected, "B10 device row or coordinate drift")
        info = dict(support=support, support_view_id=packet["ref"], comparison="absent", row_hashes=actual)
        packed, sel = packed_input(host, q, ids, pos, inp, info)
        require(all(old["selection"][k] == v for k,v in sel.items() if k not in ("embeds_sha256","row_hashes")),
                "B10 position, reference or template drift")
        if arm == "a":
            require(all(old["selection"][k] == v for k,v in sel.items()), "B10 M7 endpoint")
        key = sel["template_sha256"], sel["pos_sha256"], sel["embeds_sha256"]
        alias = previous.get(key)
        prior = old if arm == "a" else alias
        replay = arm == "a" and first
        if replay or prior is None:
            rec = answer_record(lm, packed, q, sel, arm, support)
            require(rec["answer"]["decode_ok"], "B10 decode positions")
            if replay:
                canonical = json.loads(json.dumps(rec))
                require(all(canonical[k] == old[k] for k in KEEP), "B10 M7 replay drift")
            origin = "replay" if replay else "new"
            ledger.add(generations=1, generated_tokens=rec["answer"]["steps"])
        else:
            require(prior["selection"]["row_hashes"] == actual, "B10 alias collision")
            rec = {k:prior[k] for k in KEEP}
            rec.update(variant=arm, selection=sel, seconds=0., support=support)
            origin = "reuse" if arm == "a" else "alias"
        rec.update(test="inc-gram", model="qwen", arm=arm, seed=SEED[arm], fingerprint=fp, origin=origin,
                   alias=alias["arm"] if alias else None, source_sha256=packet["row_sha"],
                   packet_sha256=packet["sha"])
        store.put((arm,q["question_id"]), rec)
        previous.setdefault(key, rec)
        ledger.add(records=1, **{origin:1})


@torch.no_grad()
def run(source, pairs, support):
    from .qwen import QwenHost
    root, out = source.parent, run_dir()
    require(__debug__ and out.parent == root/"work/gram02" and source == root/"dataset"
            and pairs == out/"pairs.json", "private B10 shard")
    torch.set_num_threads(1)
    sample = Sample(source)
    require(sample.manifest_sha256 == X_MANIFEST, "X manifest")
    data = selected(sample, pairs)
    inventory = gram.index(root,complete=True)
    entries, _ = b8.index(root)
    chosen = [inventory[support,z["view_id"]] for p in data for _,z in sample.sides(p)]
    old = b8.parents(root, chosen)
    header = out/"provenance/gram.json"
    store = Store(out/"answers/gram.jsonl")
    require(not header.exists() and not store.path.exists(), "fresh B10 attempt required")
    write_json(header, metadata(source, pairs, support))
    fp = digest(header)
    ledger = Ledger("inc-gram", run=out, extra=dict(fingerprint=fp))
    with stage(ledger, pairs=len(data)):
        host = QwenHost()
        require(host.lm.text.config._attn_implementation == "sdpa" and torch.get_num_threads() == 1,
                "B10 attention or threads")
        with ((root/"summary/subspace-design/rows.bin").open("rb") as rows,
              (root/"summary/gram-complete/packets.bin").open("rb") as packets):
            for j,p in enumerate(data):
                for role,item in sample.sides(p):
                    view = item["view_id"]
                    k = "qwen",support,view
                    packet = inventory[support,view]
                    require(packet["ref"] == p["support"][support] and old[k]["role"] == role
                            and old[k]["pair_id"] == p["pair_id"], "B10 pair join")
                    ref, values = unpack(root, rows, packets, entries[k], packet)
                    process(host, sample.by_question[view+"::binary"], packet, old[k], ref, values,
                            j == 0, fp, ledger, store)
                progress(f"qwen {support} B10 {j+1}/{len(data)} {len(store.keys)}", run=out)
        require(len(store.keys) == 10*len(data), "missing B10 answers")
        ledger.notes(answers=digest(store.path), n=len(store.keys))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--support", choices=gram.SUPPORTS, required=True)
    run(**vars(p.parse_args()))
