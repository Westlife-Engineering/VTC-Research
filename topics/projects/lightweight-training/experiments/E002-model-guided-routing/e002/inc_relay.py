"""AD binary path intervention. Each shard has a private E002_RUN.

Entry code XY means raw rows from X and comparison rows from Y in the query
image, with N normal and V visible. Replay AB<-CD takes all 28 *inputs* to
the comparison rows of CD. Raw rows precede those rows, so they still follow
AB. The visual end delimiter and the entire downstream text run freely.
Mixed prompts have no new ground-truth labels. The recorded question_id is
the raw receiver's ID solely for matching to the frozen prompt.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from .config import digest, run_dir
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest

SCHEMA = "e002/relay-ad-v1"
SIDES = {"N": "normal", "V": "visible"}
ENTRY = ("NN", "VN", "NV", "VV")
# Reuse the four diagonal identity replays in all three crossing tables.
TABLES = {"fixedN": ("NN", "VN"), "fixedV": ("NV", "VV"), "natural": ("NN", "VV")}
CROSSES = [(s, s) for s in ENTRY] + [(a, b) for x, y in TABLES.values() for a, b in ((x, y), (y, x))]
SETTINGS = (["entry:" + code for code in ENTRY] +
            [f"cmp:{a}<-{b}" for a, b in CROSSES] + ["raw:NN<-NV"])


def pair_list(path):
    values = json.loads(path.read_text())
    if not isinstance(values, list) or not values or not all(isinstance(x, str) for x in values):
        raise ValueError("expected a nonempty JSON list of pair IDs")
    if len(set(values)) != len(values):
        raise ValueError("duplicate pair IDs")
    return values


def selected(sample, path):
    ids = pair_list(path)
    lookup = {p["pair_id"]: p for p in sample.pairs}
    if not set(ids) <= set(lookup):
        raise ValueError("unknown pair IDs")
    return [lookup[x] for x in ids]


def questions(sample, pair):
    q = {}
    for side, name in SIDES.items():
        q[side], = [row for row in sample.questions_of(pair[name]["view_id"]) if row["kind"] == "binary"]
        if q[side]["pair_id"] != pair["pair_id"] or q[side]["role"] != name:
            raise ValueError("question and pair differ")
    if q["N"]["prompt"] != q["V"]["prompt"]:
        raise ValueError("cannot cross distinct prompts")
    return q


def parent_bases(source, ids):
    """Plain open only. Store's constructor would try to mkdir in the parent."""
    bases = {}
    with (source / "answers/main.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if (row.get("status") == "passed" and row["variant"] == "base" and row["arm"] == "ad-paired"
                    and row["kind"] == "binary" and row["pair_id"] in ids):
                if row["question_id"] in bases:
                    raise ValueError("duplicate AD parent")
                bases[row["question_id"]] = row
    if len(bases) != 2 * len(ids):
        raise ValueError("incomplete AD parent")
    return bases


def same(a, b):
    return (a["scores"] == b["scores"] and a["body_sha256"] == b["body_sha256"] and
            all(a["answer"][f] == b["answer"][f]
                for f in ("ids", "text", "first_token", "library_token", "bf16_tie")))


@contextmanager
def layer_io(lm, packed, rows, donor=None):
    """Capture or clamp prefill layer inputs on any aligned row set, decode via the resulting KV cache."""
    import torch
    layers = lm.text.layers
    length = packed.embeds.shape[1]
    if (not len(rows) or int(rows.min()) < 0 or int(rows.max()) >= length or
            len(rows.unique()) != len(rows) or (donor is not None and len(donor) != len(layers))):
        raise ValueError("invalid replay shape")
    trace, changed, gap, calls = [], [], [], [0] * len(layers)
    result = {"trace": trace}

    def pre(i):
        def apply(layer, args):
            hidden = args[0]
            if hidden.shape[1] == 1:
                if not calls[i]:
                    raise ValueError("decode before prefill")
                calls[i] += 1
                return
            if hidden.shape != packed.embeds.shape or calls[i] or len(trace) != i:
                raise ValueError("expected exactly one ordered prefill per layer")
            calls[i] += 1
            before = hidden[0].index_select(0, rows)
            if donor is None:
                trace.append(before)
                return
            target = donor[i]
            if target.shape != before.shape or target.dtype != before.dtype or target.device != before.device:
                raise ValueError("incompatible donor")
            out = hidden.clone()
            out[0].index_copy_(0, rows, target)
            after = out[0].index_select(0, rows)
            trace.append(after)
            changed.append((after != before).any(-1).sum())
            gap.append((after.float() - before.float()).abs().max())
            return (out, *args[1:])
        return apply

    handles = []
    try:
        for i, layer in enumerate(layers):
            handles.append(layer.register_forward_pre_hook(pre(i)))
        yield result
        if len(trace) != len(layers) or len(set(calls)) != 1:
            raise ValueError("missing decoder calls")
        result["layers"] = len(trace)
        result["decode_steps"] = calls[0] - 1
        if donor is not None:
            if not bool(torch.stack([(x == y).all() for x, y in zip(trace, donor)]).all()):
                raise ValueError("clamped rows differ from donor")
            result.update(changed=torch.stack(changed).tolist(), max_abs=torch.stack(gap).tolist())
    finally:
        for handle in handles:
            handle.remove()


def align(a, b, allowed):
    """Same text, coordinate system, sequence and non-treated embeddings."""
    import torch
    for field in ("input_ids", "pos", "ref_rows", "query_rows", "stem_rows", "option_rows"):
        if not torch.equal(getattr(a, field), getattr(b, field)):
            raise ValueError(f"unaligned {field}")
    mask = (a.embeds[0] != b.embeds[0]).any(-1)
    mask[allowed] = False
    if bool(mask.any()) or a.pred_row != b.pred_row:
        raise ValueError("unexpected difference outside intervention")


def run_pair(host, sample, pair, store, ledger, bases, metadata):
    import torch
    from .images import load
    from .main_table import RAW, CMP, answer_record

    pid = pair["pair_id"]
    q = questions(sample, pair)
    ref = load(sample.support_image(pair["support"]["R1"]), host.device)[0]
    feats = {s: host.pair(ref, load(sample.data / sample.items[q[s]["view_id"]]["image"], host.device)[0], taps=())
             for s in SIDES}
    ledger.add(vision_passes=4, comparison_encodes=2, comparison_aggregates=2)
    reference = (feats["N"]["ref"]["z"], feats["N"]["cmp_ref"])
    if not (torch.equal(reference[0], feats["V"]["ref"]["z"]) and torch.equal(reference[1], feats["V"]["cmp_ref"])):
        raise ValueError("support differs between donors")
    packs = {a+b: host.pack(q[a]["body"], reference, (feats[a]["qry"]["z"], feats[b]["cmp_qry"]))
             for a, b in ENTRY}
    del feats
    base = packs["NN"]
    rows = base.query_rows
    if len(rows) != RAW + CMP or len(base.ref_rows) != RAW + CMP or not bool((rows.diff() == 1).all()):
        raise ValueError("unexpected AD packing")
    for a, b in ENTRY:
        align(packs[a+b], packs[a+a], rows[RAW:])
        align(packs[a+b], packs[b+b], rows[:RAW])
    paths = {"raw": rows[:RAW], "cmp": rows[RAW:]}
    common = metadata | dict(ref_view=pair["support"]["R1"], views={s: x["view_id"] for s, x in q.items()},
                             pos_sha256=tensor_digest(base.pos), query_start=int(rows[0]),
                             area_visible=q["V"]["area_bin"], reference_sha256=tensor_digest(base.embeds[0, base.ref_rows]))
    results, banks = {}, {}

    def forward(receiver, slot="entry", donor=None):
        setting = f"{slot}:{receiver}" + (f"<-{donor}" if donor else "")
        if donor and store.has(pid, setting):
            return
        pack = packs[receiver]
        where = paths[slot] if donor else rows
        bank = banks[donor][slot] if donor else None
        selection = dict(receiver=receiver, donor=donor, slot=slot,
                         start=int(where[0]), end=int(where[-1]) + 1)
        with layer_io(host.lm, pack, where, bank) as info:
            record = answer_record(host.lm, pack, q[receiver[0]], selection, "relay", "R1")
        ledger.add(answer_forwards=1, decode_forwards=record["answer"]["steps"] - 1)
        trace = info.pop("trace")
        if info["layers"] != 28 or info["decode_steps"] != record["answer"]["steps"] - 1:
            raise ValueError("not all layers or decode steps instrumented")
        if donor is None:
            # Clone comparison rows so only one full raw trajectory (NV) needs to survive.
            banks[receiver] = {"cmp": [x[RAW:].clone() for x in trace]}
            if receiver == "NV":
                banks[receiver]["raw"] = [x[:RAW] for x in trace]
            results[receiver] = record
            if receiver[0] == receiver[1] and not same(record, bases[record["question_id"]]):
                raise ValueError("natural endpoint differs from parent")
        else:
            if receiver == donor or slot == "raw":
                if any(info["changed"]) or not same(record, results[receiver]):
                    raise ValueError("identity or reverse-causal control failed")
            elif receiver[1] == donor[1] and info["changed"][0]:
                raise ValueError("fixed comparison changed at layer 1")
        hashes = {name: tensor_digest(pack.embeds[0, indices]) for name, indices in paths.items()}
        record.update(common, test="inc-relay", arm="ad-relay", setting=setting, intervention=info, input_sha256=hashes)
        if not store.has(pid, setting):
            store.put((pid, setting), record)
            ledger.add(records=1)

    for code in ENTRY:
        forward(code)
    for receiver, donor in CROSSES:
        forward(receiver, "cmp", donor)
    forward("NN", "raw", "NV")


def safe_output(source, run):
    for path in (run, run / "answers/relay.jsonl", run / "logs/timing.jsonl", run / "progress/LATEST.md"):
        resolved = path.resolve()
        if resolved == source or source in resolved.parents or (resolved != run and run not in resolved.parents):
            raise ValueError("relay output must stay in the independent shard")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--mode", choices=["ad"], required=True)
    args = parser.parse_args()
    source, run = args.source.resolve(strict=True), run_dir()
    safe_output(source, run)
    import torch
    from .cohort import Sample
    from .adcopilot import ADHost
    sample = Sample(source)
    pairs = selected(sample, args.pairs)
    ids = {p["pair_id"] for p in pairs}
    metadata = dict(schema=SCHEMA, source=str(source), manifest_sha256=sample.manifest_sha256,
                    pairs_sha256=digest(args.pairs), relay_sha256=digest(__file__),
                    parent_sha256=digest(source / "answers/main.jsonl"))
    store = Store(run / "answers/relay.jsonl")
    for row in store.all():
        if (row["pair_id"] not in ids or row["setting"] not in SETTINGS or
                any(row[k] != v for k, v in metadata.items())):
            raise ValueError("foreign or stale rows in this shard")
    pending = [p for p in pairs if any(not store.has(p["pair_id"], s) for s in SETTINGS)]
    if not pending:
        return
    ledger = Ledger("inc-relay:ad", run=run, extra=metadata)
    with torch.no_grad(), stage(ledger, pairs=len(pending)):
        bases = parent_bases(source, ids)
        host = ADHost()
        for pair in pending:
            run_pair(host, sample, pair, store, ledger, bases, metadata)
            progress(f"inc-relay AD {pair['pair_id']} complete", run=run)


if __name__ == "__main__":
    main()
