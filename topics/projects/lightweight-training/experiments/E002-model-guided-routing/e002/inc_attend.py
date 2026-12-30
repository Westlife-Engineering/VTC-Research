"""Native R1 question-specific selection. One extra full 576+576 prefill per question.

Use layers 8–21 inclusive. The joint arm rewards cells both read by the stem
and poorly explained by the nearby R1 patches at vision block 24. If i,j
are zero-based descending ranks its score is sqrt((576-i)*(576-j))/576.
The integer product gives exactly the same ordering without roundoff.
Break ties in every ranking by raster index. Never rank the reference slot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import inc_native as native
from .cohort import Sample, view_key
from .config import EXP, digest, run_dir
from .features import TAPS, attention_cells, attention_order, summarise_attention
from .inc_relay import selected
from .main_table import answer_record, grid, support_rows
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import pool_reference, topk_stable

ARMS = ("q-attn.pool", "pred24.avg64", "stem24.avg64", "stem24h24.avg64")
BASES = ("q16.pool", "late24.avg64", "div.pool", "full.full")
WAVES = ("fresh01a", "fresh01b")
FILES = ("pilot.json", "e002/inc_attend.py", "e002/inc_native.py", "e002/features.py",
         "e002/lm.py", "e002/main_table.py", "e002/qwen.py", "e002/signals.py")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def arguments(check=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    if check:
        parser.add_argument("--runs", type=Path, nargs="+", required=True)
        parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def accepted(shard, cmd, fp, answers):
    latest = read(shard/"logs/latest.json")
    end = json.loads((shard/"logs/timing.jsonl").read_text().splitlines()[-1])
    require(latest["passed"] and latest["code"] == 0 and latest["stage"] == shard.parent.name
            and latest["name"] == shard.name and latest["argv"][-len(cmd):] == cmd
            and end["event"] == "end" and end["status"] == "passed" and end["fingerprint"] == fp
            and end["notes"]["answers_sha"] == digest(answers), "unverified shard " + str(shard))
    return end["notes"]


def parents(sample, ids):
    """Read the accepted R1 outputs without ever opening a writable store there."""
    root, rows, files = sample.run.parent, {}, {}
    for wave in WAVES:
        cfg = root/f"config/{wave}.queue.json"
        queue = read(cfg)
        snap = root/f"provenance/{wave}/source.json"
        require(queue["stage"] == wave and queue["run"] == str(root)
                and digest(snap) == queue["source_hash"], "parent queue")
        source = read(snap)["files"]
        for job in queue["jobs"]:
            shard = root/"work"/wave/job["name"]
            split = shard/"pairs.json"
            keep = set(read(split))
            if not keep.intersection(ids):
                continue
            path = shard/"provenance/native.json"
            meta, fp = read(path), digest(path)
            cmd = ["e002.inc_native", "--source", str(sample.run), "--pairs", str(split),
                   "--cache", str(root/"cache"), "--arms", *meta["arms"]]
            require(job["run"] == str(shard) and job["cmd"] == cmd and len(keep) == job["n"]
                    and job["pairs_sha256"] == digest(split) == meta["pairs_sha"]
                    and job["data_sha256"] == sample.manifest_sha256 == meta["manifest"]
                    and meta["source"] == str(sample.run) and meta["support"] == "R1" and not meta["shift"]
                    and meta["kinds"] == ["binary", "type", "location"] and set(BASES) <= set(meta["arms"])
                    and meta["pilot"] == digest(EXP/"pilot.json") and meta["module"] == source["e002/inc_native.py"]
                    and meta["routes"] == source["e002/inc_routes.py"], "parent provenance")
            answers = shard/"answers/native.jsonl"
            end = accepted(shard, cmd, fp, answers)
            files[str(shard)] = dict(answers=end["answers_sha"], queue=digest(cfg), metadata=fp,
                                     source=queue["source_hash"], pairs=meta["pairs_sha"])
            with answers.open() as stream:
                for line in stream:
                    r = json.loads(line)
                    a, qid = r["arm"], r["question_id"]
                    if a not in BASES or r["pair_id"] not in ids:
                        continue
                    require((a, qid) not in rows and r["pair_id"] in keep and r["test"] == "inc-native"
                            and r["fingerprint"] == fp and r["support"] == "R1" and r["variant"] == "base"
                            and r["status"] == "passed" and r["key"] == [a, "base", qid], "parent key")
                    rows[a, qid] = r
    require(set(rows) == {(a, q["question_id"]) for q in sample.questions
                          if q["pair_id"] in ids for a in BASES}, "incomplete parents")
    return rows, files


def metadata(sample, ids, sha, files):
    return dict(schema="e002/attend-v1", source=str(sample.run), manifest=sample.manifest_sha256,
                pairs=ids, pairs_sha=sha, parents=files, support="R1", arms=list(ARMS),
                layers=[8, 21], full_prefill=[576, 576], source_files={f:digest(EXP/f) for f in FILES})


def cache(sample, pair, item, device):
    path = sample.run.parent/"cache/features/qwen"/(view_key(item["view_id"])+".pt")
    x = torch.load(path, weights_only=True, map_location=device)
    require(x["manifest"] == sample.manifest_sha256 and x["image"] == item["image_sha256"]
            and x["view_id"] == item["view_id"] and x["support"] == "R1" and tuple(x["taps"]) == TAPS
            and x["support_view_id"] == pair["support"]["R1"] and x["z"].shape == (576, 3584)
            and x["z"].dtype == torch.bfloat16 and x["dev"].shape == (len(TAPS), 576)
            and torch.isfinite(x["z"]).all() and torch.isfinite(x["dev"]).all(), "wrong or corrupt R1 cache")
    info = dict(source=str(path), source_hash=digest(path), support="R1", support_view_id=x["support_view_id"])
    return x, info


def orders(record, deviation):
    pred = attention_cells(record)
    stem = attention_order(dict(pred=record["stem"], query_rows=record["query_rows"]))
    late = topk_stable(deviation, 576)
    product = (576 - torch.tensor(stem).argsort()) * (576 - torch.tensor(late).argsort())
    return dict(zip(ARMS, (pred["order"], pred["order"][:24], stem[:24], topk_stable(product, 24))))


def capture(lm, packed, q, origin, fp):
    """Mirror main_table.Runner.read_attention including the option rows."""
    rows = torch.cat((packed.stem_rows.new_tensor([packed.pred_row]), packed.stem_rows, packed.option_rows))
    require(packed.stem_rows.numel() > 0, "empty stem")
    slots = dict(ref_raw=packed.ref_rows, qry_raw=packed.query_rows)
    record = summarise_attention(lm.attention(packed, rows), packed, slots)
    record.update(question_id=q["question_id"], pred_row=packed.pred_row, stem_rows=packed.stem_rows.cpu(),
                  option_rows=packed.option_rows.cpu(), query_rows=packed.query_rows.cpu(),
                  ref_rows=packed.ref_rows.cpu(), origin=origin, fingerprint=fp)
    return record


def raw_path(shard, qid):
    return shard/"answers/attention"/(view_key(qid)+".pt")


def evaluate(host, q, ref, pools, x, info, parents_by_key, store, prior, fp, ledger, replay):
    lm, qid = host.lm, q["question_id"]
    shard = ledger.run
    ids = lm.ids_for(lm.template(q["body"]), [576, 576])
    pos = lm.positions(ids, grid(host.device))
    idx = torch.arange(576, device=host.device)
    full = (ref, idx, x["z"], idx, {})
    packed = native.assemble(host, q, ids, pos, full)
    origin = dict(info, row_hashes=native.identity(full), template_sha256=tensor_digest(ids),
                  pos_sha256=tensor_digest(packed.pos))
    base = parents_by_key["full.full", qid]
    require(all(base["selection"][k] == v for k, v in origin.items()), "full input changed")
    if replay:
        path = shard/"acceptance/replay.json"
        if not path.exists():
            witness = answer_record(lm, packed, q, origin, "base", "R1")
            require(native.same(witness, base), "full.full replay")
            write_json(path, dict(fingerprint=fp, answer=witness, parent=base["key"]))
            ledger.add(witness=1, witness_tokens=witness["answer"]["steps"])
    path = raw_path(shard, qid)
    if not path.exists():
        record = capture(lm, packed, q, origin, fp)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(record, tmp)
        tmp.replace(path)
        ledger.add(full_prefills=1, full_tokens=int(ids.numel()))
    else:
        record = torch.load(path, weights_only=True, map_location="cpu")
        require(record["fingerprint"] == fp and record["question_id"] == qid
                and record["origin"] == origin, "stale attention")
        ledger.add(resumed_prefills=1)
    sha = digest(path)
    ranked = orders(record, x["dev"][TAPS.index(24)])
    done = {}
    for arm, order in ranked.items():
        n = 16 if arm == ARMS[0] else 64
        r, anchors = pools[n]
        cells = torch.tensor(sorted(order), device=host.device)
        inp = (r, anchors, x["z"].index_select(0, cells), cells, {})
        comp = native.assemble(host, q, ids, pos, inp)
        sel = dict(info, order=order, query_cells=cells.tolist(), ref_anchors=anchors.tolist(),
                   row_hashes=native.identity(inp), pos_sha256=tensor_digest(comp.pos),
                   template_sha256=origin["template_sha256"], attention_sha256=sha)
        matched = parents_by_key[BASES[int(n == 64)], qid]["selection"]
        require(matched["row_hashes"][:2] == sel["row_hashes"][:2], "pool changed")
        signature = tuple(sel["row_hashes"])
        key = (arm, "base", qid)
        if key in prior:
            row = prior[key]
            require(row["selection"] == sel, "stale selection")
        else:
            if signature in done:
                first = done[signature]
                row = {k:v for k,v in first.items() if k not in ("key", "status")}
                row.update(selection=sel, reused_from=first["arm"], seconds=0.)
                ledger.add(reused=1)
            else:
                row = answer_record(lm, comp, q, sel, "base", "R1")
                require(row["answer"]["decode_ok"], "decode position")
                ledger.add(generations=1, generated_tokens=row["answer"]["steps"], compressed_tokens=row["input"]["length"])
            row.update(arm=arm, fingerprint=fp, test="inc-attend")
            store.put(key, row)
            ledger.add(records=1)
        done.setdefault(signature, row)


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    root, src = run_dir(), args.source.resolve(strict=True)
    require(not any(root.is_relative_to(p) for p in (src, src.parent/"cache",
                    *(src.parent/"work"/wave for wave in WAVES))), "protected path")
    sample = Sample(src)
    pairs = selected(sample, args.pairs)
    ids = [p["pair_id"] for p in pairs]
    old, files = parents(sample, set(ids))
    meta = metadata(sample, ids, digest(args.pairs), files)
    path = root/"provenance/attend.json"
    if not path.exists():
        write_json(path, meta)
    require(read(path) == meta, "changed metadata")
    fp = digest(path)
    store = Store(root/"answers/attend.jsonl")
    expected = {(a, "base", qid) for name, qid in old if name == "full.full" for a in ARMS}
    prior = {tuple(row["key"]):row for row in store.all()}
    require(set(prior) <= expected and all(r["fingerprint"] == fp and r["status"] == "passed"
                                           for r in prior.values()), "stale answers")
    ledger = Ledger("inc-attend", run=root, extra=dict(fingerprint=fp))
    with stage(ledger, pairs=len(ids), previous=len(prior)):
        host = QwenHost()
        for i, pair in enumerate(pairs):
            ref = support_rows(host, sample, pair["support"]["R1"])
            pools = {n*n:pool_reference(ref, (24, 24), n, n) for n in (4, 8)}
            ledger.add(ref_vision=1)
            for side, item in sample.sides(pair):
                x, info = cache(sample, pair, item, host.device)
                require(tensor_digest(ref) == x["ref_z"], "reference merger changed")
                ledger.add(cache_hits=1)
                for q in sample.questions_of(item["view_id"]):
                    replay = i == 0 and side == "normal" and q["kind"] == "binary"
                    evaluate(host, q, ref, pools, x, info, old, store, prior, fp, ledger, replay)
            progress(f"{i+1}/{len(pairs)} {pair['pair_id']} {len(store.keys)}/{len(expected)}", run=root)
        require(store.keys == expected, "missing answers")
        ledger.notes(expected=len(expected), answers_sha=digest(store.path),
                     replay_sha=digest(root/"acceptance/replay.json"))


if __name__ == "__main__":
    run(arguments())
