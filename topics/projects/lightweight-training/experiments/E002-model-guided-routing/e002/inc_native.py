"""Sharded evaluation of training-free native Qwen routes.

R1 features in the parent are read-only. A job can instead build a private
feature cache by specifying --cache. This only stores Qwen tensors. R2
always changes the support in both feature selection and language input.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import torch

from . import inc_routes as routes
from .cohort import Sample, view_key
from .config import EXP, digest, run_dir
from .extract import qwen_item, TAPS
from .images import load
from .main_table import answer_record, asked_questions, grid
from .records import Store
from .runlog import Ledger, stage, tensor_digest, write_json, progress

BASIS = ("q16-global", "q16.pool")


def same(a, b):
    return all(a[k] == b[k] for k in ("body_sha256", "scores", "input", "question_id", "support", "truth_letter")) and all(
        a["answer"][k] == b["answer"][k] for k in ("ids", "text", "first_token", "library_token", "bf16_tie", "decode_ok"))


def original(source, ids):
    path = source/"answers/main.jsonl"
    if not path.exists():
        return {}
    wanted = {}
    with path.open() as f:
        for line in f:
            x = json.loads(line)
            if x["pair_id"] in ids and x["arm"] == BASIS[0] and x["variant"] == "base":
                assert x["question_id"] not in wanted
                wanted[x["question_id"]] = x
    return wanted


def load_query(host, sample, item, sup, ref, refid, ledger, cache):
    view = item["view_id"]
    rel = Path("features" if sup == "R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
    path = sample.run/rel
    if not path.is_file():
        if not cache:
            raise ValueError("no feature cache for " + view)
        path = cache/rel
    if path.exists():
        f = torch.load(path, weights_only=True, map_location=host.device)
        ledger.add(cache_hits=1)
    else:
        pixels = load(sample.data/item["image"], host.device)
        f, calls = qwen_item(host, ref, pixels)
        ledger.add(query_vision=calls)
        f.update(view_id=view, support_view_id=refid, support=sup, taps=TAPS, image=item["image_sha256"],
                 manifest=sample.manifest_sha256, pixels_sha256=tensor_digest(pixels[0]), ref_z=tensor_digest(ref["z"]))
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".part")
        torch.save({k: v.cpu() if torch.is_tensor(v) else v for k, v in f.items()}, tmp)
        if path.exists():
            raise ValueError("duplicate cache writer")
        tmp.replace(path)
    if (f["view_id"], f["support_view_id"], f["support"], tuple(f["taps"])) != (view, refid, sup, TAPS):
        raise ValueError("wrong query/support cache identity")
    if "manifest" in f:
        assert f["manifest"] == sample.manifest_sha256 and f["image"] == item["image_sha256"]
        assert f["ref_z"] == tensor_digest(ref["z"])
    assert f["z"].shape == (576, 3584) and f["z"].dtype == torch.bfloat16
    return {k: v for k, v in f.items() if isinstance(v, torch.Tensor)}, path


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--kinds", nargs="+", choices=("binary", "type", "location"), default=["binary", "type", "location"])
    p.add_argument("--support", choices=("R1", "R2"), default="R1")
    p.add_argument("--shift", action="store_true")
    p.add_argument("--cache", type=Path)
    p.add_argument("--witness", action="store_true", help="replay one exact cached binary Global answer on first item")
    return p.parse_args()


def assemble(host, q, ids, pos, inp):
    r, ri, v, vi, sel = inp
    packed = host.lm.assemble(ids, pos, [r, v], [ri, vi], prompt=q["body"])
    for idx, values, rows, original_idx in zip((ri, vi), (r, v), (packed.ref_rows, packed.query_rows), packed.index):
        assert torch.equal(packed.embeds[0, rows], values)
        assert torch.equal(packed.pos[:, :, rows], pos.to(v.device).index_select(2, original_idx))
        assert torch.unique(original_idx-idx).numel() == 1
    assert int(packed.pos.max()) == int(pos.max())
    return packed


def identity(inputs):
    r, ri, v, vi, _ = inputs
    return [tensor_digest(x) for x in (r, ri, v, vi)]


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    root, src = run_dir(), args.source.resolve(strict=True)
    assert root != src and src not in root.parents
    if args.cache:
        args.cache = args.cache.resolve()
        top = root.parents[2]
        assert (top/"provenance/initial.json").exists() and args.cache.is_relative_to(top)
        assert args.cache != src and src not in args.cache.parents
    ids = json.loads(args.pairs.read_text())
    sample, variant = Sample(src), ("shift" if args.shift else "base" if args.support == "R1" else "r2")
    if args.shift:
        assert "binary" not in args.kinds
    lookup = {p["pair_id"]: p for p in sample.pairs}
    assert ids and len(set(ids)) == len(ids) and set(ids) <= set(lookup)
    assert len(set(args.arms)) == len(args.arms) and len(set(args.kinds)) == len(args.kinds)
    pairs = [lookup[pid] for pid in ids]
    old = original(src, set(ids)) if args.support == "R1" and not args.shift else {}
    meta = dict(source=str(src), manifest=sample.manifest_sha256, pairs_sha=digest(args.pairs),
                module=digest(__file__), routes=digest(routes.__file__), pilot=digest(EXP/"pilot.json"),
                arms=args.arms, kinds=args.kinds, support=args.support, shift=args.shift)
    write_json(root/"provenance/native.json", meta)
    fingerprint = digest(root/"provenance/native.json")
    ledger = Ledger("inc-native", run=root, extra=dict(fingerprint=fingerprint))
    path = root/"answers/native.jsonl"
    store = Store(path)
    expected = {(a, variant, q["question_id"]) for a in args.arms for q in sample.questions
                if q["pair_id"] in ids and q["kind"] in args.kinds}
    for row in store.all():
        assert row["fingerprint"] == fingerprint and tuple(row["key"]) in expected and row["status"] == "passed"
    checks = root/"acceptance/replay.json"
    with stage(ledger, pairs=len(ids), previous=len(store.keys)):
        host = QwenHost()
        lm = host.lm
        for pi, pair in enumerate(pairs):
            refid = pair["support"][args.support]
            ref = host.features(*load(sample.support_image(refid), host.device))
            ledger.add(ref_vision=1)
            for side, item in sample.sides(pair):
                x, fp = load_query(host, sample, item, args.support, ref, refid, ledger, args.cache)
                seed = item["resized_sha256"]
                if args.witness and not pi and side == "normal":
                    assert old
                    fresh, _ = qwen_item(host, ref, load(sample.data/item["image"], host.device))
                    assert all(torch.equal(x[k], v.to(x[k].device)) for k, v in fresh.items()), "cache not equal to freshly computed Qwen"
                    actual = routes.route(BASIS[1], x, ref["z"], seed)
                    q = next(q for q in sample.questions_of(item["view_id"]) if q["kind"] == "binary")
                    full = lm.ids_for(lm.template(q["body"]), [576, 576])
                    pos = lm.positions(full, grid(host.device))
                    answer = answer_record(lm, assemble(host, q, full, pos, actual), q, actual[-1], "base", "R1")
                    base = old[q["question_id"]]
                    assert same(answer, base)
                    write_json(checks, dict(question=q["question_id"], rows=identity(actual),
                                            features_bitwise=sorted(fresh), answer=answer, passed=True))
                    ledger.add(witness=1, query_vision=1)
                packed_inputs = {}
                for a in args.arms:
                    t = routes.route(a, x, ref["z"], seed)
                    sel = t[-1]
                    sel.update(row_hashes=identity(t), support=args.support, support_view_id=refid,
                               source=str(fp), source_hash=digest(fp))
                    packed_inputs[a] = t
                for q in asked_questions(sample, item, "shift" if args.shift else "base"):
                    if q["kind"] not in args.kinds:
                        continue
                    qid = q["question_id"]
                    full = lm.ids_for(lm.template(q["body"]), [576, 576])
                    pos = lm.positions(full, grid(host.device))
                    done = {}
                    for a, inp in packed_inputs.items():
                        key = (a, variant, qid)
                        if store.has(*key):
                            continue
                        sel = dict(inp[-1])
                        if old and sel["query_mode"] == "q16":
                            assert sel["query_cells"] == old[qid]["selection"]["query_cells"]
                        packed = assemble(host, q, full, pos, inp)
                        sel.update(pos_sha256=tensor_digest(packed.pos), template_sha256=tensor_digest(full))
                        signature = (*sel["row_hashes"], sel["pos_sha256"], sel["template_sha256"])
                        if signature in done:
                            refarm, prior = done[signature]
                            record = dict(prior, selection=sel, reused_from=refarm, seconds=0.)
                            ledger.add(reused=1)
                        else:
                            record = answer_record(lm, packed, q, sel, variant, args.support)
                            if not record["answer"]["decode_ok"]:
                                raise ValueError("decode position mismatch")
                            ledger.add(generations=1, generated_tokens=record["answer"]["steps"])
                            done[signature] = (a, record)
                        record.update(arm=a, fingerprint=fingerprint, test="inc-native")
                        store.put(key, record)
                        ledger.add(records=1)
            progress(f"{pi+1}/{len(pairs)} {pair['pair_id']} {len(store.keys)}/{len(expected)} answers", run=root)
        assert store.keys == expected
        ledger.notes(expected=len(expected), answers_sha=digest(path), witness=args.witness)


if __name__ == "__main__":
    run(arguments())
