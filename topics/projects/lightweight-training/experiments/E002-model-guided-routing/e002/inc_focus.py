"""Native choice probe on frozen late24.avg64 inputs. Single-process, one unpadded item.

Only the last prefill attention output at layers 15..21 gets an additive
correction, anchored to the stock SDPA row. Each trajectory separately
preserves its current prediction->query mass per head. The shuffle arm
permutes the proposed weights within groups of four similar stock weights.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from . import inc_native, inc_routes, lm as engine
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_relay import selected
from .main_table import answer_record, asked_questions, grid
from .questions import NONE
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

BASE = "late24.avg64"
ARMS = ("identity", "focus", "no-ref", "shuffle")
LAYERS = tuple(range(15, 22))
KINDS = ("type", "location")
REMOVED = 1152 - 88


def require(ok, message):
    if not ok:
        raise ValueError(message)


def arguments(check=False):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "pairs", "baseline"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--variants", nargs="+", choices=("base", "shift"), default=["base"])
    if check:
        p.add_argument("--runs", type=Path, nargs="+", required=True)
        p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    require(len(set(args.variants)) == len(args.variants), "duplicate variant")
    return args


def content_rows(tok, input_ids, option_rows, menu, options):
    """Match only the displayed option phrases. No answers or targets enter the selector."""
    rows = option_rows.tolist()
    require(rows and rows == list(range(rows[0], rows[-1]+1)) and rows[0] >= 105, "option span")
    seq = input_ids[0, rows[0]+REMOVED:rows[-1]+REMOVED+1].tolist()
    groups = {}
    cursor = 0
    for letter in sorted(menu):
        phrase = tok.encode(" " + options[letter], add_special_tokens=False)
        found = [i for i in range(len(seq)) if seq[i:i+len(phrase)] == phrase]
        require(len(found) == 1 and found[0] >= cursor and phrase, "option tokens not unique/ordered")
        i = found[0]
        cursor = i+len(phrase)
        if menu[letter] != NONE:
            groups[letter] = rows[i:cursor]
    require(len(groups) == len(menu)-1 and len(groups) in (4, 8), "unexpected menu")
    return groups


def specificity(logits, widths, zones):
    """H x tokens x (64+24) -> two 24-vectors. Give each phrase equal weight."""
    def phrases(x):
        probs = x.softmax(-1)
        return torch.stack([chunk.mean(1) for chunk in probs.split(widths, dim=1)], 1).clamp_min(1e-30).log()

    ref = phrases(logits[..., :64]).index_select(-1, zones)
    qry = phrases(logits[..., 64:])
    return torch.stack([(qry-ref).std(1, unbiased=False).mean(0), qry.std(1, unbiased=False).mean(0)])


def redistribute(stock, scores, arm):
    """Return target weights H x 24 and the unpermuted proposal, using midranks on ties."""
    if arm == "identity":
        return stock, stock
    require(arm in ARMS and stock.size(-1) == 24, "invalid arm or slot width")
    x = scores[int(arm == "no-ref")]
    ranks = (x[:, None] > x).sum(1) + .5*((x[:, None] == x).sum(1)-1)
    proposed = stock*(1 + ranks/23)
    proposed = proposed * (stock.sum(-1, keepdim=True)/proposed.sum(-1, keepdim=True).clamp_min(1e-30))
    if arm != "shuffle":
        return proposed, proposed
    order = stock.argsort(dim=-1, stable=True)
    donor = order.reshape(-1, 6, 4).roll(1, dims=-1).flatten(1)
    return torch.empty_like(stock).scatter_(1, order, proposed.gather(1, donor)), proposed


def encode_weights(matrix):
    return base64.b64encode(matrix.detach().float().cpu().contiguous().numpy().tobytes()).decode("ascii")


def extra_macs(length, content, heads=28, width=128):
    # FP32 Q@K for phrase rows and prediction row plus delta@V.
    # Does not include softmax, reduction, ranking, I/O, or the ordinary forward.
    return len(LAYERS)*heads*width*(88*content + length + 24)


@contextmanager
def intervene(packed, groups, cells, arm):
    require(arm in ARMS and packed.pred_row == packed.embeds.size(1)-1, "prediction layout")
    dev = packed.embeds.device
    tokens = [i for indices in groups.values() for i in indices]
    require(104 < min(tokens) <= max(tokens) < packed.pred_row, "option rows outside causal prefix")
    visual = torch.cat((packed.ref_rows, packed.query_rows))
    require(visual.tolist() == list(range(15, 79))+list(range(81, 105)), "visual layout")
    token_ids = torch.tensor(tokens, device=dev)
    widths = [len(rows) for rows in groups.values()]
    zones = (cells//72)*8 + cells%24//3
    log = []
    table, key_name = engine.ALL_ATTENTION_FUNCTIONS, engine.ATTENTION_NAME
    original = table[key_name]
    require(original is engine._attention and engine._REQUEST is None, "inherited attention patch")

    def attention(module, query, key, value, attention_mask=None, dropout=0., scaling=None, is_causal=None, **kw):
        out, other = original(module, query, key, value, attention_mask, dropout, scaling, is_causal, **kw)
        layer = module.layer_idx+1
        if query.shape[2] == 1 or layer not in LAYERS:
            return out, other
        n, h, length, dim = query.shape
        require(n == 1 and length == key.shape[2] == packed.pred_row+1 and attention_mask is None
                and not dropout and scaling is not None and is_causal is not False
                and query.dtype == key.dtype == value.dtype == out.dtype == torch.bfloat16
                and out.shape == (n, length, h, dim) and layer == LAYERS[len(log)], "unexpected SDPA call")
        keys = engine.repeat_kv(key, module.num_key_value_groups)[0].float()
        option_logits = torch.bmm(query[0].index_select(1, token_ids).float(),
                                  keys.index_select(1, visual).transpose(1, 2))*scaling
        scores = specificity(option_logits, widths, zones)
        full = torch.bmm(query[0, :, -1:, :].float(), keys.transpose(1, 2))*scaling
        stock = full.squeeze(1).softmax(1).index_select(1, packed.query_rows)
        target, proposal = redistribute(stock, scores, arm)
        values = engine.repeat_kv(value, module.num_key_value_groups)[0].index_select(1, packed.query_rows)
        delta = torch.bmm((target-stock).unsqueeze(1), values.float()).squeeze(1)
        before = out[0, -1]
        after = (before.float()+delta).to(before.dtype)
        error = (stock.sum(1)-target.sum(1)).abs().max()
        multiset = (target.sort(1).values-proposal.sort(1).values).abs().max()
        gap = (after.float()-before.float()).abs()
        require(float(error) < 1e-6 and float(multiset) == 0 and torch.isfinite(scores).all().item()
                and torch.isfinite(gap).all().item(), "weight invariant")
        log.append(dict(layer=layer, scores=scores.tolist(), stock=encode_weights(stock),
                        target=encode_weights(target), mass_error=float(error), multiset_error=float(multiset),
                        gap=float(gap.max()), changed=int((gap > 0).sum())))
        out = out.clone()
        out[0, -1] = after
        return out, other

    table[key_name] = attention
    try:
        yield log
        require([r["layer"] for r in log] == list(LAYERS), "focus layers missing")
    finally:
        table[key_name] = original


def baseline(sample, path, qids):
    rows, files = {}, {}
    for run in sorted(path.glob("late-*")):
        meta_path = run/"provenance/native.json"
        meta = json.loads(meta_path.read_text())
        fp = digest(meta_path)
        require(meta["source"] == str(sample.run) and meta["manifest"] == sample.manifest_sha256
                and meta["pilot"] == digest(EXP/"pilot.json") and meta["support"] == "R1" and not meta["shift"]
                and BASE in meta["arms"] and set(meta["kinds"]) == set(KINDS), "wrong baseline provenance")
        answers = run/"answers/native.jsonl"
        pair_file = run/"pairs.json"
        shard = set(json.loads(pair_file.read_text()))
        end = json.loads((run/"logs/timing.jsonl").read_text().splitlines()[-1])
        files[run.name] = dict(meta=fp, answers=digest(answers), pairs=digest(pair_file))
        require(end["status"] == "passed" and end["event"] == "end" and end["fingerprint"] == fp
                and end["notes"]["answers_sha"] == files[run.name]["answers"]
                and files[run.name]["pairs"] == meta["pairs_sha"], "unverified baseline")
        with answers.open() as f:
            for line in f:
                row = json.loads(line)
                qid = row["question_id"]
                if row["arm"] != BASE or qid not in qids:
                    continue
                require(row["pair_id"] in shard and qid not in rows and row["fingerprint"] == fp and row["key"] == [BASE, "base", qid]
                        and row["variant"] == "base" and row["support"] == "R1" and row["status"] == "passed"
                        and row["answer"]["decode_ok"] and row["test"] == "inc-native", "wrong baseline row")
                rows[qid] = row
    require(set(rows) == set(qids), "missing baseline")
    return rows, files


def metadata(args, sample, ids, files):
    return dict(schema="e002/focus-v1", source=str(sample.run), manifest=sample.manifest_sha256,
                pairs=ids, pairs_sha=digest(args.pairs), pilot=digest(EXP/"pilot.json"),
                baseline=str(args.baseline.resolve()), files=files, variants=args.variants,
                arms=list(ARMS), layers=list(LAYERS), route=BASE, support="R1",
                module=digest(__file__), lm=digest(engine.__file__), routes=digest(inc_routes.__file__),
                native=digest(inc_native.__file__), table=digest(EXP/"e002/main_table.py"))


def expected(sample, pairs, variants):
    ids = {p["pair_id"] for p in pairs}
    return {(a, v, q["question_id"]) for a in ARMS for v in variants for q in sample.questions
            if q["kind"] in KINDS and q["pair_id"] in ids}


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    root, source = run_dir(), args.source.resolve(strict=True)
    require(not root.is_relative_to(source) and not root.is_relative_to(args.baseline.resolve()), "unsafe output")
    sample = Sample(source)
    pairs = selected(sample, args.pairs)
    keys = expected(sample, pairs, args.variants)
    old, files = baseline(sample, args.baseline, {k[-1] for k in keys})
    meta = metadata(args, sample, [p["pair_id"] for p in pairs], files)
    path = root/"provenance/focus.json"
    if path.exists():
        require(json.loads(path.read_text()) == meta, "provenance changed")
    else:
        write_json(path, meta)
    fp = digest(path)
    store = Store(root/"answers/focus.jsonl")
    for row in store.all():
        require(row["status"] == "passed" and tuple(row["key"]) in keys and row["fingerprint"] == fp, "stale rows")
    ledger = Ledger("inc-focus", run=root, extra=dict(fingerprint=fp))
    with stage(ledger, pairs=len(pairs), previous=len(store.keys)):
        host = QwenHost()
        lm = host.lm
        require(lm.n_layers == 28 and lm.text.config.num_attention_heads == 28
                and lm.text.config.hidden_size == 3584 and not torch.backends.cuda.matmul.allow_tf32,
                "expected pinned Qwen and FP32 diagnostics")
        witnessed = set()
        for index, pair in enumerate(pairs):
            refid = pair["support"]["R1"]
            ref = host.features(*load(sample.support_image(refid), host.device))
            ledger.add(ref_vision=1)
            for _, item in sample.sides(pair):
                x, feature = inc_native.load_query(host, sample, item, "R1", ref, refid, ledger, None)
                inp = inc_routes.route(BASE, x, ref["z"], item["resized_sha256"])
                sel = dict(inp[-1], row_hashes=inc_native.identity(inp), support="R1", support_view_id=refid,
                           source=str(feature), source_hash=digest(feature))
                for variant in args.variants:
                    for q in asked_questions(sample, item, variant):
                        if q["kind"] not in KINDS:
                            continue
                        qid = q["question_id"]
                        prior = old[qid]
                        full = lm.ids_for(lm.template(q["body"]), [576, 576])
                        pos = lm.positions(full, grid(host.device))
                        packed = inc_native.assemble(host, q, full, pos, inp)
                        cur = dict(sel, pos_sha256=tensor_digest(packed.pos), template_sha256=tensor_digest(full))
                        require(all(cur[k] == prior["selection"][k] for k in cur
                                    if not (variant == "shift" and k in ("pos_sha256", "template_sha256"))),
                                "packed input differs from baseline")
                        groups = content_rows(lm.tok, full, packed.option_rows, q["menu"], q["options"])
                        first = variant == "base" and q["kind"] not in witnessed
                        if first:
                            witnessed.add(q["kind"])
                        for arm in ARMS:
                            key = (arm, variant, qid)
                            if store.has(*key):
                                continue
                            reuse = arm == "identity" and variant == "base" and not first
                            if reuse:
                                record = {k: v for k, v in prior.items() if k not in ("key", "status")}
                                record.update(reused_from=BASE, seconds=0.)
                                ledger.add(reused=1)
                                trace, macs = [], 0
                            else:
                                with intervene(packed, groups, inp[3], arm) as trace:
                                    record = answer_record(lm, packed, q, cur, variant, "R1")
                                require(record["answer"]["decode_ok"] and lm.text.config._attn_implementation == "sdpa",
                                        "decode or SDPA restore")
                                if first and arm == "identity":
                                    require(inc_native.same(record, prior), "identity replay failed")
                                    ledger.add(witness=1)
                                macs = extra_macs(packed.pred_row+1, sum(map(len, groups.values())))
                                ledger.add(generations=1, generated_tokens=record["answer"]["steps"], extra_macs=macs)
                            record.update(arm=arm, test="inc-focus", fingerprint=fp, content=groups,
                                          trace=trace, extra_macs=macs, replay=first and arm == "identity")
                            store.put(key, record)
                            ledger.add(records=1)
            progress(f"{index+1}/{len(pairs)} {pair['pair_id']} {len(store.keys)}/{len(keys)} answers", run=root)
        require(store.keys == keys, "incomplete shard")
        ledger.notes(expected=len(keys), answers_sha=digest(store.path), witnessed=sorted(witnessed))


if __name__ == "__main__":
    run(arguments())
