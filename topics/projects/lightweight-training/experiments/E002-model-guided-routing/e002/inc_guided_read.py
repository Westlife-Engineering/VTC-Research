"""D6.8. Conditional Q→support routing on P R1 core12.pool.

12 raster-ordered readers and 16 unmodified support means. Each vote is
one of the five cached H16 global matches of the locally worst sub-block.
Moving the row map by +5 means source i goes to (i+5) mod 12. Only static
visual votes move, never activations. No query sees future language keys.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
import json
import math
from pathlib import Path

import torch

from . import inc_few_readers as few, lm as engine
from .cohort import Sample, view_key
from .config import EXP, VISION_END, VISION_START, digest, run_dir
from .features import TAPS
from .images import load
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

BASE = few.BASE
OLD = (BASE, "odds.all")
ROUTES = ("match", "geo", "roll", "shift")
NEW = tuple(p+"."+s for p in ("p1", "p36") for s in ROUTES)
AUDIT = "8dec57e64201872a5efe3363a5e7117561c8a3cc546a1080ad49ea33c513954d"
FILES = (*few.FILES, "e002/inc_guided_read.py")
METRICS = ("p_before", "p_target", "p_after", "mass_error", "odds_error", "sum_error",
           "nonref_error", "leak", "condition_error", "tv", "u_before", "u_after",
           "u_distance", "u_angle_rad", "zero_norm", "delta_max", "bf16_max",
           "rows_changed", "untouched_error")
REF = slice(15, 31)


def vote_maps(cells, positions):
    assert cells == sorted(set(cells)) and len(cells) == 12 and 0 <= cells[0] <= cells[-1] < 576
    assert positions.shape == (12, 5) and positions.dtype == torch.long
    assert bool(((positions >= 0) & (positions < 2304)).all())
    assert bool((positions.sort(-1).values.diff(dim=-1) > 0).all())

    def bins(a):
        pool = (a // 144)*4 + (a % 24)//6
        return (pool[..., None] == torch.arange(16, device=a.device)).sum(1)
    votes = bins(positions // 4)
    geo = bins(torch.tensor(cells, device=positions.device)[:, None])*5
    return dict(match=votes, geo=geo, roll=votes.roll(5, 0),
                shift=votes.view(12, 4, 4).roll((2, 2), (1, 2)).view(12, 16))


def correction(q, k, v, rows, scale, votes, odds):
    """Compute live mass at this layer, then edit only its conditional distribution.

    Returned probabilities are diagnostics for CPU tests. All arithmetic prior
    to the additive residual on top of stock SDPA uses float32.
    """
    assert odds in (1, 36) and k.shape == v.shape and k.shape[1] == 45
    assert votes.shape == (12, 16) and rows.shape == (12,)
    logits = torch.bmm(q.index_select(1, rows).float(), k.float().transpose(1, 2))*scale
    future = torch.arange(45, device=q.device)[None, :] > rows[:, None]
    logits.masked_fill_(future[None], -torch.inf)
    original = logits.softmax(-1)
    p0 = original[:, :, REF].sum(-1)
    if odds == 36:
        centered = logits - logits.amax(-1, keepdim=True)
        centered[:, :, REF] += math.log(36.)
        target = centered.softmax(-1)
    else:
        target = original
    p = target[:, :, REF].sum(-1)
    expected = odds*p0/(1.+(odds-1.)*p0)
    ref_logits = logits[:, :, REF]
    w = ref_logits.softmax(-1)
    biased = w * (1. + votes.float())
    biased = biased / biased.sum(-1, keepdim=True)
    check = (ref_logits - ref_logits.amax(-1, keepdim=True) + votes.float().log1p()).softmax(-1)
    edited = target.clone()
    edited[:, :, REF] = p[..., None] * biased
    after = edited[:, :, REF].sum(-1)
    delta = torch.bmm(edited-original, v.float())
    u, u1 = (torch.bmm(a, v[:, REF].float()) for a in (w, biased))
    norm, norm1 = (b.norm(dim=-1) for b in (u, u1))
    zero = (norm == 0) | (norm1 == 0)
    # Angle via normalised chord avoids rounding identical directions away from zero.
    unit = lambda a: torch.nn.functional.normalize(a, dim=-1)
    angle = 2*((unit(u) - unit(u1)).norm(dim=-1)*.5).clamp(0, 1).asin()
    angle = angle.masked_fill(zero, 0.).sum() / (~zero).sum().clamp_min(1)
    nonref = (edited-target).abs()
    metrics = (p0.mean(), p.mean(), after.mean(), (after-p).abs().max(),
               (p-expected).abs().max(), (edited.sum(-1)-1.).abs().max(),
               torch.maximum(nonref[:, :, :15].max(), nonref[:, :, 31:].max()),
               (edited*future).amax(), (biased-check).abs().max(),
               .5*(biased-w).abs().sum(-1).mean(), norm.mean(), norm1.mean(),
               (u-u1).norm(dim=-1).mean(), angle, zero.float().mean(), delta.abs().max())
    return delta, metrics, edited


@contextmanager
def intervene(pack, arm, maps, high):
    if arm in OLD:
        offsets = list(range(12)) if arm == "odds.all" else high
        with few.intervene(pack, arm, offsets, None) as trace:
            yield trace
        return
    assert arm in NEW
    pref, route = arm.split(".")
    odds = int(pref[1:])
    votes = maps[route]
    assert bool((votes.sum(1) == 5).all()) and bool((votes >= 0).all())
    rows = pack.query_rows
    assert rows.tolist() == list(range(33, 45)) and pack.ref_rows.tolist() == list(range(15, 31))
    assert pack.input_ids[0, 591:593].tolist() == [VISION_END, VISION_START]
    table, name = engine.ALL_ATTENTION_FUNCTIONS, engine.ATTENTION_NAME
    saved = table[name]
    assert saved is engine._attention and engine._REQUEST is None
    stats = []

    def hook(module, query, key, value, attention_mask=None, dropout=0., scaling=None, is_causal=None, **kw):
        out, state = saved(module, query, key, value, attention_mask, dropout, scaling, is_causal, **kw)
        assert attention_mask is None and not dropout and is_causal is not False and scaling is not None
        assert query.shape[0] == 1 and query.shape[2] == key.shape[2] == pack.pred_row+1
        assert module.layer_idx == len(stats) and query.dtype == key.dtype == value.dtype == out.dtype == torch.bfloat16
        k, v = (engine.repeat_kv(t[:, :, :45], module.num_key_value_groups)[0] for t in (key, value))
        delta, metrics, _ = correction(query[0], k, v, rows, scaling, votes, odds)
        result = out.clone()
        result[0, rows] = (out[0, rows].float() + delta.transpose(0, 1)).to(out.dtype)
        gap = (result[0]-out[0]).abs()
        changed = gap[rows].flatten(1).any(1).sum()
        untouched = torch.maximum(gap[:33].max(), gap[45:].max())
        stats.append(torch.stack((*metrics, gap[rows].max(), changed, untouched)))
        return result, state

    trace = dict(rows=rows.tolist(), columns=list(METRICS), odds=odds, route=route,
                 votes=votes.tolist(), extra_logits_per_head_layer=12*45)
    table[name] = hook
    try:
        yield trace
        a = torch.stack(stats)
        assert a.shape == (28, len(METRICS)) and torch.isfinite(a).all()
        assert a[:, 3:9].amax() < 2e-5 and not a[:, -1].any() and a[:, -2].any()
        trace["layers"] = a.tolist()
    finally:
        table[name] = saved


def prior(root, index_path, sample, questions):
    """Join only the two audited P endpoints and their exact raw-file rows."""
    folder = root/"summary/few"
    assert digest(folder/"audit.json") == AUDIT
    audit = few.read(folder/"audit.json")
    assert audit["source"] == str(sample.run) and audit["manifest"] == sample.manifest_sha256 == few.P_MANIFEST
    assert audit["indices"]["R1"] == dict(path=str(index_path), sha256=digest(index_path))
    assert index_path == root/"config/few-v2-R1.json"
    index = few.read(index_path)
    few.verify_index(index, sample, sample.run, "R1")
    lookup = {q["question_id"]:q for q in questions}
    assert len(lookup) == len(questions)
    assert digest(folder/"questions.csv") == audit["sha"]["questions.csv"]
    sources, locs, old = defaultdict(dict), {}, {}
    with (folder/"questions.csv").open() as f:
        for r in csv.DictReader(f):
            arm, qid = r["arm"], r["question_id"]
            if arm not in OLD or qid not in lookup:
                continue
            assert r["support"] == "R1" and (arm,qid) not in locs
            file, line = r["file"], int(r["line"])
            if arm == BASE:
                record = index["rows"][lookup[qid]["view_id"]]["questions"]["binary"]
                assert record["file"] == file and record["line"] == line
            assert line > 0 and line not in sources[file]
            sources[file][line] = arm,qid
            locs[arm,qid] = dict(arm=arm, support="R1", question_id=qid, file=file, line=line)
    for file, wanted in sources.items():
        assert Path(file).resolve().is_relative_to(root/"work")
        expected = index["files"][file] if file in index["files"] else audit["shards"][file]["sha256"]
        assert digest(file) == expected
        with open(file) as f:
            for line, raw in enumerate(f, 1):
                if line in wanted:
                    key = arm,qid = wanted[line]
                    row = json.loads(raw)
                    assert row["key"] == [arm,"base",qid] and row["support"] == "R1" and row["status"] == "passed"
                    assert row["arm"] == arm and row["question_id"] == qid and row["kind"] == "binary"
                    assert all(row[k] == lookup[qid][k] for k in ("pair_id", "view_id", "role"))
                    old[key] = row
    assert set(old) == set(locs) == {(a,qid) for a in OLD for qid in lookup}
    return index, old, locs


def expected(ids, pairs):
    return [(arm,"base",pairs[pid][side]["view_id"]+"::binary") for i,pid in enumerate(ids)
            for side in ("normal","visible") for arm in (NEW if i else OLD+NEW)]


def metadata(args):
    return dict(source=str(args.source), pairs_sha=digest(args.pairs), audit=AUDIT,
                manifest=digest(args.source/"data/MANIFEST.sha256"), index_sha=digest(args.index),
                arms=list(NEW), replay=list(OLD), files={f:digest(EXP/f) for f in FILES})


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pairs", "index"):
        p.add_argument("--"+name, type=Path, required=True)
    return p.parse_args(argv)


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    shard = run_dir()
    root = shard.parents[2]
    assert shard.parents[1] == root/"work" and args.pairs == shard/"pairs.json"
    assert args.source == root.parent/"20261229-gpu41-deep"
    ids = few.read(args.pairs)
    sample = Sample(args.source)
    pairs = {p["pair_id"]:p for p in sample.pairs}
    assert len(pairs) == 180 and ids and len(set(ids)) == len(ids) and set(ids) <= pairs.keys()
    questions = [q for pid in ids for q in sample.by_pair[pid] if q["kind"] == "binary"]
    assert len(questions) == 2*len(ids)
    index, old, _ = prior(root, args.index, sample, questions)
    keys = expected(ids, pairs)
    path = shard/"provenance/guided.json"
    meta = metadata(args)
    if path.exists():
        assert few.read(path) == meta
    else:
        write_json(path, meta)
    fp = digest(path)
    store = Store(shard/"answers/guided.jsonl")
    for i, row in enumerate(store.all()):
        assert row["fingerprint"] == fp and tuple(row["key"]) == keys[i] and row["status"] == "passed"
    ledger = Ledger("inc-guided", run=shard, extra=dict(fingerprint=fp))
    with stage(ledger, pairs=len(ids), previous=len(store.keys)):
        host = QwenHost()
        lm = host.lm
        for j, pid in enumerate(ids):
            pair = pairs[pid]
            refid = pair["support"]["R1"]
            ref = host.features(*load(sample.support_image(refid), host.device))
            ledger.add(ref_vision=1)
            for _, item in sample.sides(pair):
                view = item["view_id"]
                entry = index["rows"][view]
                file = Path(entry["feature"])
                assert file.is_file() and file == args.source/"features/qwen"/(view_key(view)+".pt")
                assert digest(file) == entry["feature_sha256"]
                x, actual = few.native.load_query(host, sample, item, "R1", ref, refid, ledger, None)
                assert file == actual
                groups = few.groups(few.agree(x), entry)
                top = x["top5_pos"][TAPS.index(16),entry["cells"]]
                maps = vote_maps(entry["cells"], top)
                spec = few.inc_context.route(BASE, x, ref["z"], item["resized_sha256"])
                q, = [q for q in sample.questions_of(view) if q["kind"] == "binary"]
                qid = q["question_id"]
                full = lm.ids_for(lm.template(q["body"]), [576, 576])
                pos = lm.positions(full, grid(host.device))
                pack = few.native.assemble(host, q, full, pos, spec)
                sel = dict(spec[-1], row_hashes=few.native.identity(spec), support="R1",
                           support_view_id=refid, source=str(file), source_hash=entry["feature_sha256"],
                           pos_sha256=tensor_digest(pack.pos), template_sha256=tensor_digest(full))
                assert all(old[BASE,qid]["selection"][k] == v for k,v in sel.items()
                           if k not in ("reference_stats", "query_stats"))
                for arm in (NEW if j else OLD+NEW):
                    key = (arm, "base", qid)
                    if store.has(*key):
                        continue
                    assert keys[len(store.keys)] == key
                    with intervene(pack, arm, maps, groups["high"]) as trace:
                        rec = answer_record(lm, pack, q, sel, "base", "R1")
                    assert rec["answer"]["decode_ok"] and rec["input"] == old[BASE,qid]["input"]
                    if arm in OLD:
                        assert few.native.same(rec, old[arm,qid])
                        if arm == "odds.all":
                            assert trace == old[arm,qid]["few"]
                    rec.update(arm=arm, test="inc-guided", guided=trace, fingerprint=fp)
                    store.put(key, rec)
                    ledger.add(generations=1, generated_tokens=rec["answer"]["steps"],
                               extra_logits_per_head=28*trace["extra_logits_per_head_layer"])
            progress(f"guided {j+1}/{len(ids)} {pid} {len(store.keys)}/{len(keys)}", run=shard)
        assert store.keys == set(keys)
        ledger.notes(expected=len(keys), answers_sha=digest(store.path))


if __name__ == "__main__":
    run(arguments())
