"""Short native core12.pool prefill with selective access to a normal support.

All 28 visual rows, M-RoPE positions, causal order and decode are unchanged.
The extra FP32 computation affects only designated query-image readers. It
costs M x 45 logits per head and layer, plus M x 576 in bank mode. This is
in addition to stock SDPA. Bank mode also runs a full 591-row normal prefix.
The blind group is a fixed cross-image diagnostic, never a deployable route.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import math
from pathlib import Path

import torch
from . import inc_context, inc_kv, inc_native as native, lm as engine
from .cohort import Sample, view_key
from .config import EXP, VISION_END, VISION_START, digest, run_dir
from .images import load
from .inc_rank import agree
from .inc_readers import MANIFEST as P_MANIFEST
from .inc_readers_x import MANIFEST as X_MANIFEST, VARIANT
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import topk_stable

BASE = "core12.pool"
GROUPS = ("high", "low", "blind", "all")
METRICS = ("p_before", "p_after", "mass_error", "delta_max", "bf16_max", "rows_changed")
FILES = ("pilot.json", *("e002/"+s+".py" for s in (
    "inc_few_readers", "inc_context", "inc_kv", "inc_native", "inc_rank", "inc_routes",
    "inc_readers", "inc_readers_x", "lm", "main_table", "qwen", "images", "signals",
    "features", "extract", "config", "cohort", "runlog", "records")))


def arms(mode):
    assert mode in ("both", "odds", "bank")
    modes = ("odds", "bank") if mode == "both" else (mode,)
    return [m+"."+g for m in modes for g in GROUPS]


def groups(signal, entry):
    ranking = topk_stable(signal, 12)
    cells = sorted(ranking)
    assert cells == entry["cells"]
    selections = {"high": ranking[:4], "low": ranking[-4:]}
    result = {g: sorted(cells.index(i) for i in vals) for g, vals in selections.items()}
    assert all(sorted(entry[g]) == offsets for g, offsets in result.items())
    return dict(result, blind=sorted(entry["blind"]), all=list(range(12)))


def read(path):
    return json.loads(Path(path).read_bytes())


def verify_index(index, sample, src, support):
    assert index["source"] == str(src) and index["support"] == support
    assert index["manifest"] == sample.manifest_sha256
    rows = index["rows"]
    owners = {p[side]["view_id"]: p for p in sample.pairs for side in ("normal", "visible")}
    assert set(rows) == set(owners) == set(sample.items)
    assert sorted(r["donor"] for r in rows.values()) == sorted(rows)
    for view, r in rows.items():
        donor = r["donor"]
        assert owners[view]["pair_id"] != owners[donor]["pair_id"]
        assert owners[view]["product"] != owners[donor]["product"]
        assert sorted(r["blind"]) == sorted(rows[donor]["high"])
        assert len(r["cells"]) == 12 and r["cells"] == sorted(set(r["cells"])) and 0 <= r["cells"][0] <= r["cells"][-1] < 576
        for g in GROUPS[:3]:
            assert len(r[g]) == len(set(r[g])) == 4 and all(type(v) is int and 0 <= v < 12 for v in r[g])
        assert not set(r["low"]).intersection(r["high"])


def endpoints(index, questions):
    """Verify source JSONL locations, content hashes and keys before generation."""
    wanted = defaultdict(dict)
    for q in questions:
        r = index["rows"][q["view_id"]]
        loc = r["questions"][q["kind"]]
        assert loc["arm"] == BASE and loc["variant"] == VARIANT[index["support"]]
        group = wanted[loc["file"]]
        assert loc["line"] > 0 and loc["line"] not in group
        group[loc["line"]] = q
    data = {}
    for name, lines in wanted.items():
        assert digest(name) == index["files"][name]
        with Path(name).open() as stream:
            for i, line in enumerate(stream, 1):
                if i not in lines:
                    continue
                q, z = lines[i], json.loads(line)
                qid, view = q["question_id"], q["view_id"]
                assert qid not in data and z["key"] == [BASE, VARIANT[index["support"]], qid]
                assert z["status"] == "passed" and z["support"] == index["support"] and z["arm"] == BASE
                assert all(z[k] == q[k] for k in ("question_id", "view_id", "pair_id", "kind", "role"))
                assert z["selection"]["query_cells"] == index["rows"][view]["cells"]
                data[qid] = z
    assert len(data) == len(questions)
    return data


def correction(q, k, v, rows, scale, bank=None, odds=36.):
    """Return an FP32 difference on [heads,selected,D]. All keys are post-RoPE.

    k,v are truncated immediately after the last of 12 query cells. In bank
    mode only the 16 visual keys and values are replaced. Current delimiters
    and earlier query cells stay live, including the selected row itself.
    """
    assert k.shape == v.shape and k.shape[1] == 45 and rows.ndim == 1
    query = q.index_select(1, rows).float()
    logits = torch.bmm(query, k.float().transpose(1, 2))*scale
    allowed = torch.arange(45, device=q.device)[None, :] <= rows[:, None]
    logits.masked_fill_(~allowed[None], -torch.inf)
    orig = logits.softmax(-1)
    p0 = orig[:, :, 15:31].sum(-1)
    if bank is None:
        assert odds > 0
        centered = logits - logits.amax(-1, keepdim=True)
        centered[:, :, 15:31] += math.log(odds)
        edited = centered.softmax(-1)
        delta = torch.bmm(edited-orig, v.float())
        p1 = edited[:, :, 15:31].sum(-1)
        residual = (p1 - odds*p0/(1.+(odds-1.)*p0)).abs().max()
    else:
        fk, fv = bank
        assert fk.shape == fv.shape == (q.shape[0], 576, q.shape[2])
        full = torch.bmm(query, fk.float().transpose(1, 2))*scale
        edited = torch.cat((logits[:, :, :15], full, logits[:, :, 31:]), -1).softmax(-1)
        p1 = edited[:, :, 15:591].sum(-1)
        new_values = torch.cat((v[:, :15], fv, v[:, 31:]), 1)
        delta = torch.bmm(edited, new_values.float()) - torch.bmm(orig, v.float())
        residual = (edited.sum(-1)-1.).abs().max()
    return delta, p0, p1, residual


@contextmanager
def intervene(pack, arm, offsets, bank):
    table, key = engine.ALL_ATTENTION_FUNCTIONS, engine.ATTENTION_NAME
    saved = table[key]
    assert saved is engine._attention and engine._REQUEST is None
    assert pack.ref_rows.tolist() == list(range(15, 31)) and pack.query_rows.tolist() == list(range(33, 45))
    assert pack.input_ids[0, 591:593].tolist() == [VISION_END, VISION_START]
    assert arm == BASE or arm in arms("both")
    assert (bank is not None) == arm.startswith("bank.")
    assert offsets == sorted(set(offsets)) and 0 <= offsets[0] <= offsets[-1] < 12
    rows = pack.query_rows[offsets]
    stats = []

    def hook(module, query, key, value, attention_mask=None, dropout=0., scaling=None, is_causal=None, **kw):
        out, state = saved(module, query, key, value, attention_mask, dropout, scaling, is_causal, **kw)
        assert attention_mask is None and not dropout and is_causal is not False and scaling is not None
        assert query.shape[0] == 1 and query.shape[2] == key.shape[2] == pack.pred_row+1
        assert query.dtype == key.dtype == value.dtype == out.dtype == torch.bfloat16
        assert module.layer_idx == len(stats)

        def heads(x):
            return engine.repeat_kv(x, module.num_key_value_groups)[0]

        live = [heads(x[:, :, :45]) for x in (key, value)]
        full = None if bank is None else tuple(heads(x[:, :, 15:591]) for x in bank["data"][module.layer_idx])
        delta, p0, p1, error = correction(query[0], *live, rows, scaling, full, 1. if arm == BASE else 36.)
        result = out.clone()
        before = out[0, rows]
        result[0, rows] = (before.float() + delta.transpose(0, 1)).to(out.dtype)
        gap = (result[0, rows].float()-before.float()).abs()
        stats.append(torch.stack((p0.mean(), p1.mean(), error, delta.abs().max(),
                                  gap.max(), gap.flatten(1).any(1).sum())))
        return result, state

    trace = dict(offsets=offsets, rows=rows.tolist(), columns=list(METRICS),
                 extra_logits_per_head_layer=len(offsets)*(45 if bank is None else 621))
    if bank is not None:
        trace.update(full_hash=bank["full_hash"], prefix_sha256=list(bank["prefix"]))
    table[key] = hook
    try:
        yield trace
        assert len(stats) == 28
        a = torch.stack(stats)
        assert torch.isfinite(a).all() and float(a[:, 2].max()) < 2e-5
        if arm == BASE:
            assert not bool(a[:, 3:].any())
        else:
            assert bool(a[:, 5].any())
        trace["layers"] = a.tolist()
    finally:
        table[key] = saved


def metadata(args):
    return dict(source=str(args.source.resolve()), cache=str(args.cache.resolve()) if args.cache else None,
                pairs_sha=digest(args.pairs), manifest=digest(args.source/"data/MANIFEST.sha256"),
                index=str(args.index.resolve()), index_sha=digest(args.index), support=args.support,
                kinds=args.kinds, mode=args.mode, arms=arms(args.mode), replay=BASE,
                files={s:digest(EXP/s) for s in FILES})


def expected(ids, by_pair, support, kinds, mode):
    return [(arm, VARIANT[support], q["question_id"]) for i, pid in enumerate(ids)
            for role in ("normal", "visible") for q in by_pair[pid] if q["role"] == role and q["kind"] in kinds
            for arm in ([BASE] if not i else []) + arms(mode)]


def prefix(lm, host, q, full, pos, spec, ref):
    dense = (ref["z"], torch.arange(576, device=host.device), *spec[2:])
    pack = native.assemble(host, q, full, pos, dense)
    return inc_kv.construct(lm, pack)


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    root, src, sup = run_dir(), args.source.resolve(strict=True), args.support
    assert root.parents[1].name == "work" and args.pairs.resolve() == root/"pairs.json"
    assert args.index.resolve().is_relative_to(root.parents[2]) and not root.is_relative_to(src)
    if args.cache:
        assert src == root.parents[2]/"dataset" and args.cache.resolve(strict=True) == src.parent/"cache"
        assert digest(src/"data/MANIFEST.sha256") == X_MANIFEST
    else:
        assert src == root.parents[3]/"20261229-gpu41-deep" and sup == "R1"
        assert digest(src/"data/MANIFEST.sha256") == P_MANIFEST
    ids, sample, index = read(args.pairs), Sample(src), read(args.index)
    verify_index(index, sample, src, sup)
    lookup = {p["pair_id"]:p for p in sample.pairs}
    assert ids and len(set(ids)) == len(ids) and set(ids) <= set(lookup)
    assert "binary" in args.kinds and len(args.kinds) == len(set(args.kinds))
    keys = expected(ids, sample.by_pair, sup, args.kinds, args.mode)
    old = endpoints(index, [q for pid in ids for q in sample.by_pair[pid] if q["kind"] in args.kinds])
    meta = metadata(args)
    path = root/"provenance/few.json"
    if path.exists():
        assert read(path) == meta
    else:
        write_json(path, meta)
    fp = digest(path)
    store = Store(root/"answers/few.jsonl")
    for i, row in enumerate(store.all()):
        assert row["fingerprint"] == fp and tuple(row["key"]) == keys[i] and row["status"] == "passed"
    ledger = Ledger("inc-few", run=root, extra=dict(fingerprint=fp))
    with stage(ledger, pairs=len(ids), previous=len(store.keys)):
        host = QwenHost()
        lm = host.lm
        for j, pid in enumerate(ids):
            pair = lookup[pid]
            refid = pair["support"][sup]
            ref = host.features(*load(sample.support_image(refid), host.device))
            ledger.add(ref_vision=1)
            bank = None
            for _, item in sample.sides(pair):
                view = item["view_id"]
                entry = index["rows"][view]
                file = (args.cache or src)/("features" if sup == "R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
                assert file.is_file() and str(file) == entry["feature"]
                x, actual = native.load_query(host, sample, item, sup, ref, refid, ledger, args.cache)
                assert actual == file
                spec = inc_context.route(BASE, x, ref["z"], item["resized_sha256"])
                selection = groups(agree(x), entry)
                sel = dict(spec[-1], row_hashes=native.identity(spec), support=sup, support_view_id=refid,
                           source=str(file), source_hash=digest(file))
                for q in sample.questions_of(view):
                    if q["kind"] not in args.kinds:
                        continue
                    qid = q["question_id"]
                    full = lm.ids_for(lm.template(q["body"]), [576, 576])
                    pos = lm.positions(full, grid(host.device))
                    pack = native.assemble(host, q, full, pos, spec)
                    actual_sel = dict(sel, pos_sha256=tensor_digest(pack.pos), template_sha256=tensor_digest(full))
                    assert actual_sel["source_hash"] == entry["feature_sha256"]
                    assert all(actual_sel[k] == old[qid]["selection"][k] for k in actual_sel
                               if k not in ("reference_stats", "query_stats"))
                    if bank is None and args.mode != "odds":
                        bank = prefix(lm, host, q, full, pos, spec, ref)
                        ledger.add(bank_builds=1, bank_tokens=591)
                    if bank is not None:
                        prefix_values = torch.cat((pack.embeds[:, :15], ref["z"].unsqueeze(0)), dim=1)
                        assert bank["prefix"] == (tensor_digest(prefix_values), tensor_digest(pos[:, :, :591]))
                    for arm in ([BASE] if not j else []) + arms(args.mode):
                        key = (arm, VARIANT[sup], qid)
                        if store.has(*key):
                            continue
                        assert key == keys[len(store.keys)]
                        g = "high" if arm == BASE else arm.split(".")[1]
                        b = bank if arm.startswith("bank.") else None
                        with intervene(pack, arm, selection[g], b) as trace:
                            rec = answer_record(lm, pack, q, actual_sel, VARIANT[sup], sup)
                        assert rec["answer"]["decode_ok"] and rec["input"] == old[qid]["input"]
                        if arm == BASE:
                            assert native.same(rec, old[qid])
                        if g == "blind":
                            trace["donor"] = entry["donor"]
                        rec.update(arm=arm, test="inc-few", few=trace, fingerprint=fp)
                        store.put(key, rec)
                        ledger.add(generations=1, generated_tokens=rec["answer"]["steps"],
                                   extra_logits_per_head=28*trace["extra_logits_per_head_layer"])
            progress(f"few {j+1}/{len(ids)} {pid} {len(store.keys)}/{len(keys)}", run=root)
        assert store.keys == set(keys)
        ledger.notes(expected=len(keys), answers_sha=digest(store.path))


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pairs", "index"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--support", choices=("R1", "R2"), default="R1")
    p.add_argument("--kinds", nargs="+", choices=("binary", "type", "location"), default=["binary"])
    p.add_argument("--mode", choices=("odds", "bank", "both"), default="both")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(arguments())
