"""D6.4. Replicate D6.3 on X, both supports and all available questions.

Only the suffix prefill changes. In each layer two lower-right causal SDPA
calls share the live query and suffix KV. Select full vs thin outputs by
reader group A (between-image markers), Q (24 H24 rows), T (the remaining
rows, including vision_end, text, menu and prediction). Decode is dense.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from . import inc_kv as kv, inc_native as native, inc_routes as routes
from .cohort import Sample, view_key
from .config import EXP, IMAGE_TOKEN, VISION_END, VISION_START, digest, run_dir
from .images import load
from .inc_readers import ANCHORS, ENDS, FILES
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

MAIN = ("001","010","110")
ARMS = ("000", *MAIN, "111")
VARIANT = {"R1":"base", "R2":"r2"}
SPANS = (slice(0,2), slice(2,26), slice(26,None))
MANIFEST = "b6bcb14f8cca54be59ebecdb64ce914bf377cbe2de8ae68b2a25d7ad5f10283e"


def cache_path(cache, view, support):
    part = {"R1":"features", "R2":"features-r2"}[support]
    return cache/part/"qwen"/(view_key(view)+".pt")


def layout(pack, cells, kind):
    length = pack.embeds.size(1)
    assert length > 618 and pack.pred_row == length-1
    assert pack.ref_rows.tolist() == pack.index[0].tolist() == list(range(15,591))
    assert pack.query_rows.tolist() == list(range(593,617))
    assert pack.index[1].tolist() == [593+i for i in cells]
    ids = pack.input_ids[0].tolist()
    assert len(ids) == length+552 and ids[591:593] == [VISION_END,VISION_START]
    assert ids[593:1169] == [IMAGE_TOKEN]*576 and ids[1169] == VISION_END
    stem, options = pack.stem_rows.tolist(), pack.option_rows.tolist()
    assert stem and bool(options) == (kind != "binary")
    text = stem+options
    assert text == sorted(set(text)) and 617 < text[0] <= text[-1] < length-1
    return dict(A=[591,593], Q=[593,617], T=[617,length], prediction=pack.pred_row,
                markers=[ids[591],ids[592],ids[1169]], stem=stem, options=options)


def columns(length, device):
    return torch.tensor([*range(15), *(15+i for i in ANCHORS), *range(591,length)], device=device)


def mix(sdpa, arm, keep, q, k, v, groups, scale):
    assert arm in ARMS and q.size(2) > 26 and k.size() == v.size()
    assert k.size(2) == 591+q.size(2) and keep.numel() == 79+q.size(2)
    full = sdpa(q,k,v,groups,scale)
    thin = sdpa(q,k.index_select(2,keep),v.index_select(2,keep),groups,scale)
    out = torch.cat([(full if b=="1" else thin)[:,s] for b,s in zip(arm,SPANS)],1)
    changed = torch.stack([(out != z).flatten(2).any(2)[0] for z in (thin,full)])
    return out, changed


@contextmanager
def readers(lm, pack, bank, arm):
    # kv.suffix tracks all layers and decode widths, restoring the original
    # attention handler on exit. The SDPA override is scoped to one answer.
    keep = columns(pack.embeds.size(1),pack.embeds.device)
    original = kv.suffix_sdpa
    records, history = [], []

    def routed(*args):
        out, changed = mix(original,arm,keep,*args)
        records.append(changed)
        history.append(out[:,:26])
        return out

    with kv.suffix(lm,pack,bank["data"]) as trace:
        kv.suffix_sdpa = routed
        try:
            yield trace
        finally:
            kv.suffix_sdpa = original
    assert len(records) == 28
    changes = torch.stack(records)
    counts = torch.stack([changes[:,:,s].sum(-1) for s in SPANS],-1)
    states = torch.stack(history)
    trace.update(full_hash=bank["full_hash"], prefix_sha256=list(bank["prefix"]),
                 thin_columns=tensor_digest(keep), changed_vs_thin_full=counts.tolist(),
                 A_sha256=tensor_digest(states[:,:,:2]), Q_sha256=tensor_digest(states[:,:,2:]))


def metadata(src, pairs, cache, support):
    return dict(source=str(src), cache=str(cache), manifest=MANIFEST, split=digest(pairs),
                arms=list(ARMS), support=support, roles="AQT", decode="dense", replay_pair_index=0,
                files={s:digest(EXP/s) for s in (*FILES,"e002/inc_readers_x.py")})


def expected(ids, questions, support):
    keys = []
    for i,pid in enumerate(ids):
        for q in questions[pid]:
            keys.extend((a,VARIANT[support],q["question_id"]) for a in (MAIN if i else ARMS))
    assert len(keys) == len(set(keys))
    return keys


@torch.no_grad()
def run(source, pairs, cache, support):
    from .qwen import QwenHost
    root, src, cache = run_dir(), source.resolve(strict=True), cache.resolve(strict=True)
    assert root.parents[1].name == "work" and src == root.parents[2]/"dataset" and cache == src.parent/"cache"
    assert pairs.resolve() == root/"pairs.json" and digest(src/"data/MANIFEST.sha256") == MANIFEST
    ids = json.loads(pairs.read_text())
    sample = Sample(src)
    lookup = {p["pair_id"]:p for p in sample.pairs}
    assert ids and len(set(ids)) == len(ids) and set(ids) <= set(lookup)
    keys = expected(ids,sample.by_pair,support)
    path = root/"provenance/readers_x.json"
    meta = metadata(src,pairs,cache,support)
    if path.exists():
        assert json.loads(path.read_text()) == meta
    else:
        write_json(path,meta)
    fp = digest(path)
    store = Store(root/"answers/readers_x.jsonl")
    assert len(store.keys) <= len(keys)
    for i,row in enumerate(store.all()):
        assert row["status"] == "passed" and row["fingerprint"] == fp and tuple(row["key"]) == keys[i]
    ledger = Ledger("inc-readers-x",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(ids),previous=len(store.keys)):
        host = QwenHost()
        lm = host.lm
        for i,pid in enumerate(ids):
            pair = lookup[pid]
            refid = pair["support"][support]
            ref = host.features(*load(sample.support_image(refid),host.device))
            ledger.add(ref_vision=1)
            bank = None
            for _,item in sample.sides(pair):
                file = cache_path(cache,item["view_id"],support)
                assert file.is_file() and file.resolve().is_relative_to(cache)
                x, actual = native.load_query(host,sample,item,support,ref,refid,ledger,cache)
                assert actual == file
                spec = routes.route("late24.full",x,ref["z"],item["resized_sha256"])
                common = dict(spec[-1],row_hashes=native.identity(spec),support=support,
                              support_view_id=refid,source=str(file),source_hash=digest(file))
                for q in sample.questions_of(item["view_id"]):
                    full = lm.ids_for(lm.template(q["body"]),[576,576])
                    pack = native.assemble(host,q,full,lm.positions(full,grid(host.device)),spec)
                    if bank is None:
                        bank = kv.construct(lm,pack)
                        ledger.add(prefix=1,prefix_tokens=591)
                    assert kv.signature(pack) == bank["prefix"]
                    sel = dict(common,template_sha256=tensor_digest(full),pos_sha256=tensor_digest(pack.pos),
                               layout=layout(pack,common["query_cells"],q["kind"]))
                    for arm in (MAIN if i else ARMS):
                        key = arm,VARIANT[support],q["question_id"]
                        if store.has(*key):
                            continue
                        assert key == keys[len(store.keys)]
                        with readers(lm,pack,bank,arm) as trace:
                            rec = answer_record(lm,pack,q,sel,VARIANT[support],support)
                        assert trace["steps"] == rec["answer"]["steps"] and rec["answer"]["decode_ok"]
                        store.put(key,dict(rec,arm=arm,test="inc-readers-x",fingerprint=fp,readers=trace))
                        ledger.add(generations=1,records=1,suffix_tokens=trace["suffix"],suffix_sdpa=56,
                                   generated_tokens=trace["steps"])
            progress(f"readers-x {i+1}/{len(ids)} {pid} {len(store.keys)}/{len(keys)}",run=root)
        assert store.keys == set(keys)
        ledger.notes(expected=len(keys),answers_sha=digest(store.path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","pairs","cache"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--support",choices=tuple(VARIANT),required=True)
    run(**vars(p.parse_args()))
