"""D6.9. Swap the keys and values exposed by 24 query-image rows to later text.

SS and FF capture D6.4 000 and 010 trajectories on this very question.
SF and FS keep a causal S image trajectory and change only the two operands
read by T (vision_end through prediction). After prefill, generation uses
dense support and the same crossed image columns in all subsequent steps.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from . import inc_kv as kv, inc_native as native, inc_readers_x as rx, inc_routes as routes
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

ARMS = ("SS", "FF", "SF", "FS")
ENDS = {"SS":"000", "FF":"010"}
Q = slice(593,617)
THIN_Q = slice(81,105)  # 15 text + 64 reference + 2 delimiters
FILES = (*rx.FILES, "e002/inc_readers_x.py", "e002/inc_text_kv.py")
PRIOR = "e286888274e6a6446ec6ad9219f999d36dd99d88ba424070450dfa147c9727cc"


def expected(ids, by_pair, support):
    keys = [(a,rx.VARIANT[support],q["question_id"]) for pid in ids
            for q in by_pair[pid] for a in ARMS]
    assert keys and len(keys)==len(set(keys))
    return keys


def metadata(src, pairs, cache, support):
    return dict(source=str(src), cache=str(cache), manifest=rx.MANIFEST, split=digest(pairs),
                arms=list(ARMS), support=support, replay=ENDS, readers_audit=PRIOR,
                operands=["post_rope_K","V"], decode="dense_crossed", witness_pair_index=0,
                files={s:digest(EXP/s) for s in FILES})


def route(sdpa, arm, keep, operands, q, k, v, groups, scale):
    """Exactly two SDPA calls per layer. Only a copy of the thin columns is edited."""
    assert arm in ARMS and q.size(2)>26 and k.shape==v.shape
    assert k.size(2)==591+q.size(2) and keep.numel()==79+q.size(2)
    thin = [x.index_select(2,keep) for x in (k,v)]
    if arm in ENDS:
        full = sdpa(q,k,v,groups,scale)
        base = sdpa(q,*thin,groups,scale)
        out = base if arm=="SS" else torch.cat((base[:,:2],full[:,2:26],base[:,26:]),1)
        other = full if arm=="SS" else base
    else:
        base = sdpa(q,*thin,groups,scale)
        for x,y in zip(thin,operands):
            x[:,:,THIN_Q].copy_(y)
        changed = sdpa(q,*thin,groups,scale)
        out = torch.cat((base[:,:26],changed[:,26:]),1)
        other = base
    changed = (out!=other).flatten(2).any(2)[0]
    return out, thin, torch.stack([changed[s].sum() for s in rx.SPANS])


def witness(q,k,v,operands,groups,scale,out):
    """Independently rebuild T with original raster coordinates and explicit FP32 masking."""
    idx = torch.arange(k.size(2),device=q.device)
    valid = (idx<15)|(idx>=591)|((((idx-15)//24)%3==0)&((idx-15)%3==0))
    cols = idx[valid]
    keys,values = (x.index_select(2,cols) for x in (k,v))
    for x,y in zip((keys,values),operands):
        x[:,:,(cols>=593)&(cols<617)] = y
    scores = q[:,:,26:].float() @ keys.float().repeat_interleave(groups,1).transpose(-1,-2)
    probs = (scores*scale).masked_fill(cols[None,:]>idx[617:,None],-torch.inf).softmax(-1)
    gold = (probs @ values.float().repeat_interleave(groups,1)).transpose(1,2)
    diff = (gold-out[:,26:].float()).abs().max()
    return torch.stack((diff,diff/gold.abs().max().clamp_min(1e-12)))


@contextmanager
def crossed(lm, pack, bank, arm, donors, check=False):
    """Keep donor tensors local to one question and verify every cache transition."""
    keep = rx.columns(pack.embeds.size(1),pack.embeds.device)
    original = kv.suffix_sdpa
    local, used, states, counts, numeric, cache_checks = [], [], [], [], [], []
    def routed(q,k,v,groups,scale):
        i = len(local)
        here = tuple(x[:,:,Q].clone() for x in (k,v))
        pair = here if arm in ENDS else tuple(donors[s][i][j] for j,s in enumerate(arm))
        out, thin, changed = route(original,arm,keep,pair,q,k,v,groups,scale)
        local.append(here)
        used.append(tuple(x[:,:,THIN_Q].clone() for x in thin))
        states.append(out[:,:26].clone())
        counts.append(changed)
        if check:
            numeric.append(witness(q,k,v,pair,groups,scale,out))
        return out

    def check_cache(module, args, output):
        # All causal image outputs are final before the first cache write.
        assert len(used)==28
        checks = []
        for i,(k,v) in enumerate(output.past_key_values):
            assert k.size(2)==v.size(2)==pack.embeds.size(1)+len(cache_checks)
            for j,x in enumerate((k,v)):
                if not cache_checks:
                    checks.append((x[:,:,Q]==local[i][j]).all())
                    if arm not in ENDS:
                        x[:,:,Q].copy_(used[i][j])
                checks.append((x[:,:,Q]==used[i][j]).all())
        assert len(checks)==(56 if cache_checks else 112)
        cache_checks.append(torch.stack(checks).all())

    with kv.suffix(lm,pack,bank["data"]) as trace:
        hook = lm.text.register_forward_hook(check_cache)
        kv.suffix_sdpa = routed
        try:
            yield trace
        finally:
            hook.remove()
            kv.suffix_sdpa = original
    assert len(cache_checks)==trace["steps"] and torch.stack(cache_checks).all()
    if arm in ENDS:
        donors[arm[0]] = local
    history = torch.stack(states)
    assert torch.isfinite(history).all()
    def hashes(rows):
        return [tensor_digest(torch.stack(col)) for col in zip(*rows)]
    trace.update(full_hash=bank["full_hash"],prefix_sha256=list(bank["prefix"]),
                 thin_columns=tensor_digest(keep), cache_checks=len(cache_checks),
                 live=hashes(local), exposed=hashes(used), changes=torch.stack(counts).tolist(),
                 A_sha256=tensor_digest(history[:,:,:2]),Q_sha256=tensor_digest(history[:,:,2:]),
                 witness=torch.stack(numeric).tolist() if check else [])
    if check:
        assert torch.isfinite(torch.stack(numeric)).all() and max(x[1] for x in trace["witness"])<.02


@torch.no_grad()
def run(source,pairs,cache,support):
    from .qwen import QwenHost
    root,src,cache = run_dir(),source.resolve(strict=True),cache.resolve(strict=True)
    assert root.parents[1].name=="work" and src==root.parents[2]/"dataset" and cache==src.parent/"cache"
    assert pairs.resolve()==root/"pairs.json" and digest(src/"data/MANIFEST.sha256")==rx.MANIFEST
    assert digest(src.parent/"summary/readers/audit.json")==PRIOR
    ids = json.loads(pairs.read_text())
    sample = Sample(src)
    lookup = {p["pair_id"]:p for p in sample.pairs}
    assert ids and len(set(ids))==len(ids) and set(ids)<=lookup.keys()
    keys = expected(ids,sample.by_pair,support)
    path = root/"provenance/text_kv.json"
    meta = metadata(src,pairs,cache,support)
    if path.exists():
        assert json.loads(path.read_text())==meta
    else:
        write_json(path,meta)
    fp = digest(path)
    store = Store(root/"answers/text_kv.jsonl")
    previous = {}
    for i,row in enumerate(store.all()):
        assert row["status"]=="passed" and row["fingerprint"]==fp and tuple(row["key"])==keys[i]
        previous[keys[i]] = row
    ledger = Ledger("inc-text-kv",run=root,extra=dict(fingerprint=fp))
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
                file = rx.cache_path(cache,item["view_id"],support)
                assert file.is_file() and file.resolve().is_relative_to(cache)
                x,actual = native.load_query(host,sample,item,support,ref,refid,ledger,cache)
                assert actual==file
                spec = routes.route("late24.full",x,ref["z"],item["resized_sha256"])
                common = dict(spec[-1],row_hashes=native.identity(spec),support=support,
                              support_view_id=refid,source=str(file),source_hash=digest(file))
                for q in sample.questions_of(item["view_id"]):
                    variant,qid = rx.VARIANT[support],q["question_id"]
                    if store.has("FS",variant,qid):
                        continue
                    full = lm.ids_for(lm.template(q["body"]),[576,576])
                    pack = native.assemble(host,q,full,lm.positions(full,grid(host.device)),spec)
                    if bank is None:
                        bank = kv.construct(lm,pack)
                        ledger.add(prefix=1,prefix_tokens=591)
                    assert kv.signature(pack)==bank["prefix"]
                    sel = dict(common,template_sha256=tensor_digest(full),pos_sha256=tensor_digest(pack.pos),
                               layout=rx.layout(pack,common["query_cells"],q["kind"]))
                    donors,diag = {},{}
                    for arm in ARMS:
                        key = arm,variant,qid
                        if key in previous and arm not in ENDS:
                            continue
                        with crossed(lm,pack,bank,arm,donors,i==0) as trace:
                            rec = answer_record(lm,pack,q,sel,variant,support)
                        assert trace["steps"]==rec["answer"]["steps"] and rec["answer"]["decode_ok"]
                        if arm in ENDS:
                            diag[arm[0]] = trace
                        else:
                            assert all(trace[k]==diag["S"][k] for k in ("live","A_sha256","Q_sha256"))
                        assert trace["exposed"]==[diag[s]["live"][j] for j,s in enumerate(arm)]
                        ledger.add(generations=1,suffix_tokens=trace["suffix"],suffix_sdpa=56,
                                   fp32_checks=len(trace["witness"]),generated_tokens=trace["steps"])
                        if key in previous:
                            old = previous[key]
                            assert old["text_kv"]==trace and old["scores"]==rec["scores"]
                            assert old["answer"]==json.loads(json.dumps(rec["answer"]))
                            ledger.add(rebuilt=1)
                            continue
                        assert key==keys[len(store.keys)]
                        store.put(key,dict(rec,arm=arm,test="inc-text-kv",fingerprint=fp,text_kv=trace))
                        ledger.add(records=1)
            progress(f"text-kv {i+1}/{len(ids)} {pid} {len(store.keys)}/{len(keys)}",run=root)
        assert store.keys==set(keys)
        ledger.notes(expected=len(keys),answers_sha=digest(store.path))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","pairs","cache"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--support",choices=tuple(rx.VARIANT),required=True)
    run(**vars(p.parse_args()))
