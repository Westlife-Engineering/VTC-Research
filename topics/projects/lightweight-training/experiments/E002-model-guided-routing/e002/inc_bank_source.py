"""J9 / D6.10. Cross the real 16-row prefix and the auxiliary dense reader bank.

Variant r2 records the fixed selector. support labels the actual short prefix.
Only c0 and cc have exactly the same full protocol as the D6.7 endpoints.
"""
import argparse
import json
from pathlib import Path

import torch

from . import inc_few_readers as few, inc_native as native
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_bank_inputs import (ARMS, AUDIT, BASE, BANK, PARENTS, READERS, SOURCES, allocation, check_bank,
                              keys, prior, selection, selector, signature)
from .inc_relay import selected
from .inc_source_swap import CACHE, indexes, read, require
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import pool_reference

FILES = (*few.FILES, *("e002/"+s+".py" for s in (
    "inc_bank_source","inc_bank_inputs","inc_source_swap","inc_source_swap_check","inc_relay",
    "inc_order_check","inc_score","scoring","inc_parent","inc_few_readers_check","inc_bank_source_check")))


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","pairs"):
        p.add_argument("--"+name,type=Path,required=True)
    return p.parse_args(argv)


def metadata(sample, split):
    return dict(schema="e002/bank-source-v1",source=str(sample.run),manifest=sample.manifest_sha256,
                pairs_sha=digest(split),arms=list(ARMS),sources=SOURCES,selector="R2",readers=READERS,
                parent=AUDIT,cache=CACHE,files={s:digest(EXP/s) for s in FILES})


def same(row, old):
    require(native.same(row,old) and row["margin"]==old["margin"]
            and json.loads(json.dumps(row["answer"]))==old["answer"], "D6.7 endpoint differs")


def record(lm, pack, q, sel, arm, first, bank, parents, refs, ledger):
    qid = q["question_id"]
    parent,link = parents["R2",PARENTS[arm],qid] if arm in PARENTS else (None,None)
    replay = parent is not None and first
    if parent is not None and not replay:
        row = {k:v for k,v in parent.items() if k not in ("key","status","fingerprint")}
        row.update(seconds=0.,reused_from=parent["key"])
        ledger.add(reused=1)
    else:
        with few.intervene(pack, BANK if bank else BASE, READERS, bank) as trace:
            row = answer_record(lm,pack,q,sel,"r2",sel["support"])
        row["few"] = trace
        if replay:
            same(row,parent)
            if bank:
                require(trace==parent["few"], "D6.7 bank trace replay")
        ledger.add(generations=1,generated_tokens=row["answer"]["steps"],replays=int(replay),
                   extra_logits_per_head=28*trace["extra_logits_per_head_layer"])
    check_bank(row.get("few",{}),sel["bank_id"],refs)
    require(row["answer"]["decode_ok"] and row["input"]==parents["R2",BASE,qid][0]["input"],
            "prompt or answer position changed")
    return dict(row,test="inc-bank-source",arm=arm,selection=sel,parent=link,replay=replay,
                diagnostic=arm not in PARENTS)


def donor_rows(host, sample, donors, refhash, refs):
    features,pools,pixels = {},{},{}
    for a,rid in donors.items():
        px,grid_thw = load(sample.support_image(rid),host.device)
        pixels[rid] = tensor_digest(px)
        z = host.features(px,grid_thw,taps=())["z"]
        pool,anchors = pool_reference(z,(24,24))
        require(tensor_digest(z)==refhash[rid] and tensor_digest(pool)==refs[rid]["pool"], "wrong donor or pool")
        features[a],pools[a] = z,(pool,anchors)
    return features,pools,pixels


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    root,src = run_dir(),args.source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and src.name=="dataset" and args.pairs.resolve()==root/"pairs.json",
            "private X shard required")
    sample = Sample(src)
    batch = selected(sample,args.pairs)
    donor_map = allocation(sample)
    index,refhash = indexes(sample)
    parents,refs,entries = prior(sample)
    meta = metadata(sample,args.pairs)
    path = root/"provenance/bank_source.json"
    if not path.exists():
        write_json(path,meta)
    require(read(path)==meta, "changed provenance")
    fp = digest(path)
    store = Store(root/"answers/bank_source.jsonl")
    expected = keys(batch)
    for i,r in enumerate(store.all()):
        require(r["fingerprint"]==fp and r["status"]=="passed" and tuple(r["key"])==expected[i], "stale row")
    ledger = Ledger("inc-bank-source",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(store.keys)):
        host = QwenHost()
        lm = host.lm
        for i,pair in enumerate(batch):
            pid = pair["pair_id"]
            donors = donor_map[pid]
            features,pools,pixels = donor_rows(host,sample,donors,refhash,refs)
            ledger.add(ref_vision=len(donors))
            banks = {}
            for _,item in sample.sides(pair):
                view = item["view_id"]
                qid = view+"::binary"
                q = sample.by_question[qid]
                base = parents["R2",BASE,qid][0]
                query = index["R2",view]
                v,vi = selector(sample,item,query,entries[view],host.device)
                ledger.add(cache_hits=1)
                full = lm.ids_for(lm.template(q["body"]),[576,576])
                pos = lm.positions(full,grid(host.device))
                template_sha = tensor_digest(full)
                packs = {}
                for a,rid in donors.items():
                    spec = (*pools[a],v,vi,{})
                    pack = native.assemble(host,q,full,pos,spec)
                    sel = selection(base,a+"0",donors,refs,refhash,pixels,query)
                    require(sel["row_hashes"]==native.identity(spec) and sel["template_sha256"]==template_sha
                            and sel["pos_sha256"]==tensor_digest(pack.pos) and int(pack.pos.max())==int(pos.max()),
                            "short rows or positions changed")
                    packs[a] = pack
                    if a not in banks:
                        banks[a] = few.prefix(lm,host,q,full,pos,spec,dict(z=features[a]))
                        ledger.add(bank_builds=1,bank_tokens=591)
                    prefix = torch.cat((pack.embeds[:,:15],features[a].unsqueeze(0)),1)
                    check_bank(signature(banks[a]),rid,refs)
                    require(banks[a]["prefix"]==(tensor_digest(prefix),tensor_digest(pos[:,:,:591])), "prefix changed")
                for arm in ARMS:
                    key = arm,"r2",qid
                    if store.has(*key):
                        continue
                    require(key==expected[len(store.keys)], "key order")
                    sel = selection(base,arm,donors,refs,refhash,pixels,query)
                    sel.update(endpoint=int(pos.max()),embeds_sha256=tensor_digest(packs[arm[0]].embeds))
                    row = record(lm,packs[arm[0]],q,sel,arm,i==0,banks.get(arm[1]),parents,refs,ledger)
                    store.put(key,dict(row,fingerprint=fp))
                    ledger.add(records=1)
            progress(f"bank-source {i+1}/{len(batch)} {pid} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==set(expected), "incomplete")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    run(arguments())
