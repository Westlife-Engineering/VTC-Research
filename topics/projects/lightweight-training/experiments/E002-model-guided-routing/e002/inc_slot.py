"""L7. Move the same R1 self-comparison block between AD's two original slots.

The bits describe presence after the reference and query respectively. 00 and
11 are the verified L6 nocmp and refcmp inputs, never the paired comparison.
10 and 01 have identical visual length within a raw budget. They differ in
causal history and absolute comparison coordinates. No raw row is reordered.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from . import inc_ablate as l6
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_native import same
from .inc_relay import selected
from .main_table import answer_record
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

L6_AUDIT = "4f7766d38d71c8dc92852ab871bf1e6cdb414fd16fa71222979363efb07bafc7"
PREFIX = {"full": "ad-", "h24": "ad-h24-"}
DESIGN = {prefix+suffix: (mode,bits) for mode,prefix in PREFIX.items()
          for bits,suffix in (("00","nocmp"),("10","slot10"),("01","slot01"),("11","refcmp"))}
NEW = tuple(a for a,(_,b) in DESIGN.items() if b in ("10","01"))
OLD = tuple(a for a in DESIGN if a not in NEW)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(sample):
    path = sample.run.parent/"summary/ablate/audit.json"
    require(digest(path)==L6_AUDIT, "unverified L6 audit")
    doc = json.loads(path.read_bytes())
    require(doc["source"]==str(sample.run) and doc["manifest"]==sample.manifest_sha256
            and doc["n"]==len(sample.pairs)==360 and doc["questions"]==len(sample.questions)==2128
            and doc["arms"]==list(l6.ARMS), "wrong L6 sample or arms")
    return doc


def endpoints(doc, pairs, sample):
    """Only read accepted L6 shards. Require complete question-level endpoint coverage."""
    wanted = {(a,q["question_id"]) for p in pairs for q in sample.by_pair[p["pair_id"]] for a in OLD}
    rows = {}
    for filename, proof in doc["shards"].items():
        path = Path(filename)
        shard = path.parents[1]
        pairfile = shard/"pairs.json"
        require(path.resolve()==path and shard.parent.parent==sample.run.parent/"work"
                and digest(pairfile)==proof["pairs_sha"], "L6 shard path or pairs")
        ids = set(json.loads(pairfile.read_bytes()))
        if not any(p["pair_id"] in ids for p in pairs):
            continue
        meta = shard/"provenance/ablate.json"
        require(digest(meta)==proof["meta"] and digest(path)==proof["sha256"]
                and json.loads(meta.read_bytes())==l6.metadata(sample,pairfile), "L6 shard changed")
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                key = a,qid = row["arm"],row["question_id"]
                if key not in wanted:
                    continue
                require(key not in rows and row["fingerprint"]==proof["meta"]
                        and row["pair_id"] in ids and row["key"]==[a,"base",qid]
                        and row["status"]=="passed" and row["support"]=="R1", "L6 endpoint identity")
                rows[key] = row
    require(rows.keys()==wanted, "missing L6 endpoints")
    return rows


def metadata(sample,pairfile):
    meta = l6.metadata(sample,pairfile)
    for rel in ("e002/inc_slot.py","e002/inc_relay.py","e002/records.py","e002/cohort.py","e002/runlog.py"):
        meta["source_files"][rel] = digest(EXP/rel)
    return dict(meta, schema="e002/ad-slot-v1", l6_audit=L6_AUDIT, arms={a:list(v) for a,v in DESIGN.items()},
                generated=list(NEW), comparison_source="R1 self-comparison for every retained block")


def routes(feats,scores,ref_seed,query_seed):
    base = l6.routes(feats,scores,ref_seed,query_seed)
    result = {a:base[a] for a in OLD}
    for a in NEW:
        mode,bits = DESIGN[a]
        prefix = PREFIX[mode]
        off,on = base[prefix+"nocmp"],base[prefix+"refcmp"]
        ri,qi = (on,off) if bits=="10" else (off,on)
        rv,idx_r,qv,idx_q = ri[0],ri[1],qi[2],qi[3]
        hashes = []
        for bit,values,indices,raw,anchors in zip(bits,(rv,qv),(idx_r,idx_q),(off[0],off[2]),(off[1],off[3])):
            n = len(raw)
            require(torch.equal(values[:n],raw) and torch.equal(indices[:n],anchors)
                    and len(indices)==len(values)==n+100*int(bit), "raw rows changed")
            if bit=="1":
                require(torch.equal(values[n:],feats["cmp_ref"]) and indices[n:].tolist()==list(range(576,676)),
                        "wrong comparison content or indices")
                hashes.append(tensor_digest(values[n:]))
            else:
                hashes.append(None)
        sel = dict(off[-1], comparison=bits, comparison_hashes=hashes)
        result[a] = rv,idx_r,qv,idx_q,sel
    return result


def witness(host,q,ids,pos,data,info,old,ledger):
    """One normal binary prompt per shard, four exact answer replays."""
    proofs = {}
    for a in OLD:
        packed,selection = l6.packed_input(host,q,ids,pos,data[a],info)
        rec = answer_record(host.lm,packed,q,selection,"base","R1")
        prior = old[a,q["question_id"]]
        require(selection==prior["selection"] and same(rec,prior) and json.loads(json.dumps(rec["answer"]))==prior["answer"],
                "L6 endpoint replay failure")
        proofs[a] = dict(question=q["question_id"], embeds=selection["embeds_sha256"],
                         pos=selection["pos_sha256"], answer=rec["answer"], scores=rec["scores"])
        ledger.add(replays=1,replay_tokens=rec["answer"]["steps"])
    return proofs


@torch.no_grad()
def run(args):
    from .adcopilot import ADHost
    root,src = run_dir(),args.source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and args.pairs.resolve()==root/"pairs.json", "private shard required")
    sample = Sample(src)
    pairs = selected(sample,args.pairs)
    doc = audit(sample)
    meta = metadata(sample,args.pairs)
    path = root/"provenance/slot.json"
    require(not path.exists() or json.loads(path.read_bytes())==meta, "changed shard metadata")
    write_json(path,meta)
    fp = digest(path)
    expected = {(a,"base",q["question_id"]) for p in pairs for q in sample.by_pair[p["pair_id"]] for a in NEW}
    store = Store(root/"answers/slot.jsonl")
    for row in store.all():
        require(row["fingerprint"]==fp and row["status"]=="passed" and tuple(row["key"]) in expected, "foreign answer")
    ledger = Ledger("inc-slot",run=root,extra=dict(fingerprint=fp))
    proof = root/"acceptance/identity.json"
    with stage(ledger,pairs=len(pairs),previous=len(store.keys)):
        old = endpoints(doc,pairs[:1],sample)
        host = ADHost()
        require(host.modeling_sha256==meta["model_file"], "AD source changed")
        for i,pair in enumerate(pairs):
            refid = pair["support"]["R1"]
            ref = load(sample.support_image(refid),host.device)[0]
            ref_hash = tensor_digest(ref)
            ref_seed = sample.support_rows[refid]["resized_sha256"]
            for side,item in sample.sides(pair):
                scores,info = l6.read_cache(sample,refid,item)
                query = load(sample.data/item["image"],host.device)[0]
                require(tensor_digest(query)==info["query_pixels"], "AD / Qwen pixel mismatch")
                info["ref_pixels"] = ref_hash
                data = routes(host.pair(ref,query,taps=()),scores,ref_seed,item["resized_sha256"])
                ledger.add(paired_tower=1,cache_hits=1)
                for q in sample.questions_of(item["view_id"]):
                    ids = host.ids(q["body"])
                    pos = host.lm.positions(ids,host.grid(2))
                    if i==0 and side=="normal" and q["kind"]=="binary":
                        write_json(proof,witness(host,q,ids,pos,data,info,old,ledger))
                    for a in NEW:
                        key = (a,"base",q["question_id"])
                        if store.has(*key):
                            continue
                        packed,sel = l6.packed_input(host,q,ids,pos,data[a],info)
                        rec = answer_record(host.lm,packed,q,sel,"base","R1")
                        require(rec["answer"]["decode_ok"], "decode position")
                        store.put(key,dict(rec,fingerprint=fp,arm=a,test="inc-slot"))
                        ledger.add(generations=1,generated_tokens=rec["answer"]["steps"])
            progress(f"{i+1}/{len(pairs)} {pair['pair_id']} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==expected, "incomplete shard")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path),identity=digest(proof))


if __name__=="__main__":
    run(l6.arguments())
