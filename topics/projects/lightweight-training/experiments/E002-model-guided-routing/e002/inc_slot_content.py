"""L8. Full-image R1 slot identity controls on expand_1, binary questions only.

Keep both raw grids, the comparison indices, all text, and its M-RoPE fixed
within each layout. Cross-product / cross-camera donors are R1 supports only.
This offline diagnostic uses an extra support and full AD computation.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from . import inc_ablate as l6, inc_slot as l7
from .cohort import Sample
from .config import EXP, digest, hkey, run_dir
from .images import load
from .inc_native import same
from .inc_relay import selected
from .inc_slot import require
from .main_table import answer_record
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

AUDIT = "1568a9b6e49499c0b2688a559117501c1b6cd1a048eec7bb2843f1c27f7ab240"
BITS = ("10","01")
KINDS = ("cross","roll","grid")
OLD = tuple("ad-slot"+b for b in BITS)
NEW = {f"ad-slot{b}-{k}":(b,k) for b in BITS for k in KINDS}
AXIS = tuple((2*i+1)*24//20 for i in range(10))
GRID = tuple(24*y+x for y in AXIS for x in AXIS)
SHIFT = 37


def donor_map(support_rows):
    """Pure R1-only lookup. No target pixels, labels, pair IDs or predictions."""
    refs = {k:(s["product"],s["camera"]) for k,s in support_rows.items() if s["label"]=="R1"}
    ranked = {}
    for ref,(prod,cam) in refs.items():
        choices = [k for k,(p,c) in refs.items() if prod!=p and cam!=c]
        require(bool(choices), "no cross-product and cross-camera R1")
        ranked[ref] = sorted(choices,key=lambda k:(hkey(42,"L8-cross",[ref,k]),k))
    # Deterministic bipartite matching conserves the comparison block multiset.
    owners = {}
    def assign(ref,seen):
        for donor in ranked[ref]:
            if donor in seen:
                continue
            seen.add(donor)
            if donor not in owners or assign(owners[donor],seen):
                owners[donor] = ref
                return True
        return False
    for ref in sorted(refs,key=lambda k:(hkey(42,"L8-order",k),k)):
        require(assign(ref,set()), "no balanced R1 donor assignment")
    return {r:d for d,r in owners.items()}


def audit(sample,pairs):
    root = sample.run.parent
    path = root/"summary/slot/audit.json"
    require(digest(path)==AUDIT, "unknown L7 audit")
    doc = json.loads(path.read_bytes())
    split = root/"config/expand_1.json"
    require(doc["source"]==str(sample.run) and doc["manifest"]==sample.manifest_sha256
            and digest(split)==doc["splits"]["expand_1"], "wrong source or split")
    allowed = set(json.loads(split.read_bytes()))
    require(len(allowed)==180 and all(p["pair_id"] in allowed and p["batch"]=="expand_1" for p in pairs),
            "L8 is restricted to expand_1")
    return doc


def endpoints(doc,pairs,sample):
    """Re-use the two verified L7 actual answers, never the H24 arms."""
    wanted = {(a,p[side]["view_id"]+"::binary") for a in OLD for p in pairs for side in ("normal","visible")}
    result = {}
    for name,proof in doc["shards"].items():
        path = Path(name)
        shard = path.parents[1]
        pairfile = shard/"pairs.json"
        require(path.resolve()==path and shard.parent.parent==sample.run.parent/"work"
                and digest(pairfile)==proof["pairs_sha"], "L7 shard location")
        ids = set(json.loads(pairfile.read_bytes()))
        if not any(p["pair_id"] in ids for p in pairs):
            continue
        meta = shard/"provenance/slot.json"
        require(digest(meta)==proof["meta"] and digest(path)==proof["sha256"]
                and json.loads(meta.read_bytes())==l7.metadata(sample,pairfile), "L7 source or answers changed")
        with path.open() as f:
            for line in f:
                if '"kind": "binary"' not in line or '"arm": "ad-slot' not in line:
                    continue
                row = json.loads(line)
                key = a,qid = row["arm"],row["question_id"]
                if key not in wanted:
                    continue
                require(key not in result and row["key"]==[a,"base",qid] and row["pair_id"] in ids
                        and row["fingerprint"]==proof["meta"] and row["support"]=="R1"
                        and row["test"]=="inc-slot" and row["status"]=="passed", "L7 endpoint identity")
                result[key] = row
    require(result.keys()==wanted, "missing L7 endpoints")
    return result


def metadata(sample,pairfile):
    meta = l7.metadata(sample,pairfile)
    meta["source_files"]["e002/inc_slot_content.py"] = digest(EXP/"e002/inc_slot_content.py")
    return dict(meta,schema="e002/ad-slot-content-v1",l7_audit=AUDIT,
                arms={k:list(v) for k,v in NEW.items()},generated=list(NEW),reused=list(OLD),
                comparison_source="cross R1 self, R1 self rolled right, R1 merger grid norm-matched",
                shift=SHIFT,grid=list(GRID),split="expand_1",questions="binary",donors=donor_map(sample.support_rows),
                h24_selector="disabled; all raw rows")


def blocks(reference,own,cross):
    require(reference.ndim==2 and len(reference)==576 and own.shape==cross.shape==(100,reference.shape[1])
            and all(x.dtype==torch.bfloat16 and torch.isfinite(x).all() for x in (reference,own,cross)),
            "invalid comparison source")
    raw = reference[list(GRID)]
    norm = lambda x: x.float().norm(dim=1)
    target,before = norm(own),norm(raw)
    require(bool((target>0).all() and (before>0).all()), "zero row")
    scaled = (raw.float()*(target/before)[:,None]).bfloat16()
    values = dict(cross=cross,roll=own.roll(SHIFT,0),grid=scaled)
    stats = {}
    for kind,x in values.items():
        after = norm(x)
        require(bool((after>0).all() and torch.isfinite(after).all()), "invalid replacement norm")
        rel = (after/target-1).abs()
        angle = torch.nn.functional.cosine_similarity(own.float(),x.float(),dim=1)
        stats[kind] = dict(target_mean=float(target.mean()),source_mean=float((before if kind=="grid" else after).mean()),
            actual_mean=float(after.mean()),max_relative=float(rel.max()),mean_relative=float(rel.mean()),
            cosine_mean=float(angle.mean()),changed_rows=int((x!=own).any(1).sum()),
            input_sha=tensor_digest(raw if kind=="grid" else cross if kind=="cross" else own))
        require(stats[kind]["changed_rows"]>0 and (kind!="grid" or float(rel.max())<.005),
                "inert or unmatched grid")
    return values,stats


def routes(feats,cross):
    r,q,own = feats["ref"]["z"],feats["qry"]["z"],feats["cmp_ref"]
    require(q.shape==r.shape and q.dtype==r.dtype and torch.isfinite(q).all(), "query raw")
    values,stats = blocks(r,own,cross)
    values["base"] = own
    hashes = {k:tensor_digest(t) for k,t in values.items()}
    require(len(set(hashes.values()))==4, "identical interventions")
    raw = torch.arange(576,device=r.device)
    longer = torch.arange(676,device=r.device)
    out = {}
    raw_hashes = [tensor_digest(r),tensor_digest(q)]
    for b in BITS:
        for k,x in values.items():
            a = "ad-slot"+b+("" if k=="base" else "-"+k)
            ri,qi = (longer,raw) if b=="10" else (raw,longer)
            rv,qv = (torch.cat([r,x]),q) if b=="10" else (r,torch.cat([q,x]))
            sel = dict(raw="full",ref_anchors=raw.tolist(),query_cells=raw.tolist(),raw_hashes=raw_hashes,
                       comparison=b,comparison_hashes=[hashes[k] if bit=="1" else None for bit in b])
            if k!="base":
                sel.update(content=k,dose=stats[k],original_comparison=hashes["base"])
            out[a] = (rv,ri,qv,qi,sel)
    return out


def witness(host,q,ids,pos,data,info,old,ledger):
    proofs = {}
    for a in OLD:
        packed,sel = l6.packed_input(host,q,ids,pos,data[a],info)
        prior = old[a,q["question_id"]]
        rec = answer_record(host.lm,packed,q,sel,"base","R1")
        require(all(prior["selection"][k]==v for k,v in sel.items()) and same(rec,prior)
                and json.loads(json.dumps(rec["answer"]))==prior["answer"], "L7 witness failed")
        proofs[a] = dict(question=q["question_id"],embeds=sel["embeds_sha256"],pos=sel["pos_sha256"],
                         answer=rec["answer"],scores=rec["scores"])
        ledger.add(replays=1,replay_tokens=rec["answer"]["steps"])
    return proofs


@torch.no_grad()
def run(args):
    from .adcopilot import ADHost
    root,src = run_dir(),args.source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and args.pairs.resolve()==root/"pairs.json", "private shard required")
    sample = Sample(src)
    pairs = selected(sample,args.pairs)
    doc = audit(sample,pairs)
    meta = metadata(sample,args.pairs)
    path = root/"provenance/content.json"
    require(not path.exists() or json.loads(path.read_bytes())==meta, "changed job fingerprint")
    write_json(path,meta)
    fp = digest(path)
    expected = {(a,"base",p[s]["view_id"]+"::binary") for p in pairs for s in ("normal","visible") for a in NEW}
    store = Store(root/"answers/content.jsonl")
    for row in store.all():
        require(row["fingerprint"]==fp and row["status"]=="passed" and tuple(row["key"]) in expected, "foreign answer")
    ledger = Ledger("inc-slot-content",run=root,extra=dict(fingerprint=fp))
    proof = root/"acceptance/identity.json"
    with stage(ledger,pairs=len(pairs),previous=len(store.keys)):
        old = endpoints(doc,pairs[:1],sample)
        host = ADHost()
        require(host.modeling_sha256==meta["model_file"], "AD code changed")
        cache = {}
        for i,pair in enumerate(pairs):
            refid = pair["support"]["R1"]
            donor = meta["donors"][refid]
            ref = load(sample.support_image(refid),host.device)[0]
            if donor not in cache:
                px = load(sample.support_image(donor),host.device)[0]
                cache[donor] = (host.pair(px,px,taps=())["cmp_ref"].clone(),tensor_digest(px))
                ledger.add(extra_donor_tower=1)
            cross,donor_pixels = cache[donor]
            for side,item in sample.sides(pair):
                query = load(sample.data/item["image"],host.device)[0]
                q = sample.by_question[item["view_id"]+"::binary"]
                info = dict(ref_pixels=tensor_digest(ref),query_pixels=tensor_digest(query),
                            support_view_id=refid,support="R1")
                data = routes(host.pair(ref,query,taps=()),cross)
                ledger.add(paired_tower=1)
                ids = host.ids(q["body"])
                pos = host.lm.positions(ids,host.grid(2))
                if i==0 and side=="normal":
                    write_json(proof,witness(host,q,ids,pos,data,info,old,ledger))
                for a,(_,k) in NEW.items():
                    key = (a,"base",q["question_id"])
                    if store.has(*key):
                        continue
                    extra = dict(info,donor=donor,donor_pixels=donor_pixels) if k=="cross" else info
                    packed,sel = l6.packed_input(host,q,ids,pos,data[a],extra)
                    rec = answer_record(host.lm,packed,q,sel,"base","R1")
                    require(rec["answer"]["decode_ok"], "decode positions")
                    store.put(key,dict(rec,fingerprint=fp,arm=a,test="inc-slot-content"))
                    ledger.add(generations=1,generated_tokens=rec["answer"]["steps"])
            progress(f"{i+1}/{len(pairs)} {pair['pair_id']} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==expected, "missing answers")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path),identity=digest(proof))


if __name__=="__main__":
    run(l6.arguments())
