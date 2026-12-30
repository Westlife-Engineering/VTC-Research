"""L9. Exchange whole images in the fixed binary template on X.

The first letter is the reference slot. The original question ID is a join
key only. Both AD readouts use a single complete ADHost.pair per cell.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from . import inc_gain, inc_gain_input, inc_native
from .cohort import Sample
from .config import AD_DIR, EXP, digest, load_pilot, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_relay import selected
from .inc_source_swap import read, require
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

CELLS = tuple("AV AN BV BN VA NA VB NB VV NN VN NV DV DN EV EN".split())
ROUTES = {"qwen": ("all28", "global", "full"), "ad": ("ad", "paired")}
SUPPORT = {"A": "R1", "B": "R2"}
L6 = "4f7766d38d71c8dc92852ab871bf1e6cdb414fd16fa71222979363efb07bafc7"
PIXELS = "4b437cf5851645d24e8be2b31281362a6aefd2326a1e9abf0e84147bb36c3f4b"
FILES = [*inc_gain.FILES, "e002/inc_ownership.py"]
PROVENANCE = {"all28":"native", "global":"native", "full":"native", "ad":"source_swap", "paired":"ablate"}


def metadata(sample, pairs, model):
    return dict(schema="e002/ownership-v1", source=str(sample.run), manifest=sample.manifest_sha256,
                pairs_sha=digest(pairs), model=model, cells=list(CELLS), routes=list(ROUTES[model]),
                parent_sha=inc_gain.PARENTS[model][1], paired_sha=L6 if model=="ad" else None,
                input_sha=PIXELS, revisions=load_pilot()["revisions"],
                ad_source=digest(AD_DIR/"modeling_ad_copilot.py") if model=="ad" else None,
                files={f:digest(EXP/f) for f in FILES})


def successors(pairs):
    groups = defaultdict(list)
    for p in pairs:
        groups[p["product"],p["camera"]].append(p["pair_id"])
    result = {}
    for group in groups.values():
        ids = sorted(group)
        require(len(set(ids)) == len(ids) == 4, "four X pairs per product and camera")
        result.update(zip(ids, ids[1:]+ids[:1], strict=True))
    require(len(result) == len(pairs) and set(result.values()) == set(result), "donor permutation")
    return result


def sources(p, donor):
    require(p["pair_id"]!=donor["pair_id"] and all(p[k]==donor[k] for k in ("product","camera","support")),
            "foreign donor")
    views = dict(A=p["support"]["R1"], B=p["support"]["R2"],
                 V=p["visible"]["view_id"], N=p["normal"]["view_id"],
                 D=donor["visible"]["view_id"], E=donor["normal"]["view_id"])
    require(len(set(views.values()))==6, "overlapping image sources")
    return views


def question_id(views, cell):
    return views[cell[0] if cell[1] in SUPPORT else cell[1]]+"::binary"


def paired_parents(src, qids, hashes):
    """Read L6's actual paired R1 answers only. No paired R2 rows in L6."""
    audit = src.parent/"summary/ablate/audit.json"
    require(digest(audit)==L6, "L6 audit")
    hashes[str(audit)] = L6
    data = read(audit)
    require(data["manifest"]==X_MANIFEST and data["source"]==str(src) and data["n"]==360, "L6 cohort")
    result = {}
    for filename, proof in data["shards"].items():
        path = Path(filename)
        require(path.resolve()==path and path.parents[3]==src.parent/"work"
                and digest(path)==proof["sha256"], "L6 answers")
        hashes[filename] = proof["sha256"]
        with path.open("rb") as stream:
            for line, raw in enumerate(stream, 1):
                if b"::binary" not in raw or b"ad-paired" not in raw:
                    continue
                row = json.loads(raw)
                qid = row["question_id"]
                if qid not in qids or row["arm"]!="ad-paired":
                    continue
                key = "R1","paired",qid
                require(key not in result and row["key"]==["ad-paired","base",qid]
                        and row["status"]=="passed" and row["support"]=="R1" and row["variant"]=="base"
                        and row["fingerprint"]==proof["meta"] and row["asked_id"]==qid
                        and row["kind"]=="binary" and row["answer"]["decode_ok"], "L6 identity")
                result[key] = row,dict(path=filename,sha256=proof["sha256"],line=line,key=row["key"],
                                       fingerprint=row["fingerprint"])
    require(len(result)==len(qids), "incomplete L6 endpoints")
    return result


def verify_fingerprints(old, hashes):
    for (_,route,_),(row,loc) in old.items():
        meta = Path(loc["path"]).parents[1]/"provenance"/(PROVENANCE[route]+".json")
        if str(meta) not in hashes:
            hashes[str(meta)] = digest(meta)
        require(hashes[str(meta)]==loc["fingerprint"]==row["fingerprint"], "parent fingerprint")


def parents(sample, model, qids):
    old = paired_parents(sample.run,qids,{}) if model=="ad" else {}
    for s in SUPPORT.values():
        for (route,qid),value in inc_gain.parents(sample,s,model,qids).items():
            old[s,route,qid] = value
    verify_fingerprints(old,{})
    return old


def image_state(host, model, sample, view, proof):
    item = sample.support_rows[view] if view in sample.support_rows else sample.items[view]
    require(item["image_sha256"]==proof["image"] and item["resized_sha256"]==proof["rgb"], "image identity")
    px, thw = load(sample.data/item["image"],host.device)
    require(px.dtype==torch.bfloat16 and px.shape==(2304,1176) and thw.tolist()==[[1,48,48]]
            and tensor_digest(px)==proof["sha0"], "original BF16 image")
    if model=="ad":
        return proof["sha0"],px,None
    features = host.features(px,thw,taps=(16,24))
    return proof["sha0"],features,{k:tensor_digest(v) for k,v in features.items()}


def layouts(host, model, ref, qry, ledger):
    rp,r,rh = ref
    qp,q,qh = qry
    if model=="qwen":
        choices,g,geometry = inc_gain.native_layouts(r,q)
        for route,(rv,ri,qv,qi,_) in choices.items():
            inp = rv,ri,qv,qi,dict(ref_anchors=ri.tolist(),query_cells=qi.tolist())
            yield route,inp,dict(ref_pixels=rp,query_pixels=qp,ref_features=rh,query_features=qh,
                row_hashes=inc_native.identity(inp),comparison="absent",g16=g,
                geometry=geometry if route=="all28" else None)
        return
    features = host.pair(r,q,taps=())
    ledger.add(paired_tower=1)
    rv,qv = features["ref"]["z"],features["qry"]["z"]
    cr,cq = features["cmp_ref"],features["cmp_qry"]
    for x,n in ((rv,576),(qv,576),(cr,100),(cq,100)):
        require(x.shape==(n,3584) and x.dtype==torch.bfloat16 and bool(torch.isfinite(x).all()), "AD rows")
    require(torch.equal(rv,qv)==(rp==qp) and (rp==qp or not torch.equal(cr,cq)), "AD slot identity")
    indices = torch.arange(576,device=rv.device)
    raw = list(map(tensor_digest,(rv,qv)))
    cmp = list(map(tensor_digest,(cr,cq)))
    for route in ROUTES[model]:
        paired = route=="paired"
        sent = torch.arange(676,device=rv.device) if paired else indices
        a,b = (torch.cat((rv,cr)),torch.cat((qv,cq))) if paired else (rv,qv)
        inp = a,sent,b,sent,dict(ref_anchors=indices.tolist(),query_cells=indices.tolist())
        yield route,inp,dict(ref_pixels=rp,query_pixels=qp,ref_features={"z":raw[0]},query_features={"z":raw[1]},
            row_hashes=inc_native.identity(inp),raw_hashes=raw,tower_comparison=cmp,
            comparison_hashes=cmp if paired else [None,None],comparison="qry" if paired else "off",
            g16=None,geometry=None)


def endpoint(parent, sel, route):
    if route!="paired":
        inc_gain.endpoint(parent,sel)
        return
    fields = ("support","support_view_id","ref_anchors","query_cells","template_sha256","pos_sha256",
              "comparison","ref_pixels","query_pixels","embeds_sha256","endpoint","raw_hashes","comparison_hashes")
    require(all(sel[k]==parent["selection"][k] for k in fields), "paired L6 input")


def output(rec):
    return {k:rec[k] for k in ("answer","scores","input","margin")}


def response(host, pack, inp, q, sel, key, first, old, previous, ledger):
    route,cell,qid = key
    support = sel["support"]
    parent,locator = old.get((support,route,qid),(None,None))
    replay = first and parent is not None
    repeat = first and route=="paired" and support=="R2"
    if parent is not None:
        endpoint(parent,sel,route)
    if previous is not None:
        require(previous["selection"]==sel and previous["parent"]==locator and previous["replay"]==replay
                and previous["answer"]["decode_ok"] and (previous["repeat"] is not None)==repeat, "resume mismatch")
        rec = previous
    elif parent is not None and not replay:
        rec = {k:v for k,v in parent.items() if k not in ("key","status","diagnostic","reused_from")}
        rec.update(seconds=0.,reused_from=parent["key"],selection=sel,repeat=None)
        ledger.add(reused=1)
    else:
        rec = answer_record(host.lm,pack,q,sel,cell,support)
        require(rec["answer"]["decode_ok"], "decode positions")
        ledger.add(generations=1,replays=int(replay),generated_tokens=rec["answer"]["steps"])
        rec["repeat"] = None
        if repeat:
            # No L6 R2 answer. Repack through ADHost's ordinary two-slot API.
            r,_,v,_,_ = inp
            direct = host.pack(q["body"],(r[:576],r[576:]),(v[:576],v[576:]))
            require(torch.equal(pack.pos,direct.pos) and torch.equal(pack.embeds,direct.embeds), "paired repack")
            again = answer_record(host.lm,direct,q,sel,cell,support)
            require(output(rec)==output(again), "paired R2 answer changed")
            rec["repeat"] = output(again)
            ledger.add(repeats=1,repeat_tokens=again["answer"]["steps"])
    if parent is not None:
        require(inc_native.same(rec,parent) and json.loads(json.dumps(output(rec)))==output(parent), "parent drift")
    rec.update(arm=route,variant=cell,parent=locator,replay=replay)
    return rec


@torch.no_grad()
def run(source,pairs,model):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    out,src = run_dir(),source.resolve(strict=True)
    root = src.parent
    require(__debug__ and out.parents[1]==root/"work" and src==root/"dataset" and pairs.resolve()==out/"pairs.json",
            "private X shard")
    sample = Sample(src)
    require(sample.manifest_sha256==X_MANIFEST and digest(root/"summary/gain-input/audit.json")==PIXELS, "X lock")
    index = inc_gain_input.index(root)
    require(index.keys()==sample.items.keys()|sample.support_rows.keys() and
            len({v["sha0"] for v in index.values()})==900, "X pixel coverage")
    batch = selected(sample,pairs)
    by_id = {p["pair_id"]:p for p in sample.pairs}
    donors = successors(sample.pairs)
    plan = [(p,sources(p,by_id[donors[p["pair_id"]]])) for p in batch]
    expected = [(r,c,question_id(views,c)) for _,views in plan for c in CELLS for r in ROUTES[model]]
    qids = {q for _,_,q in expected}
    require(len(qids)==2*len(batch) and qids<=sample.by_question.keys(), "binary question set")
    old = parents(sample,model,qids)
    meta = metadata(sample,pairs,model)
    file = out/"provenance/ownership.json"
    if not file.exists():
        write_json(file,meta)
    require(read(file)==meta, "changed metadata")
    fp = digest(file)
    store = Store(out/"answers/ownership.jsonl")
    previous = {}
    for row in store.all():
        key = tuple(row["key"])
        require(row["status"]=="passed" and row["fingerprint"]==fp and key==expected[len(previous)], "stale answer")
        previous[key] = row
    ledger = Ledger("inc-ownership",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(previous)):
        ad = model=="ad"
        host = ADHost() if ad else QwenHost()
        require(not ad or host.modeling_sha256==meta["ad_source"], "AD source")
        lm = host.lm
        for i,(p,views) in enumerate(plan):
            states = {k:image_state(host,model,sample,v,index[v]) for k,v in views.items()}
            ledger.add(images=len(states),vision=0 if ad else len(states))
            signatures = set()
            for cell in CELLS:
                a,b = cell
                qid = question_id(views,cell)
                q = sample.by_question[qid]
                require(q["pair_id"]==p["pair_id"] and q["kind"]=="binary" and q["prefix"]==lm.prefix, "question")
                ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
                pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
                for route,inp,info in layouts(host,model,states[a],states[b],ledger):
                    key = route,cell,qid
                    info.update(support=SUPPORT.get(a,a),support_view_id=views[a],query_view_id=views[b],
                                donor_id=donors[p["pair_id"]])
                    pack,sel = packed_input(host,q,ids,pos,inp,info)
                    sign = sel["template_sha256"],sel["pos_sha256"],sel["embeds_sha256"]
                    require(sign not in signatures, "inert swap")
                    signatures.add(sign)
                    rec = response(host,pack,inp,q,sel,key,i==0,old,previous.get(key),ledger)
                    if key not in previous:
                        rec.update(test="inc-ownership",model=model,fingerprint=fp,diagnostic=a not in SUPPORT)
                        store.put(key,rec)
                        ledger.add(records=1)
            progress(f"{model} {i+1}/{len(plan)} {len(store.keys)}/{len(expected)}",run=out)
        require(store.keys==set(expected), "incomplete answers")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--pairs",type=Path,required=True)
    parser.add_argument("--model",choices=tuple(ROUTES),required=True)
    run(**vars(parser.parse_args()))
