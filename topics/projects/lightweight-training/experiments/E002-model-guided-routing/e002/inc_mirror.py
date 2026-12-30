"""P3. Separate moving visual rows (a), recreating them (b) and reranking them (c).

All arms share the original location prompt. Flips are applied before resizing.
I is the native answer reused from late24.avg64 except on shard witnesses.
Only I carries a ground truth. Control views are diagnostic interventions.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import digest, run_dir
from .inc_place import NATIVE, QUADS, eligible, evidence, vote
from .inc_relay import pair_list, safe_output
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest

VIEWS = ("I","H","V","HV")
MODES = ("a","b","c")
ARMS = ("I", *(m+"-"+v for v in VIEWS[1:] for m in MODES))


def invert(index, view, size=24):
    """An involution for flattened grid cells, quadrants and 8x8 pooled bins."""
    if view not in VIEWS or not 0 <= index < size*size:
        raise ValueError("invalid grid or mirror")
    y,x = divmod(index,size)
    return (size-1-y if "V" in view else y)*size + (size-1-x if "H" in view else x)


def label(name,view):
    return QUADS[invert(QUADS.index(name),view,2)] if name in QUADS else name


def flipped(image,view):
    from PIL import Image
    if view not in VIEWS:
        raise ValueError("invalid mirror")
    if "H" in view:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if "V" in view:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return image


def source_image(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def encode(host,raw,view,ledger):
    from .images import pixels, resized_digest
    import torch
    img = flipped(raw,view)
    if flipped(img,view).tobytes() != raw.tobytes():
        raise ValueError("pixel inversion failed")
    px,grid = pixels([img])
    if tuple(px.shape)!=(2304,1176) or px.dtype!=torch.bfloat16:
        raise ValueError("unexpected processor layout")
    out = host.features(px.to(host.device),grid.to(host.device),taps=(24,))
    ledger.add(vision_passes=1)
    return out,dict(original=resized_digest(raw),transformed=resized_digest(img),
                    pixels=tensor_digest(px),z=tensor_digest(out["z"]))


def signature(source,late,ids):
    native, meta = evidence(source,late,ids)
    return native,dict(meta,mirror=digest(__file__))


def residuals(original, mirrored, r0, ra, rank0, view, dev, matches, sub, tap):
    """Physical correspondence errors for original top-24 positions and the pooled support."""
    import torch
    from torch.nn.functional import cosine_similarity
    moved = [invert(i,view) for i in rank0]
    map0 = original["match_cell"][tap,rank0].tolist()
    projected = [invert(i,view) for i in map0]
    forward = matches[moved].tolist()
    e = [max(abs(a//24-b//24),abs(a%24-b%24)) for a,b in zip(forward,projected)]
    projected_sub = [invert(i,view,2) for i in original["match_sub"][tap,rank0].tolist()]
    ref_projected = r0[[invert(i,view,8) for i in range(64)]]
    def dist(x,y):
        return (1-cosine_similarity(x.float(),y.float())).tolist()
    return dict(match=forward, expected=projected, match_error=e, sub=sub[moved].tolist(), expected_sub=projected_sub,
                dev=dev[moved].tolist(), dev0=original["dev"][tap,rank0].tolist(),
                query_cos=dist(original["z"][rank0],mirrored["z"][moved]), ref_cos=dist(ref_projected,ra))


def run_pair(host,sample,pair,native,store,ledger,meta,witness):
    import torch
    from .features import TAPS
    from .inc_native import assemble, identity, load_query, same
    from .main_table import answer_record, grid
    from .signals import local_deviation, pool_reference, topk_stable
    pid,refid = pair["pair_id"],pair["support"]["R1"]
    tap = TAPS.index(24)
    rawref = source_image(sample.support_image(refid))
    refs,ref_pixels = {},{}
    for v in VIEWS:
        refs[v],ref_pixels[v] = encode(host,rawref,v,ledger)
    r0,anchors = pool_reference(refs["I"]["z"],(24,24),8,8)
    lm = host.lm
    for role,item in sample.sides(pair):
        old = native[pid,role]
        q = sample.by_question[old["question_id"]]
        qid = q["question_id"]
        if all(store.has(qid,a) for a in ARMS):
            continue
        ids = lm.ids_for(lm.template(q["body"]),[576,576])
        pos = lm.positions(ids,grid(host.device))
        raw = source_image(sample.data/item["image"])
        orig,path = load_query(host,sample,item,"R1",refs["I"],refid,ledger,None)
        rank0 = topk_stable(orig["dev"][tap],24)
        source_hash = digest(path)
        if old["selection"]["source_hash"]!=source_hash or old["selection"]["query_cells"]!=sorted(rank0):
            raise ValueError("H24 source mismatch")
        if witness:
            fresh,px0 = encode(host,raw,"I",ledger)
            dev0,mat0,sub0,_ = local_deviation(fresh["h24"],refs["I"]["h24"],(24,24))
            if any(not torch.equal(x,y) for x,y in ((fresh["z"],orig["z"]),(dev0,orig["dev"][tap]),
                                                      (mat0,orig["match_cell"][tap]),(sub0,orig["match_sub"][tap]))):
                raise ValueError("native witness features differ")
        else:
            px0 = dict(original=item["resized_sha256"],cached=source_hash)
        for v in VIEWS:
            modes = ("I",) if v=="I" else MODES
            if all(store.has(qid,"I" if m=="I" else m+"-"+v) for m in modes):
                continue
            cell_order = [invert(i,v) for i in rank0]
            pool_index = [invert(i,v,8) for i in range(64)]
            if [pool_index[i] for i in pool_index]!=list(range(64)) or [invert(i,v) for i in cell_order]!=rank0:
                raise ValueError("grid inversion failed")
            if v != "I":
                fresh,px = encode(host,raw,v,ledger)
                dev,mat,sub,_ = local_deviation(fresh["h24"],refs[v]["h24"],(24,24))
                rank_new = topk_stable(dev,24)
                rv,anchor_v = pool_reference(refs[v]["z"],(24,24),8,8)
                if not torch.equal(anchor_v,anchors):
                    raise ValueError("anchor grid changed")
                residual = residuals(orig,fresh,r0,rv,rank0,v,dev,mat,sub,tap)
            else:
                px,rank_new,residual = px0,rank0,None
            cache = {}
            for mode in modes:
                arm = "I" if mode=="I" else mode+"-"+v
                if store.has(qid,arm):
                    continue
                ordered = rank_new if mode=="c" else cell_order
                cells = sorted(ordered)
                source_cells = [invert(i,v) for i in cells]
                cell_ids = torch.tensor(cells,device=host.device)
                if mode in ("I","a"):
                    r,z = r0[pool_index],orig["z"][source_cells]
                    if not (torch.equal(r[pool_index],r0) and torch.equal(z,orig["z"][source_cells])):
                        raise ValueError("feature permutation failed")
                else:
                    r,z = rv,fresh["z"][cell_ids]
                inputs = r,anchors,z,cell_ids,{}
                packed = assemble(host,q,ids,pos,inputs)
                vlabel,counts = vote(ordered)
                sel = dict(view=v,mode=mode,query_cells=cells,source_cells=source_cells,ranked=ordered,
                           ref_anchors=anchors.tolist(),ref_source=pool_index,vote=vlabel,votes=counts,
                           ref_pixels=ref_pixels[v if mode in ("b","c") else "I"],query_pixels=px if mode!="a" else px0,
                           source_hash=source_hash,ref_id=refid,row_hashes=identity(inputs),
                           template_sha256=tensor_digest(ids),pos_sha256=tensor_digest(packed.pos),
                           overlap=len(set(cell_order)&set(ordered)),residual=residual if mode=="c" else None)
                if mode=="I" and any(old["selection"][f]!=sel[f] for f in
                                     ("query_cells","ref_anchors","row_hashes","template_sha256","pos_sha256")):
                    raise ValueError("identity is not the original native input")
                key = tuple(sel["row_hashes"]+[sel["pos_sha256"]])
                reuse = None
                if mode=="I" and not witness:
                    rec = {k:y for k,y in old.items() if k not in ("key","status","fingerprint","reused_from")}
                    reuse = NATIVE
                elif key in cache:
                    row,reuse = cache[key]
                    rec = dict(row)
                else:
                    rec = answer_record(lm,packed,q,sel,"base","R1")
                    ledger.add(generations=1,generated_tokens=rec["answer"]["steps"])
                    if mode=="I" and not same(rec,old):
                        raise ValueError("native witness answer differs")
                    cache[key] = rec,arm
                if reuse:
                    rec.update(seconds=0.,reused_from=reuse)
                    ledger.add(reused=1)
                if mode!="I":
                    rec.pop("truth_letter",None)
                    rec.pop("truth_semantic",None)
                rec.update(arm=arm,selection=sel,menu=q["menu"],test="inc-mirror",provenance=meta)
                store.put((qid,arm),rec)
                ledger.add(rows=1)
    ledger.add(pairs=1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("source","pairs","late"):
        parser.add_argument("--"+k,type=Path,required=True)
    args=parser.parse_args()
    run,src=run_dir(),args.source.resolve(strict=True)
    safe_output(src,run)
    safe_output(args.late.resolve(strict=True),run)
    if (run/"answers/mirror.jsonl").resolve().parent!=run/"answers":
        raise ValueError("unexpected output link")
    ids=pair_list(args.pairs)
    if not set(ids)<=set(eligible(src)):
        raise ValueError("only complete parent location pairs")
    native,meta=signature(src,args.late,ids)
    meta["shard"]=digest(args.pairs)
    store=Store(run/"answers/mirror.jsonl")
    valid={(row["question_id"],arm) for row in native.values() for arm in ARMS}
    for r in store.all():
        if r["provenance"]!=meta or tuple(r["key"]) not in valid:
            raise ValueError("stale or unrelated shard")
    if store.keys==valid:
        return
    import torch
    from .cohort import Sample
    from .qwen import QwenHost
    sample=Sample(src)
    lookup={x["pair_id"]:x for x in sample.pairs}
    ledger=Ledger("inc-mirror:qwen",run=run)
    with torch.no_grad(),stage(ledger):
        host=QwenHost()
        for i,pid in enumerate(ids):
            if all(store.has(native[pid,s]["question_id"],arm) for s in ("normal","visible") for arm in ARMS):
                continue
            run_pair(host,sample,lookup[pid],native,store,ledger,meta,i==0)
            progress(f"inc-mirror {pid} complete",run=run)
        if store.keys!=valid:
            raise ValueError("coverage incomplete")


if __name__=="__main__":
    main()
