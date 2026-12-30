"""M2. Exchange H32 subpatches at fixed physical locations within each host.

N/V share R1, AD comparison input always comes from N. Eligible cells
contain both touched and untouched subpatches. Four-positive cells with
unequal area have their own exploratory max/min contrast, never a negative.
"""
from __future__ import annotations

import argparse
from itertools import permutations
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .cohort import view_key
from .config import digest, run_dir
from .images import load
from .inc_graft import Inputs, transplant, RAW, CMP
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, stage, tensor_digest

OTHER = {"N": "V", "V": "N"}
MAIN = ("target", "sibling", "whole")
DENSE = ("dense_max", "dense_min")


def project(mask):
    """Mass in units of one ninth of a native pixel, in merger cell-major order."""
    if mask.shape != (1024, 1024) or not mask.any():
        raise ValueError("wrong mask geometry")
    y, x = np.nonzero(mask)
    mass = sum(np.bincount((3*y+dy)//64*48 + (3*x+dx)//64, minlength=2304)
               for dy in range(3) for dx in range(3))
    blocks = mass.reshape(24,2,24,2).transpose(0,2,1,3).reshape(RAW,4)
    if blocks.sum() != 9*len(x):
        raise ValueError("mask mass not conserved")
    return blocks


def selection(mass, rms):
    """Pair the largest eligible positive subpatches to untreated siblings.
    Pixel amplitude, computed before either vision model, fixes the pairing.
    """
    if mass.shape != (RAW,4) or len(rms) != RAW*4 or mass.sum() <= 0:
        raise ValueError("bad subpatch descriptors")
    plans = {arm:[] for arm in ("base", *MAIN, *DENSE)}
    cells, dense, uniform, pairs = [], [], [], []

    def cost(i,j):
        return abs(math.log((rms[i]+1e-6)/(rms[j]+1e-6))) + .25*((i^j)==3)

    for c in np.flatnonzero(mass.sum(1)).tolist():
        rank = sorted(range(4*c,4*c+4), key=lambda i: (-mass[c, i%4], i))
        pos = [i for i in rank if mass[c,i%4]]
        neg = [i for i in rank if not mass[c,i%4]]
        if not neg:
            if mass[c].min() == mass[c].max():
                uniform.append(c)
                continue
            dense.append(c)
            plans["dense_max"].append(rank[0])
            plans["dense_min"].append(min(rank,key=lambda i:(mass[c,i%4],i)))
            continue
        cells.append(c)
        take = pos[:len(neg)]
        choices = min(permutations(neg,len(take)), key=lambda order: (
            sum(cost(i,j) for i,j in zip(take, order)), order))
        plans["target"].extend(take)
        plans["sibling"].extend(choices)
        plans["whole"].extend(range(4*c,4*c+4))
        pairs.extend([i,j,cost(i,j)] for i,j in zip(take,choices))
    plans = {k:sorted(v) for k,v in plans.items() if v or k=="base"}
    union = np.flatnonzero(mass.sum(1)).tolist()
    frac = {k:float(mass.ravel()[idx].sum()/mass.sum()) for k,idx in plans.items()}
    return dict(cells=cells, dense=dense, uniform=uniform, union=union, plans=plans, pairs=pairs,
                coverage=frac, unmatched=1.-frac.get("target",0.), mass9=int(mass.sum()),
                masses={str(c):mass[c].tolist() for c in union},
                rms={str(c):rms[4*c:4*c+4] for c in union},
                frame_cells=[c for c in union if c//24 in (0,23) or c%24 in (0,23)])


class SubInputs(Inputs):
    def __init__(self, source, pairs, model):
        super().__init__(source,pairs,model)
        path = source/"features/qwen/index.json"
        self.index = json.loads(path.read_text())
        self.provenance.update(subcell=digest(__file__), index=digest(path))

    def prepare(self, pair):
        items = {s:self.sample.items[pair[side]["view_id"]] for s,side in (("N","normal"),("V","visible"))}
        questions = {s:next(q for q in self.sample.questions_of(it["view_id"]) if q["kind"]=="binary")
                     for s,it in items.items()}
        if len({q["body"] for q in questions.values()}) != 1:
            raise ValueError("different recipient prompts")
        with Image.open(self.sample.data/items["V"]["mask"]) as image:
            mass = project(np.asarray(image)>0)
        if (9*items["V"]["mask_pixels"] != mass.sum()
                or not np.allclose(np.asarray(items["V"]["coverage"]).ravel(), mass.sum(1)/128**2,
                                   rtol=0.,atol=5.01e-7)):
            raise ValueError("area differs from parent")
        px = {s:load(self.sample.data/it["image"])[0] for s,it in items.items()}
        views = {s:it["view_id"] for s,it in items.items()}
        hashes = {s:tensor_digest(p) for s,p in px.items()}
        if any(hashes[s] != self.index[view_key(v)]["pixel_sha256"] for s,v in views.items()):
            raise ValueError("pixel hash mismatch")
        rms = (px["N"].float()-px["V"].float()).square().mean(-1).sqrt().tolist()
        info = selection(mass,rms)
        direct = self.offsets[views["V"],views["N"]]
        info.update(pixel_hash=hashes,views=views,R1=pair["support"]["R1"],area=items["V"]["area_bin"],
                    defect=items["V"]["defect_code"], from_R1={s:it["alignment"] for s,it in items.items()},
                    direct={k:direct[k] for k in ("shift_cells","ncc","ncc_aligned","peak")})
        return questions, info, px


def measure(x,y):
    return dict(rms=(x.float()-y.float()).square().mean(-1).tolist(),
                cosine=(1-F.cosine_similarity(x.float(),y.float(),dim=-1)).tolist())


@torch.no_grad()
def run_pair(ctx, host, pair, store, previous, ledger):
    pid, model = pair["pair_id"],ctx.model
    questions, info, pixels = ctx.prepare(pair)
    keys = [("subcell",model,pid,s,a) for s in OTHER for a in info["plans"]]
    if all(store.has(*k) for k in keys):
        return
    ref_px, thw = load(ctx.sample.support_image(info["R1"]), host.device)
    if model == "ad":
        src = {s:host.pair(ref_px,px.to(host.device),taps=(32,)) for s,px in pixels.items()}
        ledger.add(vision_passes=4, comparison_encodes=2, comparison_aggregates=2)
        refs = {s:torch.cat((obj["ref"]["z"],obj["cmp_ref"])) for s,obj in src.items()}
        if not torch.equal(refs["N"],refs["V"]):
            raise ValueError("AD reference depends on donor")
        ref, cmp = refs["N"],src["N"]["cmp_qry"]
        feats = {s:o["qry"] for s,o in src.items()}
    else:
        ref = host.features(ref_px, thw, taps=())["z"]
        cmp = ref[:0]
        feats = {s:host.features(px.to(host.device), thw, taps=(32,)) for s,px in pixels.items()}
        ledger.add(vision_passes=3)
    z = {s:f["z"] for s,f in feats.items()}
    h = {s:f["h32"].flatten(0,1) for s,f in feats.items()}
    order = torch.argsort(host.inverse)

    def merge(side, mixed):
        ordered = mixed.reshape(RAW,4,-1).index_select(0,order).flatten(0,1)
        if model=="ad":
            if mixed is h[side] and not torch.equal(ordered,src[side]["qry"]["pre"]):
                raise ValueError("wrong AD subpatch permutation")
            ordered = torch.cat((src[side]["ref"]["pre"],ordered))
        out = host.vi.merger(ordered)
        ledger.add(merger_replays=1)
        if model=="ad" and not torch.equal(out[:RAW][host.inverse],ref[:RAW]):
            raise ValueError("merger intervention changed AD support")
        return out[-RAW:][host.inverse]

    all_cells = info["union"]
    selected = [4*c+i for c in all_cells for i in range(4)]
    dose = measure(h["N"][selected],h["V"][selected])
    n = RAW+(CMP if model=="ad" else 0)
    body = questions["N"]["body"]
    lm = host.lm
    ids = lm.ids_for(lm.template(body),[n,n])
    pos = lm.positions(ids,grid(host.device))
    hashes = dict(ref=tensor_digest(ref),cmp=tensor_digest(cmp),pos=tensor_digest(pos),ids=tensor_digest(ids),
                  z={s:tensor_digest(x) for s,x in z.items()},h={s:tensor_digest(x) for s,x in h.items()})
    for side,other in OTHER.items():
        if not torch.equal(merge(side,h[side]),z[side]):
            raise ValueError("H32 identity failed")
        full = transplant(h[side],h[other],selected)[0]
        endpoint = merge(side,full)
        if not torch.equal(endpoint,transplant(z[side],z[other],all_cells)[0]):
            raise ValueError("all-mask H32 and post-merger graft differ")
        replay = {}
        for arm, indices in info["plans"].items():
            key = ("subcell",model,pid,side,arm)
            mixed, moves = transplant(h[side],h[other],indices)
            raw = merge(side,mixed) if indices else z[side]
            changed = (raw != z[side]).any(-1).nonzero().flatten().tolist()
            active = sorted({j//4 for j in indices})
            if not set(changed) <= set(active):
                raise ValueError("leak to untreated merger cells")
            if arm=="whole" and not torch.equal(raw,transplant(z[side],z[other],active)[0]):
                raise ValueError("matched-cell H32 and post-merger graft differ")
            query = torch.cat((raw,cmp))
            packed = lm.assemble(ids,pos,[ref,query],prompt=body)
            if (query.size(0)!=n or ref.size(0)!=n or not torch.equal(packed.embeds[0,packed.ref_rows],ref)
                    or not torch.equal(packed.embeds[0,packed.query_rows],query)
                    or not torch.equal(packed.pos,pos.to(host.device))):
                raise ValueError("packed input mismatch")
            identity = arm=="base" and (side=="N" or model=="qwen")
            sel = dict(side=side,arm=arm,indices=indices,changed_subpatch=moves,changed=changed,
                       hashes=hashes,all_cell_equivalence=True,all_cell_sha=tensor_digest(endpoint),
                       matched_cell_equivalence=arm=="whole",raw_sha=tensor_digest(raw),h32_dose=dose,
                       merger_dose=measure(z[side][active],raw[active]),clamp="N" if model=="ad" else "none",
                       parent_identity=identity)
            sig = sel["raw_sha"]
            if key in previous:
                row = previous[key]
                if row["selection"] != sel or row["pair_info"] != info:
                    raise ValueError("stale transplant")
            else:
                if sig in replay:
                    old_key,old = replay[sig]
                    row = dict(old,reused_from=list(old_key),seconds=0.,selection=sel)
                else:
                    row = answer_record(lm,packed,questions[side],sel,"base","R1")
                    row.pop("truth_letter")
                    row.pop("truth_semantic")
                    row.update(test="subcell",model=model,provenance=ctx.provenance,pair_info=info)
                    ledger.add(generations=1,generated_tokens=len(row["answer"]["ids"]))
                if identity:
                    ctx.verify_identity(row)
                store.put(key,row)
                ledger.add(rows=1)
            replay.setdefault(sig,(key,row))
    ledger.add(pairs=1)


def execute(ctx, output):
    ledger = Ledger("inc-subcell:"+ctx.model,run=output)
    with stage(ledger):
        store = Store(output/"answers/subcell.jsonl")
        previous = {tuple(r["key"]):r for r in store.all()}
        ids = {p["pair_id"] for p in ctx.pairs}
        if any(k[2] not in ids or r["model"]!=ctx.model or r["provenance"]!=ctx.provenance for k,r in previous.items()):
            raise ValueError("unexpected shard or modified source")
        host=None
        for pair in ctx.pairs:
            pid=pair["pair_id"]
            if store.has("subcell",ctx.model,pid,"N","base"):
                arms = previous["subcell",ctx.model,pid,"N","base"]["pair_info"]["plans"]
                if all(store.has("subcell",ctx.model,pid,s,a) for s in OTHER for a in arms):
                    continue
            if host is None:
                if ctx.model=="ad":
                    from .adcopilot import ADHost
                    host=ADHost()
                else:
                    from .qwen import QwenHost
                    host=QwenHost()
            run_pair(ctx,host,pair,store,previous,ledger)
        ledger.notes(pairs=len(ctx.pairs),prior=len(previous),provenance=ctx.provenance)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--pairs",type=Path,required=True)
    parser.add_argument("--model",choices=("ad","qwen"),required=True)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--shards",type=Path,nargs="+")
    parser.add_argument("--cases",type=Path)
    parser.add_argument("--graft",type=Path)
    args=parser.parse_args()
    source,output=args.source.resolve(),run_dir()
    for path in (output,output/"answers/subcell.jsonl",output/"logs/timing.jsonl",output/"summary"):
        if path.resolve().is_relative_to(source):
            parser.error("never write into parent")
    ctx=SubInputs(source,args.pairs,args.model)
    if args.audit:
        from .inc_subcell_audit import audit
        audit(ctx,args.shards or [output],output,args.cases,args.graft)
    elif args.shards or args.cases or args.graft:
        parser.error("--shards, --cases and --graft require --audit")
    else:
        execute(ctx,output)


if __name__=="__main__":
    main()
