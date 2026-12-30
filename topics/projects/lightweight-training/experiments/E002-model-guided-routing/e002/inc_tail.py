"""Transfer test with 8 existing support rows as causal readers in native Qwen.

The full inputs have 64 normal rows and 24 query rows. Moving eight rows
across the delimiter gives 56+32 visual slots, with original M-RoPE and
value per row preserved. Only the final intervention is a mixed-trajectory
diagnostic. The four real-input answers all use the common L3 menu.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from .config import digest, run_dir
from .inc_paths import window
from .inc_relay import layer_io, pair_list, safe_output, same
from .inc_sem import SIDES, BAND, dataset, groups, jobs, prompts, records
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest

# One reference per row and column, two per quadrant in the 8x8 pool.
PICK = (2, 14, 16, 28, 35, 47, 49, 61)
KEEP = tuple(i for i in range(64) if i not in PICK)
LAYOUTS = ("original", "front", "back")
ARMS = (*[x+"_"+s for x in LAYOUTS for s in SIDES], "zero_A", *["relay_"+s for s in SIDES])
ROUTE = "late24.avg64"


def prior(source, root, plans):
    """Cross-check groups, common prompts and available natural 88-row controls."""
    sem, old, files = {}, {}, {}
    manifest = digest(source/"data/MANIFEST.sha256")
    views = {v for g in plans.values() for v in g["views"].values()}
    for path in sorted(root.glob("sem-*/answers/sem.jsonl")):
        files[str(path.resolve())] = digest(path)
        for r in records(path):
            pid,k,v,a = r["key"]
            if pid in plans and a == "N":
                if ((pid,k,v) in sem or r["group"] != plans[pid] or r["provenance"]["manifest"] != manifest
                        or r["status"] != "passed"):
                    raise ValueError("duplicate or unmatched L3 donor group")
                sem[pid,k,v] = r
    if set(sem) != {(pid,k,v) for pid,g in plans.items() for k,v in jobs(g)}:
        raise ValueError("missing L3 prompts")
    for path in sorted(root.glob("late-*/answers/native.jsonl")):
        files[str(path.resolve())] = digest(path)
        fingerprint = digest(path.parents[1]/"provenance/native.json")
        for r in records(path):
            if r["arm"] == ROUTE and r["variant"] == "base" and r["view_id"] in views:
                key = r["view_id"],r["kind"]
                if key in old or r["status"] != "passed" or r["fingerprint"] != fingerprint:
                    raise ValueError("duplicate or invalid native control")
                old[key] = r
    if any((g["views"][s],k) not in old for g in plans.values() for s in SIDES for k in g["kinds"]):
        raise ValueError("incomplete native controls")
    return sem,old,dict(files=files,manifest=manifest,source=str(source.resolve()),implementation=digest(__file__))


def layout(base, name):
    """Every value, absolute source index and coordinate moves as one unit."""
    import torch
    r,q = base.ref_rows,base.query_rows
    if len(r)!=64 or len(q)!=24 or name not in LAYOUTS or int(q[0]-r[-1]) != 3:
        raise ValueError("unexpected layout")
    if name == "original":
        return base,r[-8:],q
    get = lambda x: torch.tensor(x, device=r.device, dtype=torch.long)
    ix,kept = get(PICK),get(KEEP)
    selected = r[ix]
    between = r[-1]+get([1,2])
    query = [selected,q] if name == "front" else [q,selected]
    rr,qq = r[:56],torch.arange(int(q[0])-8,int(q[-1])+1,device=r.device)
    carrier,visual = (qq[:8],qq[8:]) if name == "front" else (qq[-8:],qq[:-8])
    take = torch.arange(base.embeds.size(1),device=r.device)
    take[int(r[0]):int(q[-1])+1] = torch.cat([r[kept],between,*query])
    ri,qi = base.index
    order = [ri[ix],qi] if name == "front" else [qi,ri[ix]]
    packed = replace(base,embeds=base.embeds.index_select(1,take),pos=base.pos.index_select(2,take),
                     ref_rows=rr,query_rows=qq,index=[ri[kept],torch.cat(order)])
    inv = take.argsort()
    if (not torch.equal(packed.embeds[:,inv],base.embeds) or not torch.equal(packed.pos[:,:,inv],base.pos)
            or not torch.equal(take[carrier],selected) or not torch.equal(take[visual],q)
            or not torch.equal(take[rr],r[kept]) or not torch.equal(take[rr[-1]+get([1,2])],between)):
        raise ValueError("content, coordinates or boundaries changed")
    return packed,carrier,visual


def run_prompt(host, inputs, group, prompt, variant, origin, old, store, ledger, meta, previous):
    import torch
    from .inc_native import assemble, identity
    from .main_table import grid, answer_record
    lm = host.lm
    pid = group["pairs"][0]
    k = prompt["kind"]
    key0 = pid,k,variant
    if all(store.has(*key0,a) for a in ARMS):
        return
    ids = lm.ids_for(lm.template(prompt["body"]), [576,576])
    pos = lm.positions(ids,grid(host.device))
    orig = {s:assemble(host,prompt,ids,pos,inputs[s]) for s in SIDES}
    banks,base,info_by_arm = {},{},{}
    for arm in ARMS:
        key = key0+(arm,)
        mode,s = arm.split("_")
        switch = mode in ("zero","relay")
        if switch and store.has(*key):
            continue
        slot = {"zero":"front","relay":"back"}.get(mode,mode)
        raw = "N" if switch else s
        packed,carrier,visual = layout(orig[raw], slot)
        if arm.endswith("_N") and not switch:
            base[slot] = packed
        other = base[slot]
        fixed = torch.ones(packed.embeds.shape[1],dtype=torch.bool,device=visual.device)
        fixed[visual] = False
        if (not torch.equal(packed.pos[:,:,fixed],other.pos[:,:,fixed])
                or not torch.equal(packed.embeds[:,fixed],other.embeds[:,fixed])
                or not torch.equal(packed.pos[:,:,visual],orig[raw].pos[:,:,orig[raw].query_rows])):
            raise ValueError("expected differences only on the 24 physical query cells")
        sel = dict(layout=slot, raw=raw, trajectory=s if switch else None, band=list(BAND) if switch else None,
                   carrier=carrier.tolist(), visual=visual.tolist(), ref_index=packed.index[0].tolist(),
                   anchors=inputs[raw][1].tolist(), cells=inputs[raw][3].tolist(), row_hashes=identity(inputs[raw]),
                   carrier_hash=tensor_digest(packed.embeds[0,carrier]), carrier_pos=tensor_digest(packed.pos[:,:,carrier]),
                   visual_pos=tensor_digest(packed.pos[:,:,visual]), pos=tensor_digest(packed.pos),
                   template=tensor_digest(ids))
        target = window(banks[slot,"N"],banks[slot,s],BAND) if switch else None
        with layer_io(lm,packed,carrier,target) as info:
            rec = answer_record(lm,packed,prompt,sel,variant,"R1")
        ledger.add(answer_forwards=1,decode_forwards=rec["answer"]["steps"]-1)
        trace = info.pop("trace")
        if (rec["body_sha256"] != origin["body_sha256"] or prompt["menu"] != origin["menu"]
                or info["layers"] != 28 or info["decode_steps"] != rec["answer"]["steps"]-1):
            raise ValueError("prompt or decoder differs")
        if not switch:
            banks[slot,s] = trace
            info_by_arm[arm] = rec
        diffs = torch.stack([(x!=y).any(-1).sum() for x,y in zip(trace,banks[slot,"N"])]).tolist()
        if diffs[0] or (slot != "back" and any(diffs)) or (switch and any(diffs[:14]+diffs[21:])):
            raise ValueError("causal control or window failed")
        info.update(from_N=diffs, sha256=tensor_digest(torch.stack(trace)))
        if switch and (mode == "zero" or s == "N"):
            if any(info["changed"]) or not same(rec,info_by_arm[slot+"_N"]):
                raise ValueError("identity changed")
        if mode == "original" and k != "binary" and variant == "base":
            control = old[group["views"][s],k]
            if control["selection"]["row_hashes"] != sel["row_hashes"]:
                raise ValueError("88-row native input changed")
            if s in ("A","N") and not same(rec,control):
                raise ValueError("A-menu native endpoint changed")
        for field in ("truth_letter","truth_semantic","view_id","role","defect_code","area_bin","small_batch"):
            del rec[field]
        rec.update(test="inc-tail",arm=arm,group=group,receiver_view=group["views"][raw],
                   menu=prompt["menu"],intervention=info,provenance=meta)
        if store.has(*key):
            before = previous[key]
            if not same(before,rec) or before["selection"] != sel or before["intervention"] != info:
                raise ValueError("resumed inputs differ")
        else:
            store.put(key,rec)
            ledger.add(rows=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source","pairs","prior"):
        p.add_argument("--"+k, type=Path,required=True)
    args = p.parse_args()
    run,src = run_dir(),args.source.resolve(strict=True)
    for root in (src,args.prior.resolve(strict=True)):
        safe_output(root,run)
    if (run/"answers/tail.jsonl").resolve().parent != run/"answers":
        raise ValueError("unexpected output link")
    plans,questions = dataset(src)
    plans = {pid:plans[pid] for pid in pair_list(args.pairs)}
    sem,old,meta = prior(src,args.prior,plans)
    meta.update(shard=digest(args.pairs))
    store = Store(run/"answers/tail.jsonl")
    previous = {tuple(r["key"]):r for r in store.all()}
    valid = {(pid,k,v,a) for pid,g in plans.items() for k,v in jobs(g) for a in ARMS}
    if not previous.keys() <= valid or any(r["provenance"] != meta for r in previous.values()):
        raise ValueError("stale input or wrong shard")
    if previous.keys() == valid:
        return
    import torch
    from .cohort import Sample
    from .images import load
    from .inc_native import load_query
    from .inc_routes import route
    from .qwen import QwenHost
    ledger = Ledger("inc-tail:qwen",run=run)
    sample = Sample(src)
    with torch.no_grad(),stage(ledger):
        host = QwenHost()
        for pid,g in plans.items():
            if all(store.has(pid,k,v,a) for k,v in jobs(g) for a in ARMS):
                continue
            sup = g["support"]
            ref = host.features(*load(sample.support_image(sup),host.device))
            ledger.add(ref_vision=1)
            inputs = {}
            for s,v in g["views"].items():
                item = sample.items[v]
                f,path = load_query(host,sample,item,"R1",ref,sup,ledger,None)
                exemplar = old[v,next(iter(g["kinds"]))]
                if digest(path) != exemplar["selection"]["source_hash"]:
                    raise ValueError("changed feature cache")
                inputs[s] = route(ROUTE,f,ref["z"],item["resized_sha256"])
            for k,v,q in prompts(g,questions):
                run_prompt(host,inputs,g,q,v,sem[pid,k,v],old,store,ledger,meta,previous)
            ledger.add(groups=1)
            progress(f"inc-tail {pid} complete",run=run)


if __name__=="__main__":
    main()
