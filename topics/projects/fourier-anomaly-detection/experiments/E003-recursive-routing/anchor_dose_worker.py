"""R142. Keep the exterior views, change a selected anchor at matched nominal length."""
import torch

import anchor_dose as dose
import anchor_mix_verify as mix
from anchor_dose_verify import KEYS, validate
from carrier_verify import donor_inputs, load_layouts
from carrier_worker import Reader, switch
from control import append, digest
from frontend import Host, prompt_signature
from propagation_worker import donors, original, rerun, same, _same_score
import propagation_input as pi
from runio import Shard, grouped, product, rows, sha_tensor
from stage_anchor_dose import ARM
from worker import balanced


def view(prompt, ids, pair, anchor, outside):
    """Splice by grid index. Verify active rows independently by selected-set membership."""
    q = prompt.query
    union = pair["treated"]+pair["control"]
    z = outside.clone()
    z[union] = anchor[union]
    inp = switch(prompt,z)
    mask = set(union)
    idx = torch.tensor(ids,device=q.device,dtype=torch.long)
    active = inp.hidden[0,inp.qpos[idx]]
    same(active,inp.query[idx])
    assert active.shape==(192,q.shape[-1])
    inner = torch.tensor([i in mask for i in ids],device=q.device,dtype=torch.bool)
    same(active[inner],anchor[idx[inner]])
    same(active[~inner],outside[idx[~inner]])
    proof = {k:sha_tensor(x) if len(x) else None for k,x in
             (("inner",active[inner]),("outer",active[~inner]),("active",active))}
    return inp,proof


def trial(host, reader, p, q_cpu, src, carrier, normal, ids, layout, ref, j, target, base):
    cost = pi.cost(src.pixels,carrier.pixels)
    pair = pi.choose_cost(cost,ids,layout["M"],target)
    assert j==ref["donor"] and cost.tolist()==ref["cost_sq"]
    assert all(pair[k]==ref[k] for k in pair)
    note = dict(donor=j,status=ref["status"],reference=digest(ref))
    if pair["status"]!="ok":
        assert pair["status"]=="insufficient_controls"
        return note
    assert normal.shape==q_cpu.shape==(576,3584)
    anchors,energy,errors = dose.make(q_cpu,normal,pair["pairs"],ids)
    q = p.query
    anchors = {k:v.to(q.device) for k,v in anchors.items()}
    anchors["Q"] = q
    sources = {"Q":q}
    towers = {}
    for letter,side in mix.SIDES.items():
        z,record = rerun(host,src,carrier,pair[side],q)
        assert record==ref[side+"_tower"]
        towers[letter]=digest(record)
        sources[letter]=z
    scores,blocks = {},{}
    for key in KEYS:
        a,b = key
        inp,witness = view(p,ids,pair,anchors[a],sources[b])
        if key=="QQ":
            r=base
        else:
            r=reader.read(inp,ids,f"{j}/{key}")
            if a=="Q":
                _same_score(r,ref[mix.SIDES[b]+"_scores"]["R"]["common"])
        assert r["active_sha"]==witness["active"] and r["position_hash"]==base["position_hash"]
        scores[key],blocks[key]=r,witness
    return dict(**note,normal=1-j,normal_sha=sha_tensor(normal),towers=towers,
                energy=energy,errors=errors,scores=scores,blocks=blocks)


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    validate(cfg)
    data=balanced(mix.records(cfg),ex.i,ex.n)
    ids=[s["id"] for s in data]
    old=mix.history(cfg,ids)
    layouts=load_layouts(cfg,ids)
    support=grouped(rows(["support"]))
    host=Host()
    path,meta=ex.w/"predictions.jsonl",ex.w/"donors.jsonl"
    audited=cfg["audit"]
    name=None
    calls=swaps=0
    for i,sample in enumerate(data):
        sid,current=sample["id"],product(sample)
        if current!=name:
            carriers,note=donors(host,current,support[current],audited)
            normals=donor_inputs(current,note["donors"],support[current],"R111",[],[])
            append(meta,note)
            name=current
        ref,layout=old.pop(sid),layouts.pop(sid)
        assert layout["branch"]==ref["branch"] and layout["sha256"]==sample["sha256"]==ref["sha256"]
        p,src=original(host,sample,audited)
        assert src.tower==ref["tower"] and all(ref[k]==v for k,v in prompt_signature(p).items())
        reader=Reader(host,audited)
        base=reader.read(p,layout["R"],"R")
        _same_score(base,ref["base"]["R"])
        active=sample["label"] if audited else sample["tiny"]
        assert len(ref["swaps"])==2*int(active)
        q_cpu=p.query.cpu()
        notes=[trial(host,reader,p,q_cpu,src,carriers[j],normals[1-j],layout["R"],layout,
                     w,j,sample["target"][0],base) for j,w in enumerate(ref["swaps"])]
        same(p.hidden[0,p.qpos],p.query)
        assert sha_tensor(p.query)==src.tower["visual_sha"]
        append(path,dict(id=sid,role=sample["role"],sha256=sample["sha256"],arm=ARM,reference=digest(ref),
                         base=base,swaps=notes,primary=reader.calls,branch=layout["branch"]))
        calls+=reader.calls
        swaps+=2*sum(n["status"]=="ok" for n in notes)
        if i==0 or (i+1)%5==0 or i+1==len(data):
            ex.progress(rows=i+1,total=len(data),id=sid,primary_forwards=calls,
                        interventions=swaps,peak=torch.cuda.max_memory_allocated())
        del p,src,q_cpu,reader
    assert not old and not layouts
    ex.finish([path,meta],study="R142",audit=audited,images=len(data),rows=len(data),
              id_hash=digest(ids),primary_forwards=calls,interventions=swaps)


if __name__=="__main__":
    main()
