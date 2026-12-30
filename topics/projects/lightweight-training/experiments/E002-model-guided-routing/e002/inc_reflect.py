"""B6. R1, P only. Reflect the direction of self-fill at the reference pools.

Self and rotated reproduce J4's matching and pooling. Construct their negative
tangents before BF16 rounding. Only the reference in the LLM input changes.
AD still runs its full paired tower, without exposing comparison rows.
"""
import argparse
import json
from pathlib import Path

import torch

from . import inc_counterpart as j4, inc_window as j3
from .cohort import Sample
from .config import EXP, digest, load_pilot, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_counterpart import read, require
from .inc_native import identity, same
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import pool_reference, topk_stable

ARMS = ("base","self","reflect","rotated","reflect_rot","scale","unit_self","unit_reflect")
PARENTS = {
    "ad": (j3.H24,"2eb01631763838e1f96fa7bbc092f0433cd8663d470a2973d4ce6e7f4a880452"),
    "qwen": ("late24.avg64","9877293065dcb3c6ad2b1a9cc8203ba55f42dd65b357e4022d3d66aa2bb3c3b2"),
}
INITIAL = "c91935d512044ac484de93d2fc7877acb4c97694cc739e332bf8684e4470cf82"
FILES = (*j4.FILES,"e002/inc_window.py","e002/inc_reflect.py")


def owner(sample):
    root = j3.owner(sample)
    path = root/"provenance/initial.json"
    require(sample.manifest_sha256==j3.P and digest(path)==INITIAL and read(path)["parent"]==str(sample.run)
            and read(path)["run"]==str(root),"expected P and R")
    return root


def metadata(sample,pairfile,model):
    return dict(schema="e002/reflect-v1",model=model,source=str(sample.run),manifest=sample.manifest_sha256,
                pairs_sha=digest(pairfile),initial=INITIAL,parent=list(PARENTS[model]),support="R1",
                revisions=load_pilot()["revisions"],cache_audit=j3.CACHE_AUDIT[j3.P],arms=list(ARMS),
                files={f:digest(EXP/f) for f in FILES})


def originals(sample,model,questions):
    """Bind AD to J3 and native to the exact original shards accepted by J3."""
    root = owner(sample)
    arm,sha = PARENTS[model]
    audit = root/f"summary/window-{model}/audit.json"
    require(digest(audit)==sha,"window audit changed")
    doc = read(audit)
    require(doc["model"]==model and doc["source"]==str(sample.run) and doc["manifest"]==j3.P
            and doc["n"]==len(sample.pairs)==180 and doc["questions"]==len(sample.questions)==1063
            and arm in doc["arms"],"window cohort")
    if model=="ad":
        sources = {Path(p):s["sha256"] for p,s in doc["shards"].items()}
    else:
        index = root/"summary/a2full/audit.json"
        require(digest(index)==doc["baseline_files"][str(index)],"native audit changed")
        sources = {Path(p):s["sha256"] for p,s in read(index)["shards"].items()}
        require(all(doc["baseline_files"][str(p)]==h for p,h in sources.items()),"wrong native source")
    found = {}
    for path,h in sources.items():
        require(path==path.resolve() and path.parents[3]==root/"work" and digest(path)==h,"changed parent answers")
        with path.open() as f:
            for line,raw in enumerate(f,1):
                r = json.loads(raw)
                qid = r["question_id"]
                if r["arm"]!=arm or qid not in questions or r["variant"]!="base":
                    continue
                require(qid not in found and r["key"]==[arm,"base",qid] and r["status"]=="passed"
                        and r["support"]=="R1" and r["asked_id"]==qid,"baseline key")
                found[qid] = r,dict(path=str(path),sha256=h,line=line,key=r["key"],fingerprint=r["fingerprint"])
    require(found.keys()==questions.keys(),"missing P baseline")
    return found


def directions(x,y,d):
    """FP32 targets on affected pools, rounded once per arm by interventions()."""
    nx,ny = (z.norm(dim=1,keepdim=True) for z in (x,y))
    require((nx>0).all() and (ny>0).all(),"zero pool")
    u = x/nx
    radial = (u*y).sum(1,keepdim=True)*u
    reflect = 2*radial-y
    rotated = j4.control(x,y,d)
    return dict(base=x,self=y,reflect=reflect,rotated=rotated,reflect_rot=2*radial-rotated,
                scale=ny*u,unit_self=nx*(y/ny),unit_reflect=nx*(reflect/ny))


def interventions(ref,query,cells):
    require(ref.shape==query.shape and len(ref)==576 and ref.dtype==query.dtype==torch.bfloat16
            and cells.tolist()==sorted(set(cells.tolist())) and len(cells)==24
            and 0<=int(cells.min()) and int(cells.max())<576,"merger grid or H24 cells")
    r,q = ref[cells],query[cells]
    pools = cells//72*8+cells%24//3
    indices = pools.unique(sorted=True)
    dist = (r.float()[:,None]-q.float()[None]).norm(dim=2).tolist()
    perm,u,v = j4.assignment(dist,pools.tolist())
    groups = (indices[:,None]==pools[None,:]).float()
    d = (groups[:,:,None]*(q[perm].float()-r[perm].float())[None]).sum(1)/9
    replaced = ref.clone()
    replaced[cells] = q
    base,anchors = pool_reference(ref,(24,24),8,8)
    filled = pool_reference(replaced,(24,24),8,8)[0]
    targets = directions(base[indices].float(),filled[indices].float(),d)
    outside = torch.ones(64,device=ref.device,dtype=torch.bool)
    outside[indices] = False
    outputs,moved = {},{}
    for name in ARMS:
        z = base.clone()
        z[indices] = targets[name].to(base.dtype)
        require(torch.equal(z[outside],base[outside]) and torch.isfinite(z).all(),"outside pool changed")
        outputs[name] = z
        moved[name] = (z!=base).any(1).nonzero().flatten().tolist()
    require(torch.equal(outputs["self"],filled) and torch.equal(outputs["base"],base)
            and moved["self"]==indices.tolist(),"inert or wrong self-fill")
    # Last axis of the Gram matrix is the unrounded direction source, not a ninth arm.
    stack = torch.stack([outputs[a][indices].float() for a in ARMS]+[d],dim=1).double()
    proof = dict(perm=perm,u=u,v=v,dist=dist,pools=pools.tolist(),changed=indices.tolist(),moved=moved,
                 gram=(stack@stack.transpose(1,2)).tolist(),outside=tensor_digest(base[outside]),
                 support_cells=tensor_digest(r),query_cells=tensor_digest(q))
    return outputs,anchors,proof


def check_parent(old,sel,model):
    keys = ("ref_anchors","query_cells","source","source_hash","support","support_view_id",
            "row_hashes","template_sha256","pos_sha256")
    if model=="ad":
        keys += ("comparison","ref_pixels","ref_z","query_z","embeds_sha256","endpoint")
    require(all(old["selection"][k]==sel[k] for k in keys),"different baseline features or positions")


def render(host,q,ids,pos,info,data,old,locator,first,store,fp,ledger,model):
    qid = q["question_id"]
    rows,anchors,query,cells,proof = data
    for arm in ARMS:
        key = (arm,"base",qid)
        if store.has(*key):
            continue
        inp = (rows[arm],anchors,query,cells,dict(query_cells=cells.tolist(),ref_anchors=anchors.tolist(),
                                                   comparison="off"))
        packed,sel = packed_input(host,q,ids,pos,inp,info)
        sel["row_hashes"] = identity(inp)
        if arm=="base":
            check_parent(old,sel,model)
            if q["kind"]=="binary":
                sel["geometry"] = proof
        replay = first and arm=="base"
        if arm=="base" and not first:
            record = {k:v for k,v in old.items() if k not in ("key","status","reused_from")}
            record.update(seconds=0.,selection=sel,reused_from=old["arm"])
            ledger.add(reused=1)
        else:
            record = answer_record(host.lm,packed,q,sel,"base","R1")
            require(record["answer"]["decode_ok"],"decode failure")
            if replay:
                require(same(record,old) and json.loads(json.dumps(record["answer"]))==old["answer"],
                        "baseline replay changed")
            ledger.add(generations=1,generated_tokens=record["answer"]["steps"],replays=int(replay))
        store.put(key,dict(record,arm=arm,model=model,
                           test="inc-reflect",fingerprint=fp,parent=locator,replay=replay))
        ledger.add(records=1)


@torch.no_grad()
def run(args):
    root,model = run_dir(),args.model
    sample = Sample(args.source.resolve(strict=True))
    require(root.parents[1]==owner(sample)/"work" and args.pairs.resolve()==root/"pairs.json","private R shard")
    pairs = selected(sample,args.pairs)
    qs = {q["question_id"]:q for pair in pairs for q in sample.by_pair[pair["pair_id"]]}
    original = originals(sample,model,qs)
    meta = metadata(sample,args.pairs,model)
    path = root/"provenance/reflect.json"
    require(not path.exists() or read(path)==meta,"changed shard")
    write_json(path,meta)
    fp = digest(path)
    store = Store(root/"answers/reflect.jsonl")
    expected = {(arm,"base",qid) for arm in ARMS for qid in qs}
    for row in store.all():
        require(row["fingerprint"]==fp and tuple(row["key"]) in expected and row["status"]=="passed","foreign row")
    ledger = Ledger("inc-reflect",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(pairs),previous=len(store.keys)):
        ad = model=="ad"
        if ad:
            from .adcopilot import ADHost
            host = ADHost()
        else:
            from .qwen import QwenHost
            host = QwenHost()
        for i,p in enumerate(pairs):
            rid = p["support"]["R1"]
            ref = load(sample.support_image(rid),host.device)
            if not ad:
                rz = host.features(*ref)["z"]
                ledger.add(ref_vision=1)
            for _,item in sample.sides(p):
                f,info = j3.cache(sample,rid,item)
                ledger.add(cache_hits=1)
                if ad:
                    px = load(sample.data/item["image"],host.device)[0]
                    both = host.pair(ref[0],px,taps=())
                    rz,qz = both["ref"]["z"],both["qry"]["z"]
                    ledger.add(paired_tower=1)
                else:
                    qz = f["z"].to(host.device)
                info.update(ref_pixels=tensor_digest(ref[0]),ref_z=tensor_digest(rz),query_z=tensor_digest(qz))
                cells = torch.tensor(sorted(topk_stable(f["dev"][j3.TAPS.index(24)],24)),device=host.device)
                rows,anchors,proof = interventions(rz,qz,cells)
                data = rows,anchors,qz[cells],cells,proof
                for q in sample.questions_of(item["view_id"]):
                    ids = host.ids(q["body"]) if ad else host.lm.ids_for(host.lm.template(q["body"]),[576,576])
                    pos = host.lm.positions(ids,host.grid(2) if ad else grid(host.device))
                    render(host,q,ids,pos,info,data,*original[q["question_id"]],i==0,store,fp,ledger,model)
            progress(f"{model} {i+1}/{len(pairs)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==expected,"incomplete B6 shard")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--pairs",type=Path,required=True)
    parser.add_argument("--model",choices=PARENTS,required=True)
    run(parser.parse_args())
