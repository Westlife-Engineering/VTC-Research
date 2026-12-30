"""J4. Change only the reference at H24 query locations. Original type menus.

The two models share indices only. Self and cross replace the same 24 support
cells before 3x3 pooling. Normal and rotated are synthetic controls at the
pool output. They borrow self's dose but not its tangential direction.
Mixed references are interventions, not newly labelled images.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from . import inc_ablate as l6, inc_native as native
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import pool_reference, topk_stable

ARMS = ("base", "self", "cross", "normal", "rotated")
PARENTS = {
    "ad": ("ablate", "ad-h24-nocmp", "4f7766d38d71c8dc92852ab871bf1e6cdb414fd16fa71222979363efb07bafc7"),
    "qwen": ("x1", "late24.avg64", "7ade7f4147b03966901de63c6ae8f2ca598b74b3767ed350f416190d08e394c4"),
}
FILES = ("pilot.json", *("e002/"+s+".py" for s in (
    "inc_counterpart", "inc_ablate", "inc_native", "inc_relay", "cohort", "signals", "records",
    "lm", "main_table", "adcopilot", "qwen", "images", "config", "extract", "runlog")))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def metadata(sample, pairfile, model):
    return dict(schema="e002/counterpart-v1", model=model, arms=list(ARMS), source=str(sample.run),
                manifest=sample.manifest_sha256, pairs_sha=digest(pairfile), support="R1", kind="type",
                parent=list(PARENTS[model]), files={f:digest(EXP/f) for f in FILES})


def originals(sample, model, questions):
    name, arm, lock = PARENTS[model]
    path = sample.run.parent/"summary"/name/"audit.json"
    require(digest(path)==lock, "parent audit changed")
    audit = read(path)
    require(audit["source"]==str(sample.run) and audit["manifest"]==sample.manifest_sha256
            and arm in audit["arms"] and audit["n"]==len(sample.pairs)==360, "parent cohort")
    found = {}
    for filename, proof in audit["shards"].items():
        file = Path(filename)
        require(file.resolve()==file and file.parents[3]==sample.run.parent/"work"
                and digest(file)==proof["sha256"], "parent shard")
        with file.open() as f:
            for line, raw in enumerate(f, 1):
                row = json.loads(raw)
                qid = row["question_id"]
                if row["arm"]!=arm or qid not in questions:
                    continue
                require(qid not in found and row["key"]==[arm,"base",qid] and row["status"]=="passed"
                        and row["support"]=="R1" and row["kind"]=="type" and row["variant"]=="base"
                        and row["asked_id"]==qid, "parent key")
                found[qid] = row, dict(path=filename, sha256=proof["sha256"], line=line,
                                       key=row["key"], fingerprint=row["fingerprint"])
    require(found.keys()==questions.keys(), "missing parent")
    return found


def assignment(distance, pools):
    """Hungarian matching. Finite edges cross pools. Save duals for an independent optimum check."""
    n = len(pools)
    cost = [[abs(d-distance[i][i]) if pools[i]!=pools[j] else math.inf
             for j,d in enumerate(row)] for i,row in enumerate(distance)]
    u, v, owner, prev = [[0]*(n+1) for _ in range(4)]
    for i in range(1,n+1):
        owner[0], col = i, 0
        slack = [math.inf]*(n+1)
        used = set()
        while owner[col]:
            used.add(col)
            row = owner[col]
            delta = math.inf
            for j in range(1,n+1):
                if j in used:
                    continue
                diff = cost[row-1][j-1]-u[row]-v[j]
                if diff < slack[j]:
                    slack[j], prev[j] = diff, col
                if slack[j] < delta:
                    delta, nxt = slack[j], j
            require(math.isfinite(delta), "infeasible cross-pool matching")
            for j in range(n+1):
                if j in used:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            col = nxt
        while col:
            owner[col] = owner[prev[col]]
            col = prev[col]
    perm = [owner[1:].index(i) for i in range(1,n+1)]
    return perm,u[1:],v[1:]


def control(x, y, direction):
    """Match projection onto x and norm of the orthogonal component of y."""
    unit = x/x.norm(dim=1,keepdim=True)
    radial = (unit*y).sum(1,keepdim=True)*unit
    tangent = direction-(direction*unit).sum(1,keepdim=True)*unit
    length = tangent.norm(dim=1,keepdim=True)
    require((length>1e-10).all(), "degenerate control direction")
    return radial+(y-radial).norm(dim=1,keepdim=True)*(tangent/length)


def interventions(ref, qry, cells):
    require(ref.shape==qry.shape and len(ref)==576 and ref.dtype==qry.dtype==torch.bfloat16
            and cells.tolist()==sorted(set(cells.tolist())) and len(cells)==24
            and 0<=int(cells.min()) and int(cells.max())<576, "invalid visual rows")
    r, q = ref[cells], qry[cells]
    pools = (cells//72)*8+cells%24//3
    changed = pools.unique(sorted=True)
    dist = (r.float()[:,None]-q.float()[None]).norm(dim=2).tolist()
    perm,u,v = assignment(dist,pools.tolist())
    groups = (changed[:,None]==pools[None,:]).float()

    def pooled(rows):
        z = ref.clone()
        z[cells] = rows
        return pool_reference(z,(24,24),8,8)[0]

    base, anchors = pool_reference(ref,(24,24),8,8)
    result = dict(base=base,self=pooled(q),cross=pooled(q[perm]))
    x, y = base[changed].float(), result["self"][changed].float()
    # The source directions are computed before any intermediate BF16 rounding.
    normal = r[perm].float()-r.float()
    rotated = q[perm].float()-r[perm].float()
    directions = []
    for arm,raw in (("normal",normal),("rotated",rotated)):
        d = (groups[:,:,None]*raw[None]).sum(1)/9
        ideal = control(x,y,d)
        directions.extend((d,ideal))
        z = base.clone()
        z[changed] = ideal.to(base.dtype)
        result[arm] = z
    # Small per-pool Gram matrices retain dose, angular and control checks
    # without storing complete visual embeddings. Order: five arms, dN, yN*, dR, yR*.
    vectors = torch.stack([a[changed].float() for a in result.values()]+directions,dim=1).double()
    gram = vectors@vectors.transpose(1,2)
    proof = dict(perm=perm,u=u,v=v,dist=dist,pools=pools.tolist(),changed=changed.tolist(),gram=gram.tolist(),
                 support_cells=tensor_digest(r), query_cells=tensor_digest(q))
    for name,z in result.items():
        actual = (z!=base).any(1).nonzero().flatten().tolist()
        require(actual==([] if name=="base" else proof["changed"]) and torch.isfinite(z).all(), "inert or invalid "+name)
    require(len({tensor_digest(z) for z in result.values()})==len(ARMS),"identical reference arms")
    return result, anchors, proof


def check_parent(model, old, sel):
    parent = old["selection"]
    for k in ("query_cells","ref_anchors","support","support_view_id","source","source_hash",
              "template_sha256","pos_sha256"):
        require(parent[k]==sel[k],"parent mismatch "+k)
    if model=="ad":
        require(parent["raw_hashes"]==sel["row_hashes"][::2] and parent["comparison"]=="off"
                and all(sel[k]==parent[k] for k in ("embeds_sha256","query_pixels","ref_pixels")), "AD base")
    else:
        require(parent["row_hashes"]==sel["row_hashes"],"Qwen base")


@torch.no_grad()
def run(args):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    root,src,model = run_dir(),args.source.resolve(strict=True),args.model
    require(root.parents[1]==src.parent/"work" and args.pairs.resolve()==root/"pairs.json","shard path")
    sample = Sample(src)
    pairs = selected(sample,args.pairs)
    questions = {q["question_id"]:q for p in pairs for q in sample.by_pair[p["pair_id"]] if q["kind"]=="type"}
    require(len(questions)==2*len(pairs),"type coverage")
    original = originals(sample,model,questions)
    meta = metadata(sample,args.pairs,model)
    path = root/"provenance/counterpart.json"
    require(not path.exists() or read(path)==meta,"changed shard")
    write_json(path,meta)
    fp = digest(path)
    expected = {(a,"base",qid) for qid in questions for a in ARMS}
    store = Store(root/"answers/counterpart.jsonl")
    for row in store.all():
        require(row["status"]=="passed" and row["fingerprint"]==fp and tuple(row["key"]) in expected,"foreign answer")
    ledger = Ledger("inc-counterpart",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(pairs),previous=len(store.keys)):
        ad = model=="ad"
        host = ADHost() if ad else QwenHost()
        for i,p in enumerate(pairs):
            rid = p["support"]["R1"]
            pixels = load(sample.support_image(rid),host.device)
            if not ad:
                features = host.features(*pixels)
                ledger.add(ref_vision=1)
            for _,item in sample.sides(p):
                q, = [a for a in sample.questions_of(item["view_id"]) if a["kind"]=="type"]
                qid = q["question_id"]
                old,locator = original[qid]
                scores,info = l6.read_cache(sample,rid,item)
                info["ref_pixels"] = tensor_digest(pixels[0])
                if ad:
                    query = load(sample.data/item["image"],host.device)[0]
                    require(tensor_digest(query)==info["query_pixels"],"pixel mismatch")
                    both = host.pair(pixels[0],query,taps=())
                    r,t = both["ref"]["z"],both["qry"]["z"]
                    ids = host.ids(q["body"])
                    pos = host.lm.positions(ids,host.grid(2))
                    ledger.add(paired_tower=1,cache_hits=1)
                else:
                    # Read only the file whose bytes were hash-pinned by the R1 parent.
                    cache = torch.load(info["source"],weights_only=True,map_location="cpu")
                    r,t = features["z"],cache["z"].to(host.device)
                    require(cache["ref_z"]==tensor_digest(r),"changed support")
                    ids = host.lm.ids_for(host.lm.template(q["body"]),[576,576])
                    pos = host.lm.positions(ids,grid(host.device))
                    ledger.add(cache_hits=1)
                cells = torch.tensor(sorted(topk_stable(scores,24)),device=r.device)
                rows,anchors,proof = interventions(r,t,cells)
                for arm in ARMS:
                    key = (arm,"base",qid)
                    if store.has(*key):
                        continue
                    inp = (rows[arm],anchors,t[cells],cells,dict(query_cells=cells.tolist(),ref_anchors=anchors.tolist()))
                    packed,sel = l6.packed_input(host,q,ids,pos,inp,info)
                    sel.update(row_hashes=native.identity(inp))
                    if arm=="base":
                        check_parent(model,old,sel)
                        sel["geometry"] = proof
                    replay = arm=="base" and i==0
                    if arm!="base" or replay:
                        record = answer_record(host.lm,packed,q,sel,"base","R1")
                        require(record["answer"]["decode_ok"],"decode positions")
                        if replay:
                            require(native.same(record,old) and json.loads(json.dumps(record["answer"]))==old["answer"],
                                    "parent replay differs")
                        ledger.add(generations=1,generated_tokens=record["answer"]["steps"],replays=int(replay))
                    else:
                        record = {k:v for k,v in old.items() if k not in ("key","status","reused_from")}
                        record.update(selection=sel,reused_from=old["arm"],seconds=0.)
                        ledger.add(reused=1)
                    store.put(key,dict(record,arm=arm,test="inc-counterpart",model=model,fingerprint=fp,
                                       parent=locator,replay=replay))
                    ledger.add(records=1)
            progress(f"{model} {i+1}/{len(pairs)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==expected,"incomplete shard")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--pairs",type=Path,required=True)
    parser.add_argument("--model",choices=PARENTS,required=True)
    run(parser.parse_args())
