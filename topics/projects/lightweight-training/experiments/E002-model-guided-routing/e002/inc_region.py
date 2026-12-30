"""K8. Probe type evidence inside vs outside the fixed four-vote quadrant.

All coordinates and rank pairs are selected once on V, including for N.
Bits I/O/U select the item's own merger rows (1) or a normal donor (0).
The label on each record describes the indexing question, never a hybrid.
"""
from itertools import combinations, product
import json

import torch

from . import inc_text_source as k7, inc_type_focus as h2
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_camera_inputs import token
from .inc_label_inputs import MENUS, inputs, read, require
from .inc_native import identity
from .inc_relay import selected
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

ARMS = ("100", "010", "101", "011")
DIRECTIONS = ("next", "prev")
ROLES = ("visible", "normal")
FILES = sorted(set(k7.FILES + h2.FILES + ["e002/inc_region.py"]))


def partition(a, votes):
    """Rank indices are zero based. Prefer the earliest ranks on equal residuals."""
    order = a["order"]
    require(len(order)==24 and sorted(order)==a["cells"] and len(set(order))==24
            and order==sorted(range(576), key=lambda j:(-a["dev"][j],j))[:24], "wrong H24 order")
    vote = h2.plurality(votes)
    positive, negative = [], []
    for i in range(0,24,2):
        left,right = (h2.quadrant(c)==vote for c in order[i:i+2])
        if left!=right:
            (positive if left else negative).append((i,i+1) if left else (i+1,i))
    half = min(len(positive),len(negative))
    def residual(pairs):
        return sum(a["dev"][order[i]]-a["dev"][order[j]] for i,j in pairs)
    choices = (x+y for x,y in product(combinations(positive,half),combinations(negative,half)))
    pairs = min(choices,key=lambda z:abs(residual(z)))
    inside,outside = (sorted(order[p[k]] for p in pairs) for k in (0,1))
    remain = sorted(set(order)-set(inside)-set(outside))
    require(len(inside)==len(outside)==2*half and sum(i-j for i,j in pairs)==0 and remain,
            "unbalanced ranks or empty context")
    return dict(vote=vote,votes=votes,ranks=[list(p) for p in pairs],count=len(pairs),
                groups=[inside,outside,remain],gap=residual(pairs)/max(1,len(pairs)))


def design(sample, coords):
    votes = h2.proposals(sample,"R1")
    plans = {}
    for p in sample.pairs:
        vid = p["visible"]["view_id"]
        a = coords[vid+"::binary"]["choices"]["a"]
        require(a["donor"]==p["support"]["R1"], "wrong support")
        plans[p["pair_id"]] = partition(a,votes[vid])
    require(len(plans)==360 and sum(z["count"]>0 for z in plans.values())==317
            and sum(z["count"] for z in plans.values())==1202, "X planning count")
    return plans


def metadata(sample,split,model,proof,plans):
    m = k7.metadata(sample,split,model,proof)
    m.update(schema="e002/region-v1",arms=list(ARMS),directions=list(DIRECTIONS),
             files={n:digest(EXP/n) for n in FILES},geometry={n:h2.LOCKS[n] for n in ("direct","g7direct1")},
             plans=token(plans),zero="next/previous normal within product-camera",
             one="visible or paired normal, both at visible coordinates",
             groups=["vote in", "vote out", "remaining"],anchors="first eligible visible in shard")
    return m


def keys(p,anchor):
    for m in MENUS:
        for role in ROLES:
            qid = p[role]["view_id"]+"::type"
            for direction in DIRECTIONS:
                if anchor and role=="visible":
                    if direction=="next":
                        yield direction,"111",m,qid
                    yield direction,"000",m,qid
                for arm in ARMS:
                    yield direction,arm,m,qid


def rows(cells,plan):
    slots = [[cells.index(c) for c in group] for group in plan["groups"]]
    require(all(slots) and sorted(sum(slots,[]))==list(range(24)), "partition not exhaustive")
    return slots


def dose(x,y,slots):
    """Per-group angle, Euclidean distance, and absolute difference of norms."""
    x,y = x.float(),y.float()
    nx,ny = x.norm(dim=1),y.norm(dim=1)
    require((nx>0).all() and (ny>0).all() and (x!=y).any(dim=1).all(), "identical or zero row")
    angle = ((x*y).sum(1)/(nx*ny)).clamp(-1,1).acos()
    z = torch.stack((angle,(x-y).norm(dim=1),(nx-ny).abs()),dim=1)
    return [z[k].mean(0).tolist() for k in slots]


def mix(x,y,slots,arm):
    require(arm in (*ARMS,"000","111"), "unknown region arm")
    out = y.clone()
    for ids,bit in zip(slots,arm,strict=True):
        if bit=="1":
            out[ids] = x[ids]
    changed = sorted(j for ids,bit in zip(slots,arm) if bit=="1" for j in ids)
    require((out!=y).any(dim=1).nonzero().flatten().tolist()==changed and
            (out==x).all(dim=1).nonzero().flatten().tolist()==changed, "source rows")
    return out


def sources(host,model,sample,p,donors,old,ledger,cells,slots):
    ref = load(sample.support_image(p["support"]["R1"]),host.device)
    ref_z = None
    if model=="qwen":
        ref_z = host.features(*ref,taps=())["z"]
        ledger.add(ref_vision=1)
    images = {role:p[role] for role in ROLES}
    images.update({d:donors[d]["normal"] for d in DIRECTIONS})
    require(len({i["group_id"] for i in images.values()})==4,"aliased donor")
    values,proof = {},{}
    for name,s in images.items():
        item = sample.items[s["view_id"]]
        r,z,e = k7.visual(host,model,sample,ref,ref_z,item,old,ledger)
        if ref_z is None:
            ref_z = r
        require(torch.equal(r,ref_z), "normal reference changed")
        inp = k7.j8.routes(r,z,cells)["SS"]
        values[name] = inp[2]
        require(torch.equal(z[cells],inp[2]), "source coordinates")
        proof[name] = dict(view_id=e["view_id"],raster=e["raster"],pixels=e["pixels"],
                           selected=tensor_digest(inp[2]),groups=[tensor_digest(inp[2][j]) for j in slots])
    return inp,values,proof


def process(host,model,sample,p,plan,donors,old,ledger,store,fp,qs,coords,anchor):
    v = p["visible"]["view_id"]
    data = coords[v+"::binary"]
    cells = data["choices"]["a"]["cells"]
    slots = rows(cells,plan)
    inp,values,proof = sources(host,model,sample,p,donors,old,ledger,cells,slots)
    doses = {(role,d):dose(values[role],values[d],slots) for role,d in product(ROLES,DIRECTIONS)}
    lm = host.lm
    for key in keys(p,anchor):
        if store.has(*key):
            continue
        d,arm,m,qid = key
        q = qs[qid][m]
        role = q["role"]
        orig,link = old["SS",m,v+"::type"]
        s = orig["selection"]
        require(q["body"]==qs[v+"::type"][m]["body"] and s["selector_sha"]==token(data)
                and s["row_hashes"][2]==proof["visible"]["selected"], "base input")
        z = mix(values[role],values[d],slots,arm)
        ids = host.ids(q["body"]) if model=="ad" else lm.ids_for(lm.template(q["body"]),[576,576])
        pos = lm.positions(ids,host.grid(2) if model=="ad" else k7.grid(host.device))
        source = (*inp[:2],z,*inp[3:])
        info = {k:s[k] for k in ("support_view_id","support","ref_pixels","comparison","selector_sha","menu_pair_id")}
        info.update(row_hashes=identity(source),query_pixels=proof[d if arm=="000" else role]["pixels"])
        pack,sel = packed_input(host,q,ids,pos,source,info)
        require(torch.equal(pack.embeds[0,pack.query_rows],z) and
                sel==dict(s,row_hashes=[*s["row_hashes"][:2],tensor_digest(z),s["row_hashes"][3]],
                          query_pixels=info["query_pixels"],embeds_sha256=sel["embeds_sha256"]),
                "SS layout or packed rows")
        rec = k7.measure(lm,pack,q,sel,m,ledger)
        require(rec["input"]==orig["input"], "SS metadata")
        if arm=="111":
            require(sel==s and k7.response(rec)==k7.response(orig), "J8 mismatch")
        evidence = dict(plan=token(plan),own=proof[role],donor=proof[d],dose=doses[role,d],
                        groups=[tensor_digest(z[j]) for j in slots])
        rec.update(test="inc-region",model=model,arm=arm,direction=d,parent=link,
                   source=evidence,fingerprint=fp,replay=arm not in ARMS)
        store.put(key,rec)
        ledger.add(records=1,replays=int(rec["replay"]))


@torch.no_grad()
def run(source,pairs,model):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    root,src = run_dir(),source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json", "private shard")
    sample = Sample(src)
    menus,qs,coords,proof = inputs(sample)
    plans = design(sample,coords)
    batch = [p for p in selected(sample,pairs) if plans[p["pair_id"]]["count"]]
    require(batch, "empty eligible shard")
    old = k7.originals(sample,model,qs,proof)
    successor = k7.successors(sample.pairs)
    predecessor = {successor[p["pair_id"]]["pair_id"]:p for p in sample.pairs}
    meta = metadata(sample,pairs,model,proof,plans)
    path = root/"provenance/region.json"
    if not path.exists():
        write_json(path,meta)
    require(meta==read(path), "resume provenance")
    fp = digest(path)
    store = Store(root/"answers/region.jsonl")
    expected = [key for i,p in enumerate(batch) for key in keys(p,i==0)]
    for i,r in enumerate(store.all()):
        require(r["status"]=="passed" and r["fingerprint"]==fp and tuple(r["key"])==expected[i],
                "stale record or order")
    ledger = Ledger("inc-region",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(store.keys)):
        host = ADHost() if model=="ad" else QwenHost()
        require(host.lm.n_layers==28,"decoder depth")
        for i,p in enumerate(batch):
            pid = p["pair_id"]
            donors = dict(next=successor[pid],prev=predecessor[pid])
            process(host,model,sample,p,plans[pid],donors,old,ledger,store,fp,qs,coords,i==0)
            progress(f"{model} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==set(expected), "incomplete shard")
        ledger.notes(answers_sha=digest(store.path),expected=len(expected),parent=k7.AUDIT)


if __name__=="__main__":
    run(**k7.j8.arguments())
