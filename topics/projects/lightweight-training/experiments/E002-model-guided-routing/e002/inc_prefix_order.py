"""K6/O2. Reorder all J8 SS query rows without altering their physical M-RoPE.

Each orientation is an independent inference. Half 0 was fixed by K3's pixel
hash. The two orientations balance row-by-slot and directed precedence, not
slot-dependent pair interactions, distances, or nonlinear prefix exposure.
"""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import torch

from . import inc_group as k3
from .cohort import Sample, read_lines
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_camera_inputs import token
from .inc_group import MENUS, MODELS, j8, k1
from .inc_label_inputs import body_hash, inputs, read, require
from .inc_native import identity
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, now, progress, stage, tensor_digest, write_json

PARTITION = "05541cd42837e3a23bc3fe29f5f25842966e85a36759c092c2024257b5d7e6df"
GROUP = "1c9cc3a66f92644ad78101e262dabd85a0dede81e3ed09dbd9ab0574403668fd"
SCHEMES = ("near", "hash", "far")
ARMS = ("SS", "reverse") + tuple(s+i for s in SCHEMES for i in "01")
FILES = k3.FILES + ["e002/inc_prefix_order.py"]


def orders(ranked, halves):
    """Use rank pairs as mirrored slot pairs, independent of the assignment."""
    require(len(ranked)==len(set(ranked))==24 and all(type(x) is int and 0<=x<576 for x in ranked),
            "H24 order")
    cells = sorted(ranked)
    result = dict(SS=cells, reverse=cells[::-1])
    for name in SCHEMES:
        left, right = halves[name+"0"], halves[name+"1"]
        require(len(left)==len(right)==12 and sorted(left+right)==cells, "K3 complementary halves")
        a,b = [],[]
        for x,y in zip(ranked[::2],ranked[1::2]):
            require((x in left)!=(y in left), "K3 rank pair")
            a.append(x if x in left else y)
            b.append(y if x in left else x)
        result[name+"0"] = a+b[::-1]
        result[name+"1"] = b+a[::-1]
    return result


def verify_orders(routes, ranked, halves):
    require(tuple(routes)==ARMS and routes["SS"]==sorted(ranked)
            and routes["reverse"]==routes["SS"][::-1], "raster")
    for name in SCHEMES:
        f,r = routes[name+"0"], routes[name+"1"]
        require(sorted(f)==sorted(ranked) and f[::-1]==r and all(
                sorted(seq[:12])==halves[name+i] and
                [ranked.index(x)//2 for x in seq]==list(range(12))+list(range(11,-1,-1))
                for seq,i in ((f,"0"),(r,"1"))), "order, ranks or orientation")
        for x in ranked:
            j = ranked.index(x)//2
            require(sorted((f.index(x),r.index(x)))==[j,23-j], "row by slot")
        precedence = Counter((x,y) for seq in (f,r) for j,x in enumerate(seq) for y in seq[j+1:])
        require(len(precedence)==24*23 and set(precedence.values())=={1}, "directed precedence")


def assignments(sample, coords, proof):
    """Read only routes from the accepted K3 design and its independent CPU check."""
    summary = sample.run.parent/"summary"
    def rows(folder,sha):
        path = summary/folder/"audit.json"
        require(digest(path)==sha, "changed K3 audit")
        a = read(path)
        raw = path.with_name("routes.jsonl")
        require(a["manifest"]==sample.manifest_sha256 and a["source"]==str(sample.run)
                and a["selection"]==proof and digest(raw)==a["sha"][raw.name], "changed K3 source")
        items = read_lines(raw)
        require(len(items)==len({x["view_id"] for x in items})==720, "duplicate or missing K3 views")
        return items

    tokens = {r["view_id"]:r["token"] for r in rows("group-read",GROUP)}
    out = {}
    for r in rows("partition-design",PARTITION):
        view = r["view_id"]
        z = coords[view+"::binary"]
        a = z["choices"]["a"]
        rank = a["order"]
        require(rank==r["meta"]["h24_order"] and sorted(rank)==a["cells"] and r["cache"]==a["cache"]
                and r["support_view_id"]==a["donor"] and r["query_pixels"]==z["query_pixels"]
                and r["query_z"]==z["query_z"] and r["token"]==tokens[view]
                ==token(dict(routes=r["routes"],meta=r["meta"])), "K3 grouping identity")
        routes = orders(rank,r["routes"])
        verify_orders(routes,rank,r["routes"])
        out[view] = dict(routes=routes,partition=tokens[view])
    require(out.keys()==sample.items.keys(), "K6 view set")
    return out


def matched(routes, touched, other):
    """+1 unchanged orientation, -1 exchanged orientations, 0 unmatched.

    A match requires exact physical identities at every touched slot.
    Zero overlap with the annotation has its own stratum, never a match.
    """
    if not touched:
        return 0
    def signature(arm):
        return tuple(x if x in touched else None for x in routes[arm])
    for side in (0,1):
        if all(signature("near"+str(i))==signature(other+str(i^side)) for i in (0,1)):
            return 1-2*side
    return 0


def slices(sample, table):
    result = []
    for p in sample.pairs:
        view = p["visible"]["view_id"]
        routes = table[view]["routes"]
        cov = torch.tensor(sample.items[view]["coverage"],dtype=torch.float64).flatten()
        require(cov.shape==(576,) and torch.isfinite(cov).all() and cov.min()>=0 and cov.sum()>0,
                "mask coverage")
        hit = {x for x in routes["SS"] if cov[x]>0}
        result.append(dict(pair_id=p["pair_id"],view_id=view,product=p["product"],n_hit=len(hit),
                           **{s:matched(routes,hit,s) for s in ("hash","far")}))
    return result


def files():
    return {k:digest(EXP/k) for k in FILES}


def audit():
    """CPU-only design check. The mask strata are not consumed by inference."""
    start,t = now(),time.monotonic()
    root = run_dir()
    out = root/"summary/prefix-order-design"
    require(out.parent.resolve()==out.parent and not out.exists(), "design exists or path redirected")
    sample = Sample(root/"dataset")
    _,qs,coords,proof = inputs(sample)
    designs = assignments(sample,coords,proof)
    for m in MODELS:
        old = k1.parents(sample,m,qs,proof)
        for view,d in designs.items():
            for menu in MENUS:
                src = old["SS",menu,view+"::type"][0]
                require(src["selection"]["query_cells"]==d["routes"]["SS"]
                        and src["input"]["rows_ref"]==64 and src["input"]["rows_query"]==24,
                        "J8 SS identity")
    strata = slices(sample,designs)
    counts = dict(views=len(designs),pairs=len(strata),no_hit=sum(not z["n_hit"] for z in strata),
                  both=sum(bool(z["far"] and z["hash"]) for z in strata),
                  **{s:dict(Counter(str(z[s]) for z in strata)) for s in ("hash","far")})
    counts["aliases_per_model"] = len(MENUS)*sum(
        len(ARMS)-len({tuple(v) for v in d["routes"].values()}) for d in designs.values())
    require(counts["aliases_per_model"]==112 and counts["no_hit"]==29, "K3 duplicates or touches")
    out.mkdir()
    with (out/"strata.jsonl").open("x") as f:
        for z in strata:
            f.write(json.dumps(z,sort_keys=True)+"\n")
    require(read_lines(out/"strata.jsonl")==strata,"strata readback")
    meta = dict(schema="e002/prefix-order-design-v1",source=str(sample.run),manifest=sample.manifest_sha256,
                selection=proof,j8=k1.AUDIT,group=GROUP,partition=PARTITION,design=token(designs),
                files=files(),counts=counts,arms=list(ARMS),menus=list(MENUS),
                strata=digest(out/"strata.jsonl"),cmd=sys.orig_argv,device="cpu",
                started=start,ended=now(),seconds=time.monotonic()-t)
    write_json(out/"audit.json",meta)
    print(counts,digest(out/"audit.json"),meta["seconds"])


def metadata(sample,split,model,proof,designs):
    common = k1.metadata(sample,split,model,proof)
    path = sample.run.parent/"summary/prefix-order-design/audit.json"
    a = read(path)
    expected = dict(source=str(sample.run),manifest=sample.manifest_sha256,selection=proof,
                    j8=k1.AUDIT,group=GROUP,partition=PARTITION,design=token(designs),
                    files=files(),arms=list(ARMS),menus=list(MENUS))
    require(all(a[k]==v for k,v in expected.items()), "design differs from preflight")
    return dict(expected,**{k:common[k] for k in ("model","pairs_sha","support","comparison","revisions",
                "modeling_sha")},schema="e002/prefix-order-v1",kind="type",ref_rows=64,query_rows=24,
                replay="SS first pair both views and menus",depth=32,preflight=digest(path))


def permute(base, raster, cells, query):
    """Reorder the 24 packed query slots and prove the inverse recovers SS."""
    original = raster["query_cells"]
    require(sorted(cells)==original and len(set(cells))==24 and base.query_rows.numel()==24
            and base.ref_rows.numel()==64, "unexpected roster")
    device = base.embeds.device
    p = torch.tensor([original.index(x) for x in cells],device=device)
    slots = base.query_rows
    take = torch.arange(base.embeds.shape[1],device=device)
    take[slots] = slots.index_select(0,p)
    new = replace(base,embeds=base.embeds.index_select(1,take),pos=base.pos.index_select(2,take),
                  index=[base.index[0],base.index[1].index_select(0,p)])
    inv = take.argsort()
    indices = torch.tensor(cells,device=device)
    qry = new.embeds[0,slots]
    require(torch.equal(qry,query.index_select(0,indices))
            and torch.equal(new.embeds.index_select(1,inv),base.embeds)
            and torch.equal(new.pos.index_select(2,inv),base.pos)
            and torch.equal(new.index[1][p.argsort()],base.index[1])
            and (new.index[1]-indices).unique().numel()==1, "inverse or physical row mismatch")
    rows = raster["row_hashes"][:2]+[tensor_digest(qry),tensor_digest(indices)]
    sel = dict(raster,query_cells=cells,row_hashes=rows,embeds_sha256=tensor_digest(new.embeds),
               pos_sha256=tensor_digest(new.pos))
    return new,sel


def keys(sample,batch):
    return [(arm,m,item["view_id"]+"::type") for p in batch for _,item in sample.sides(p)
            for m in MENUS for arm in ARMS]


def prior(key,q,sel,old,seen):
    arm,m,qid = key
    if arm=="SS":
        prev,link = k3.full_replay(old[key])
        require(prev["selection"]==sel and prev["body_sha256"]==body_hash(q), "SS changed")
        return prev,link
    return k3.prior(arm,m,q,sel,None,{},seen)


def record(lm,pack,q,sel,key,model,prev,link,replay,ledger):
    arm,m,_ = key
    require(not replay or (arm=="SS" and prev is not None), "replay policy")
    if prev is None or replay:
        r = answer_record(lm,pack,q,sel,m,"R1")
        require(r["answer"]["decode_ok"], "decode positions")
        if replay:
            require(all(json.loads(json.dumps(r[k]))==prev[k] for k in k3.OUTPUT), "SS replay mismatch")
        ledger.add(generations=1,replays=int(replay),generated_tokens=r["answer"]["steps"])
    else:
        r = {k:prev[k] for k in (*k1.IDENTITY,"asked_id","body_sha256","variant","support",*k3.OUTPUT)}
        r.update(selection=sel,reused_from=prev["key"],seconds=0.)
        ledger.add(reused=1)
    return dict(r,test="inc-prefix-order",model=model,arm=arm,replay=replay,parent=link)


@torch.no_grad()
def run(source,pairs,model):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    root,src = run_dir(),source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json","private shard required")
    sample = Sample(src)
    batch = selected(sample,pairs)
    donors,qs,coords,proof = inputs(sample)
    designs = assignments(sample,coords,proof)
    old = k1.parents(sample,model,qs,proof)
    ad = model=="ad"
    meta = metadata(sample,pairs,model,proof,designs)
    path = root/"provenance/prefix-order.json"
    if not path.exists():
        write_json(path,meta)
    require(read(path)==meta, "resume provenance")
    fp = digest(path)
    store = Store(root/"answers/prefix-order.jsonl")
    expected = keys(sample,batch)
    existing = {}
    for i,r in enumerate(store.all()):
        require(i<len(expected) and r["status"]=="passed" and r["fingerprint"]==fp
                and tuple(r["key"])==expected[i], "stale K6 input or order")
        existing[expected[i]] = r
    ledger = Ledger("inc-prefix-order",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(existing)):
        host = ADHost() if ad else QwenHost()
        lm = host.lm
        for i,p in enumerate(batch):
            rid = p["support"]["R1"]
            ref = load(sample.support_image(rid),host.device)
            ref_sha = tensor_digest(ref[0])
            if not ad:
                ref_z = host.features(*ref,taps=())["z"]
                ledger.add(ref_vision=1)
            for _,item in sample.sides(p):
                view = item["view_id"]
                qid = view+"::type"
                data = coords[view+"::binary"]
                d = designs[view]
                px = load(sample.data/item["image"],host.device)
                require(tensor_digest(px[0])==data["query_pixels"] and data["choices"]["a"]["donor"]==rid,
                        "source image changed")
                if ad:
                    feat = host.pair(ref[0],px[0],taps=())
                    ref_z,qry_z = feat["ref"]["z"],feat["qry"]["z"]
                    ledger.add(paired_tower=1)
                else:
                    qry_z = host.features(*px,taps=())["z"]
                    ledger.add(query_vision=1)
                full = [tensor_digest(z) for z in (ref_z,qry_z)]
                require(full==old["DD","base",qid][0]["selection"]["row_hashes"][::2]
                        and (ad or full[1]==data["query_z"]), "full merger mismatch")
                ss = j8.routes(ref_z,qry_z,d["routes"]["SS"])["SS"]
                info = dict(support_view_id=rid,support="R1",ref_pixels=ref_sha,query_pixels=data["query_pixels"],
                            comparison="off" if ad else "absent",selector_sha=token(data),row_hashes=identity(ss),
                            menu_pair_id=donors[p["pair_id"]])
                for m in MENUS:
                    q = qs[qid][m]
                    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
                    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
                    base,raster = packed_input(host,q,ids,pos,ss,info)
                    seen = {}
                    for arm in ARMS:
                        key = arm,m,qid
                        replay = arm=="SS" and i==0
                        cells = d["routes"][arm]
                        pack,sel = (base,raster) if arm=="SS" else permute(base,raster,cells,qry_z)
                        prev,link = prior(key,q,sel,old,seen)
                        if key in existing:
                            row = existing[key]
                            require(row["selection"]==sel and row["parent"]==link and row["replay"]==replay
                                    and row["full_z"]==full and row["partition"]==d["partition"],
                                    "changed resumed inputs")
                        else:
                            r = record(lm,pack,q,sel,key,model,prev,link,replay,ledger)
                            row = dict(r,fingerprint=fp,full_z=full,partition=d["partition"])
                            store.put(key,row)
                            row["key"] = list(key)
                            ledger.add(records=1)
                        seen.setdefault(tuple(cells),row)
            progress(f"{model} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==set(expected), "incomplete K6")
        ledger.notes(answers_sha=digest(store.path),expected=len(expected),j8=k1.AUDIT,design=meta["design"])


if __name__=="__main__":
    if sys.argv[1:]==["--design"]:
        audit()
    else:
        run(**j8.arguments())
