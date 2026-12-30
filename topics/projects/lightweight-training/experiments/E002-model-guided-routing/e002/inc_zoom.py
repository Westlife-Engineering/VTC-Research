"""Z1. Re-encode a fixed Qwen H24 window at three pixel arrangements.

The original SS positions, support rows, menus and untouched query rows
remain fixed. Reduce the four merger rows on CPU in FP64 in both the
worker and the offline audit. The roll takes its angle from the delivered
BF16 pixel row, and its tangent from the next such change in raster order.
"""
import json

import torch

from . import inc_label_grid as j8, inc_word_read as h3
from .cohort import Sample, view_key
from .config import EXP, digest, load_pilot, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_camera_inputs import token
from .inc_label_inputs import MENUS, inputs, read, require
from .inc_native import identity
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

ZOOMS = ("pixel", "patch", "tile")
ARMS = ("SS", *ZOOMS, "roll")
FILES = h3.FILES + ["e002/inc_zoom.py"]
OUTPUT = ("input","answer","scores","margin")
EPS = 1e-12


def metadata(sample, split, proof):
    return dict(schema="e002/zoom-v1",source=str(sample.run),manifest=sample.manifest_sha256,
                pairs_sha=digest(split),model="qwen",route="SS",arms=list(ARMS),menus=list(MENUS),
                kind="type",support="R1",depth=32,selection=proof,parent=h3.AUDIT,
                ref_rows=64,query_rows=24,window=12,peak_offset=6,patch=14,grid=[1,48,48],
                reduction="CPU FP64, mean four then restore norm, BF16",
                roll="next BF16 pixel tangent in raster order, local BF16 pixel angle",
                revisions=load_pilot()["revisions"],files={n:digest(EXP/n) for n in FILES})


def window(a):
    order = sorted(range(576),key=lambda i:(-a["dev"][i],i))[:24]
    cells = a["cells"]
    require(len(a["dev"])==576 and a["order"]==order and cells==sorted(order),"J7 H24 ranking")
    top,left = [max(0,min(12,k-6)) for k in divmod(order[0],24)]
    inside = [c for c in cells if top<=c//24<top+12 and left<=c%24<left+12]
    return dict(peak=order[0],top=top,left=left,cells=cells,inside=inside,
                indices=[cells.index(c) for c in inside])


def unpack(px):
    """Processor order is merger y,x, patch y,x, channel, time, y,x."""
    require(px.shape==(2304,1176) and px.dtype==torch.bfloat16 and px.device.type=="cpu"
            and torch.isfinite(px).all(),"bad packed image")
    patches = px.reshape(24,24,2,2,3,2,14,14)
    require(torch.equal(patches[...,0,:,:],patches[...,1,:,:]),"expected repeated still frame")
    return patches[...,0,:,:].permute(4,0,2,5,1,3,6).reshape(3,672,672)


def pack(img):
    require(img.shape==(3,672,672) and img.dtype==torch.bfloat16,"bad pixel grid")
    patches = img.reshape(3,24,2,14,24,2,14).permute(1,4,2,5,0,3,6)
    return patches.unsqueeze(5).expand(-1,-1,-1,-1,-1,2,-1,-1).reshape(2304,1176)


def rearrange(px, win):
    img = unpack(px)
    require(torch.equal(pack(img),px),"nonidentity repacking")
    y,x = 28*win["top"],28*win["left"]
    crop = img[:,y:y+336,x:x+336]
    patches = crop.reshape(3,24,14,24,14)
    return dict(pixel=pack(crop.repeat_interleave(2,1).repeat_interleave(2,2)),
                patch=pack(patches.repeat_interleave(2,1).repeat_interleave(2,3).reshape(3,672,672)),
                tile=pack(crop.repeat(1,2,2)))


def groups(win, arm):
    """Indices into the transformed merger, in local raster copy order."""
    require(arm in ZOOMS,"unknown zoom")
    result = []
    for c in win["inside"]:
        y,x = c//24-win["top"],c%24-win["left"]
        base = 24*y+x
        start,step = (base,12) if arm=="tile" else (2*base,1)
        result.append([start+step*d for d in (0,1,24,25)])
    return result


def norm(x):
    return torch.linalg.vector_norm(x,dim=-1,keepdim=True)


def unit(x):
    n = norm(x)
    require(torch.isfinite(n).all() and (n>EPS).all(),"undefined merger direction")
    return x/n


def angle(u,v):
    return 2*torch.atan2(norm(v-u),norm(v+u))


def tangent(u,v):
    return v-(u*v).sum(-1,keepdim=True)*u


def rotated(u, pixel):
    """Return unit vectors, target angles, projection norms and failure flags.

    A singleton explicitly reuses pixel. An undefined donor tangent or
    projection also leaves pixel in place, with a recorded failed match.
    """
    theta = angle(u,pixel)
    t = tangent(u,pixel).roll(-1,0)
    t = t/norm(t).clamp_min(EPS)
    d = tangent(u,t)
    proj = norm(d)
    failed = (proj<=EPS) | (norm(t)<1-EPS) | (len(u)==1)
    candidate = u*theta.cos() + d/proj.clamp_min(EPS)*theta.sin()
    return torch.where(failed,pixel,candidate),theta,proj,failed


def rebuild(original, win, raw):
    """Produce 24 actual BF16 query rows per arm and per-cell diagnostics."""
    require(original.device.type=="cpu" and original.dtype==torch.bfloat16 and original.ndim==2
            and len(original)==24 and torch.isfinite(original).all() and set(raw)==set(ZOOMS),
            "invalid SS query or missing arm")
    indices,inside = win["indices"],win["inside"]
    x = original[indices].double()
    u,n = unit(x),norm(x)
    routes = {"SS":original}
    dose = {}
    for arm in ARMS:
        donor = inside
        projection = failed = None
        if arm=="SS":
            row = x
            goal = torch.zeros_like(n)
        elif arm in ZOOMS:
            z = raw[arm]
            require(z.shape==(len(x),4,x.shape[-1]) and z.dtype==torch.bfloat16
                    and z.device.type=="cpu","invalid four-row groups")
            direction = unit(z.double().mean(1))
            goal = angle(u,direction)
            row = direction*n
        else:
            donor = inside[1:]+inside[:1]
            pixel = routes["pixel"][indices]
            direction,goal,projection,failed = rotated(u,unit(pixel.double()))
            row = torch.where(failed,pixel.double(),direction*n)
        out = row.bfloat16()
        v = unit(out.double())
        theta = angle(u,v)
        error = (norm(out.double())/n-1).abs()
        diff = (out!=original[indices]).sum(1)
        if arm!="SS":
            routes[arm] = original.clone()
            routes[arm][indices] = out
        dose[arm] = [dict(cell=c,donor=donor[i],angle=float(theta[i]),target_angle=float(goal[i]),
                          angle_error=float(abs(theta[i]-goal[i])),norm_error=float(error[i]),
                          changed=int(diff[i]>0),changed_values=int(diff[i]),
                          projection_norm=None if projection is None else float(projection[i]),
                          failed=int(failed is not None and failed[i])) for i,c in enumerate(inside)]
    return routes,dose


def encode(host, px, thw, win):
    transformed = rearrange(px,win)
    raw,trace = {},{}
    for arm in ZOOMS:
        feed = transformed[arm].to(host.device)
        z = host.features(feed,thw,taps=())["z"]
        ids = groups(win,arm)
        raw[arm] = z[torch.tensor(ids,device=z.device)].cpu()
        trace[arm] = dict(pixels=tensor_digest(feed),z=tensor_digest(z),groups=ids,
                          shape=list(z.shape),pixel_shape=list(feed.shape),rows=tensor_digest(raw[arm]))
    return raw,trace


def save_rows(folder, qid, fp, win, raw, trace, routes, dose):
    path = folder/"evidence"/(view_key(qid)+".pt")
    path.parent.mkdir(exist_ok=True)
    require(path.resolve()==path,"redirected evidence")
    info = dict(question_id=qid,fingerprint=fp,window=win,trace=trace,dose=dose,
                routed={a:tensor_digest(v) for a,v in routes.items()})
    if path.exists():
        old = torch.load(path,map_location="cpu",weights_only=True)
        require(old["info"]==info and all(torch.equal(raw[a],old["raw"][a]) for a in ZOOMS),
                "changed zoom evidence on resume")
    else:
        tmp = path.with_suffix(".tmp")
        torch.save(dict(info=info,raw=raw),tmp)
        tmp.replace(path)
    return dict(path=str(path),sha256=digest(path))


def record(lm, pack, q, key, sel, prev, link, first, alias, ledger):
    arm,m,_ = key
    replay = arm=="SS" and first
    reuse = prev if arm=="SS" and not replay else alias
    if reuse is None:
        rec = answer_record(lm,pack,q,sel,m,"R1")
        require(rec["answer"]["decode_ok"] and rec["input"]==prev["input"],"decode or layout")
        if replay:
            require(all(json.loads(json.dumps(rec[k]))==prev[k] for k in OUTPUT),"SS replay changed")
        ledger.add(generations=1,replays=int(replay),generated_tokens=rec["answer"]["steps"])
    else:
        require(not replay and sel==reuse["selection"],"nonidentical input reuse")
        rec = {k:v for k,v in reuse.items() if k not in ("key","status","fingerprint","evidence","reused_from")}
        rec.update(seconds=0.,reused_from=reuse["key"])
        ledger.add(reused=1)
    rec.update(test="inc-zoom",model="qwen",arm=arm,parent=link,replay=replay,selection=sel)
    return rec


@torch.no_grad()
def run(source,pairs):
    from .qwen import QwenHost
    root,src = run_dir(),source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json","private shard required")
    sample = Sample(src)
    batch = selected(sample,pairs)
    donors,qs,coords,proof = inputs(sample)
    old = h3.originals(sample,qs,proof)
    meta = metadata(sample,pairs,proof)
    path = root/"provenance/zoom.json"
    if not path.exists():
        write_json(path,meta)
    require(meta==read(path),"resume provenance")
    fp = digest(path)
    store = Store(root/"answers/zoom.jsonl")
    expected = [(a,m,item["view_id"]+"::type") for p in batch for _,item in sample.sides(p)
                for m in MENUS for a in ARMS]
    existing = {}
    for i,r in enumerate(store.all()):
        require(i<len(expected) and r["status"]=="passed" and r["fingerprint"]==fp
                and tuple(r["key"])==expected[i],"stale zoom row or order")
        existing[expected[i]] = r
    ledger = Ledger("inc-zoom",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(existing)):
        host = QwenHost()
        lm = host.lm
        for i,p in enumerate(batch):
            rid = p["support"]["R1"]
            ref = load(sample.support_image(rid),host.device)
            ref_z = host.features(*ref,taps=())["z"]
            ledger.add(ref_vision=1)
            for _,item in sample.sides(p):
                view = item["view_id"]
                qid = view+"::type"
                data = coords[view+"::binary"]
                a = data["choices"]["a"]
                win = window(a)
                px,thw = load(sample.data/item["image"])
                thw = thw.to(host.device)
                qry_z = host.features(px.to(host.device),thw,taps=())["z"]
                require(a["donor"]==rid and data["query_pixels"]==tensor_digest(px)
                        and data["query_z"]==tensor_digest(qry_z),"J7 input mismatch")
                ss = j8.routes(ref_z,qry_z,a["cells"])["SS"]
                common = dict(support_view_id=rid,support="R1",ref_pixels=tensor_digest(ref[0]),
                              query_pixels=data["query_pixels"],comparison="absent",selector_sha=token(data),
                              menu_pair_id=donors[p["pair_id"]])
                raw,trace = encode(host,px,thw,win)
                routes,dose = rebuild(ss[2].cpu(),win,raw)
                evidence = save_rows(root,qid,fp,win,raw,trace,routes,dose)
                ledger.add(query_vision=1,zoom_vision=len(ZOOMS))
                for m,q in qs[qid].items():
                    prev,link = old[m,qid]
                    ids = lm.ids_for(lm.template(q["body"]),[576,576])
                    pos = lm.positions(ids,grid(host.device))
                    seen = {}
                    for arm in ARMS:
                        key = arm,m,qid
                        inp = (*ss[:2],routes[arm].to(host.device),*ss[3:])
                        pack,sel = packed_input(host,q,ids,pos,inp,dict(common,row_hashes=identity(inp)))
                        base = prev["selection"]
                        require(sel==dict(base,row_hashes=[*base["row_hashes"][:2],sel["row_hashes"][2],
                                                           base["row_hashes"][3]],embeds_sha256=sel["embeds_sha256"])
                                and (arm!="SS" or sel==base),"changed J8 layout or support")
                        sha = sel["row_hashes"][2]
                        alias = seen.get(sha)
                        if key in existing:
                            row = existing[key]
                            require(row["selection"]==sel and row["evidence"]==evidence and row["parent"]==link,
                                    "changed resumed inputs")
                        else:
                            r = record(lm,pack,q,key,sel,prev,link,i==0,alias,ledger)
                            store.put(key,dict(r,evidence=evidence,fingerprint=fp))
                            row = dict(r,key=list(key))
                            ledger.add(records=1)
                        seen.setdefault(sha,row)
            progress(f"zoom {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==set(expected),"incomplete Z1 shard")
        ledger.notes(answers_sha=digest(store.path),expected=len(expected),j8=h3.AUDIT)


if __name__=="__main__":
    run(**h3.arguments())
