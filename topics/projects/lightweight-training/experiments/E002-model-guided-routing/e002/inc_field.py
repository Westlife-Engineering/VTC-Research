"""S4. What reaches the 24 SS cells from other windows before the LLM?

The two bits control the sources read at global blocks 8/16/24 and 32.
Every global block gets exterior rows from an unperturbed trajectory.
Interior rows stay live. The selected indices are fixed from J7 throughout.
"""
import torch

from . import inc_text_source as k7, vision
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

TAPS = (7, 15, 23, 31)
ARMS = ("11", "10", "01", "00")
ROUTES = (("own", "visible"), ("own", "normal"), ("matched", "normal"))
FILES = k7.FILES + ["e002/vision.py", "e002/inc_field.py"]
N = 2304


def directions(route):
    return ("next", "prev") if route == "own" else ("next",)


def keys(p):
    for route, role in ROUTES:
        for d in directions(route):
            for arm in ARMS:
                for m in MENUS:
                    yield route, d, arm, m, p[role]["view_id"]+"::type"


def metadata(sample, split, model, proof):
    result = k7.metadata(sample, split, model, proof)
    result.update(schema="e002/field-v1", files={n:digest(EXP/n) for n in FILES},
                  layers=list(TAPS), arms=list(ARMS), routes=[list(t) for t in ROUTES],
                  groups=[[7, 15, 23], [31]], exterior="outside 4x4 windows touched by SS cells",
                  zero="unmodified other normal at the same depth, next or previous pair_id",
                  one="unmodified recipient at the same depth",
                  anchors="all 11 vision, first pair own.next.11 both menus and sides replayed")
    return result


def windows(cells):
    require(len(cells)==24 and cells==sorted(set(cells)) and 0<=cells[0]<=cells[-1]<576,
            "expected 24 distinct raster indices")
    return sorted({(c//96)*6+(c%24)//4 for c in cells})


def exterior(cells, order, device):
    """Use the tower's actual permutation. Each merger cell owns four adjacent rows."""
    w = windows(cells)
    query = order[-576:].to(device) - (len(order)-576)
    which = query//96*6+(query%24)//4
    require(torch.equal(which, torch.arange(36,device=device).repeat_interleave(16))
            and torch.equal(query.sort().values, torch.arange(576,device=device)), "window layout")
    outside = (~torch.isin(which, torch.tensor(w,device=device))).repeat_interleave(4)
    require(int(outside.sum())==64*(36-len(w)), "window split")
    return outside


def dose(reference, actual):
    """Mean angle in radians, L2 distance, absolute norm change, and changed rows."""
    x, y = reference.float(), actual.float()
    nx, ny = x.norm(dim=1), y.norm(dim=1)
    require((nx>0).all() and (ny>0).all() and torch.isfinite(nx+ny).all(), "invalid visual rows")
    # atan2 handles tiny changes, including exact equality, without a cosine floor.
    u, v = x/nx[:,None], y/ny[:,None]
    angle = 2*torch.atan2((u-v).norm(dim=1), (u+v).norm(dim=1))
    return dict(angle=float(angle.mean()), l2=float((x-y).norm(dim=1).mean()),
                norm=float((nx-ny).abs().mean()), changed=int((x!=y).any(dim=1).sum()))


def clamp(live, clean, supply, outside, layer, bit):
    """The reference, if present, is the first 2304 rows. Never overwrite a live inner row."""
    require(layer in TAPS and bit in ("0","1") and outside.shape==(N,) and outside.dtype==torch.bool
            and len(live) in (N, 2*N) and live.shape==clean.shape==supply.shape
            and live.dtype==clean.dtype==supply.dtype==torch.bfloat16, "invalid block input")
    require(torch.equal(live[:-N],clean[:-N]) and torch.equal(supply[:-N],clean[:-N]),
            "changed AD support")
    current = live[-N:]
    other = supply[-N:][outside]
    original = clean[-N:]
    out = live.clone()
    out[-N:][outside] = other
    delivered = out[-N:]
    require(torch.equal(out[:-N],live[:-N]) and torch.equal(delivered[~outside],current[~outside])
            and torch.equal(delivered[outside],other), "wrong row source")
    delta = dose(current[outside],other)
    inner = int((current[~outside]!=original[~outside]).any(dim=1).sum())
    diff = int((other!=original[outside]).any(dim=1).sum())
    require((diff==0)==(bit=="1"), "inactive or wrong exterior source")
    return out, dict(layer=layer, bit=bit, rows=len(other), inner_changed=inner, vs_clean=diff,
                     exterior_sha=tensor_digest(other), inner_sha=tensor_digest(current[~outside]), **delta)


def sources(host, model, sample, p, donors, old, coords, ledger):
    """Capture stock BF16 snapshots with J8's single-image or paired-image recipe."""
    ref = load(sample.support_image(p["support"]["R1"]),host.device)
    ad = model=="ad"
    ref_z = None
    if not ad:
        feats = host.features(*ref,taps=(24,))
        ref_z = feats["z"]
        r24 = tensor_digest(feats["h24"])
        ledger.add(ref_vision=1)
    images = dict(visible=p["visible"],normal=p["normal"],
                  next=donors["next"]["normal"],prev=donors["prev"]["normal"])
    require(len({v["group_id"] for v in images.values()})==4, "aliased donor")
    frames = {}
    idx = host.inverse.argsort()
    support = {}
    for name, item in images.items():
        view = item["view_id"]
        px = load(sample.data/sample.items[view]["image"],host.device)
        if ad:
            pair = host.pair(ref[0],px[0],taps=TAPS)
            f = pair["qry"]
            r = pair["ref"]["z"]
            if ref_z is None:
                ref_z = r
                support = {k:pair["ref"][f"h{k}"].index_select(0,idx).reshape(N,-1) for k in TAPS}
            require(torch.equal(r,ref_z), "AD support changed")
            ledger.add(paired_tower=1)
        else:
            f = host.features(*px,taps=(*TAPS,24))
            ledger.add(query_vision=1)
        raster = [tensor_digest(ref_z),tensor_digest(f["z"])]
        row, link = old["DD","base",view+"::type"]
        s, data = row["selection"], coords[view+"::binary"]
        require(s["row_hashes"][::2]==raster and s["query_pixels"]==tensor_digest(px[0])==data["query_pixels"]
                and s["ref_pixels"]==tensor_digest(ref[0]) and data["choices"]["a"]["donor"]==p["support"]["R1"],
                "J8 full raster or J7 pixels changed")
        if not ad:
            require(data["choices"]["a"]["ref_h24"]==r24 and tensor_digest(f["h24"])==data["query_h24"]
                    and raster[1]==data["query_z"], "J7 H24 or merger changed")
        clean, hashes = {}, []
        for k in TAPS:
            query = f[f"h{k}"].index_select(0,idx).reshape(N,-1)
            require(query.shape==(N,1280) and query.dtype==torch.bfloat16, "bad BF16 tap")
            if ad:
                actual = pair["ref"][f"h{k}"].index_select(0,idx).reshape(N,-1)
                require(torch.equal(actual,support[k]), "AD reference tap changed")
            hashes.append(tensor_digest(query))
            clean[k] = torch.cat([support[k],query]) if ad else query
        proof = dict(view_id=view,pixels=s["query_pixels"],raster=raster,parent=link,taps=hashes)
        frames[name] = dict(clean=clean,z=f["z"],proof=proof)
        if name=="visible":
            # Only geometry is reused across inputs. The real clean taps come from the stock calls.
            feed = torch.cat([ref[0],px[0]]) if ad else px[0]
            _,pos,cu,local,order = vision.prefix(host.vi,feed,host.grid(2) if ad else px[1])
            n = 2 if ad else 1
            expect = torch.cat([idx+j*576 for j in range(n)])
            require(torch.equal(expect,order.to(idx.device)) and cu.tolist()==list(range(0,n*N+1,N))
                    and local.tolist()==list(range(0,n*N+1,64)), "stock position or segmentation changed")
            geometry = cu,local,pos,order
            ledger.add(geometry_prefix=1)
    return ref_z, frames, geometry


def replay(vi, geometry, own, frames, cells, route, ref_z, ad, ledger):
    """Share identical early prefixes and the entire 11 replay between the two donors."""
    cu, local, pos, order = geometry
    args = cu,local,pos
    clean = own["clean"]
    outside = exterior(cells,order,own["z"].device)
    source = own["z"][cells]
    base = tensor_digest(source)
    results, prefix = {}, {}
    for d in directions(route):
        donor = frames[d]["clean"]
        for arm in ARMS:
            if d=="prev" and arm=="11":
                results[d,arm] = results["next",arm]
                continue
            early, late = arm
            source_key = "self" if early=="1" else d
            if source_key not in prefix:
                # A donor change can affect this prefix only when the early bit is zero.
                h = clean[7]
                path = []
                for k in TAPS[:-1]:
                    if early=="1":
                        require(torch.equal(h,clean[k]), "11 prefix drift")
                    h, step = clamp(h,clean[k],(clean if early=="1" else donor)[k],outside,k,early)
                    path.append(step)
                    h = vision.blocks(vi,h,k,k+8,*args)
                    ledger.add(replay_blocks=8)
                if early=="1":
                    require(torch.equal(h,clean[31]), "31 replay drift")
                prefix[source_key] = (h,path)
            h, path = prefix[source_key]
            raw, step = clamp(h,clean[31],(clean if late=="1" else donor)[31],outside,31,late)
            final = vision.blocks(vi,raw,31,32,*args)
            if ad:
                # Same two-image layout as the stock AD call. The compare rows are never sent.
                cmp = vi.compare_visual_encoder(torch.split(final,N))
                require(cmp.shape==(2,100,3584) and torch.isfinite(cmp).all(), "AD comparison")
                ledger.add(replay_compare=1)
            z = vision.merge(vi,final,order)
            ledger.add(replay_blocks=1,replay_merger=1)
            require(not ad or torch.equal(z[:576],ref_z), "AD reference changed after replay")
            full = z[-576:]
            if arm=="11":
                require(torch.equal(full,own["z"]), "full all-own replay differs from J8")
            selected_rows = full[cells]
            response = dose(source,selected_rows)
            require((response["changed"]==0)==(arm=="11"), "inert or changed endpoint")
            trace = dict(mask=tensor_digest(outside),taps=path+[step],base=base,output=tensor_digest(selected_rows),
                         merged=tensor_digest(full),delta=response)
            results[d,arm] = full,trace
    return results


def process(host,model,sample,p,donors,old,ledger,store,fp,qs,coords,first):
    ref, frames, geometry = sources(host,model,sample,p,donors,old,coords,ledger)
    ad, lm = model=="ad", host.lm
    for route, role in ROUTES:
        qid = p[role]["view_id"]+"::type"
        origin = "visible" if route=="matched" else role
        index_qid = p[origin]["view_id"]+"::type"
        data = coords[p[origin]["view_id"]+"::binary"]
        cells = data["choices"]["a"]["cells"]
        own = frames[role]
        variants = replay(host.vi,geometry,own,frames,cells,route,ref,ad,ledger)
        for d in directions(route):
            for arm in ARMS:
                z, trace = variants[d,arm]
                inp = k7.j8.routes(ref,z,cells)["SS"]
                proof = dict(own=own["proof"],donor=frames[d]["proof"],windows=windows(cells),trace=trace)
                for m,q in qs[qid].items():
                    key = route,d,arm,m,qid
                    if store.has(*key):
                        continue
                    parent,link = old["SS",m,index_qid]
                    s = parent["selection"]
                    require(s["selector_sha"]==token(data) and qs[index_qid][m]["body"]==q["body"],
                            "changed menu or selection")
                    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
                    pos = lm.positions(ids,host.grid(2) if ad else k7.grid(host.device))
                    info = {k:s[k] for k in ("support_view_id","support","ref_pixels","comparison",
                                              "selector_sha","menu_pair_id")}
                    info.update(query_pixels=own["proof"]["pixels"],row_hashes=identity(inp))
                    pack,sel = packed_input(host,q,ids,pos,inp,info)
                    expected = [*s["row_hashes"][:2],trace["output"],s["row_hashes"][3]]
                    require(sel==dict(s,query_pixels=info["query_pixels"],row_hashes=expected,
                                      embeds_sha256=sel["embeds_sha256"])
                            and torch.equal(pack.embeds[0,pack.query_rows],inp[2]), "wrong SS inputs")
                    anchor = arm=="11" and route=="own"
                    rerun = anchor and first and d=="next"
                    if anchor:
                        require(sel==s, "all-own SS mismatch")
                    if anchor and not rerun:
                        rec = {k:parent[k] for k in (*k7.IDENTITY,"asked_id","body_sha256","variant",
                                                     "support","selection",*k7.RESPONSE)}
                        rec.update(seconds=0.,reused_from=parent["key"])
                        ledger.add(reused=1)
                    else:
                        rec = k7.measure(lm,pack,q,sel,m,ledger)
                        require(rec["input"]==parent["input"], "SS template drift")
                        if rerun:
                            require(k7.response(rec)==k7.response(parent), "J8 11 mismatch")
                            ledger.add(replays=1)
                    rec.update(test="inc-field",model=model,route=route,direction=d,arm=arm,parent=link,
                               source=proof,fingerprint=fp,replay=rerun)
                    store.put(key,rec)
                    ledger.add(records=1)


@torch.no_grad()
def run(source,pairs,model):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    root,src = run_dir(),source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json", "private shard")
    sample = Sample(src)
    batch = selected(sample,pairs)
    _,qs,coords,proof = inputs(sample)
    old = k7.originals(sample,model,qs,proof)
    successor = k7.successors(sample.pairs)
    predecessor = {successor[p["pair_id"]]["pair_id"]:p for p in sample.pairs}
    meta = metadata(sample,pairs,model,proof)
    path = root/"provenance/field.json"
    if not path.exists():
        write_json(path,meta)
    require(meta==read(path), "resume provenance")
    fp = digest(path)
    store = Store(root/"answers/field.jsonl")
    expected = [key for p in batch for key in keys(p)]
    for i,r in enumerate(store.all()):
        require(r["status"]=="passed" and r["fingerprint"]==fp and tuple(r["key"])==expected[i],
                "stale record or order")
    ledger = Ledger("inc-field",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(store.keys)):
        host = ADHost() if model=="ad" else QwenHost()
        require(host.lm.n_layers==28 and list(host.vi.fullatt_block_indexes)==list(TAPS), "unexpected depth")
        for i,p in enumerate(batch):
            if all(store.has(*key) for key in keys(p)):
                continue
            pid = p["pair_id"]
            donors = dict(next=successor[pid],prev=predecessor[pid])
            process(host,model,sample,p,donors,old,ledger,store,fp,qs,coords,i==0)
            progress(f"{model} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==set(expected), "incomplete field shard")
        ledger.notes(answers_sha=digest(store.path),expected=len(expected),parent=k7.AUDIT)


if __name__=="__main__":
    run(**k7.j8.arguments())
