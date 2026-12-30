"""K7 on X. Full J8 SS replay and donor-counterfactual responses by text segment.

The label columns always describe the original index. A mixed trace is an
intervention, not a prediction for an image with a known label.
"""
from collections import defaultdict
import json
from pathlib import Path

import torch

from . import inc_label_grid as j8
from .cohort import Sample
from .config import AD_DIR, EXP, digest, load_pilot, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_camera_inputs import SOURCE, token
from .inc_label_inputs import MENUS, body_hash, inputs, read, require
from .inc_native import identity
from .inc_relay import align, selected
from .inc_semtrace import AUDIT, IDENTITY
from .inc_text_source_attention import ARMS, LAYERS, boundaries, capture, mixed
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

FILES = j8.FILES + ["e002/"+n+".py" for n in ("inc_text_source","inc_text_source_attention","inc_semtrace")]
RESPONSE = ("input","answer","scores","margin")


def metadata(sample,split,model,proof):
    return dict(schema="e002/text-source-v1",source=str(sample.run),manifest=sample.manifest_sha256,
                model=model,parent=AUDIT,selection=proof,pairs_sha=digest(split),menus=list(MENUS),
                support="R1",kind="type",route="SS",depth=32,layers=LAYERS,arms=list(ARMS),
                comparison="computed but omitted" if model=="ad" else "absent",
                zero="next normal by pair_id within product-camera, same recipient coordinates",
                one="original J8 item",groups=["vision_end to menu","option extent","remainder and decode"],
                revisions=load_pilot()["revisions"],files={n:digest(EXP/n) for n in FILES},
                modeling_sha=digest(AD_DIR/"modeling_ad_copilot.py") if model=="ad" else None)


def successors(pairs):
    groups = defaultdict(list)
    for p in pairs:
        groups[p["product"],p["camera"]].append(p)
    donors = {}
    for group in groups.values():
        seq = sorted(group,key=lambda p:p["pair_id"])
        require(len(seq)==4 and len({p["support"]["R1"] for p in seq})==1
                and len({p["normal"]["group_id"] for p in seq})==4, "invalid X stratum")
        for p,d in zip(seq,seq[1:]+seq[:1]):
            require(d["normal"]["group_id"]!=p["visible"]["group_id"]
                    and d["normal"]["view_id"]!=p["support"]["R1"], "non-independent donor")
            donors[p["pair_id"]] = d
    require(len(donors)==len(pairs), "duplicate pair")
    return donors


def originals(sample,model,qs,proof):
    """Raw, complete J8 SS answers plus DD raster hashes for both source images."""
    folder = sample.run.parent/"summary/label-grid"
    path = folder/"audit.json"
    require(digest(path)==AUDIT and sample.manifest_sha256==SOURCE, "expected J8 and X")
    audit = read(path)
    require(audit["source"]==str(sample.run) and audit["manifest"]==SOURCE and audit["selection"]==proof
            and digest(folder/"cases.csv")==audit["sha"]["cases.csv"], "J8 source or selector")
    old = {}
    for filename,shard in audit["shards"].items():
        if shard["model"]!=model:
            continue
        file = Path(filename)
        meta = file.parents[1]/"provenance/label-grid.json"
        require(file.resolve()==file and file.parents[3]==sample.run.parent/"work"
                and digest(file)==shard["sha256"] and digest(meta)==shard["meta"]
                and read(meta)["files"]=={n:digest(EXP/n) for n in j8.FILES}, "J8 shard changed")
        with file.open() as stream:
            for line,raw in enumerate(stream,1):
                row = json.loads(raw)
                arm,m,qid = key = tuple(row["key"])
                if arm!="SS" and (arm,m)!=("DD","base"):
                    continue
                q = qs[qid][m]
                require(key not in old and row["variant"]==m and row["arm"]==arm and row["model"]==model
                        and row["test"]=="inc-label-grid" and row["fingerprint"]==shard["meta"]
                        and row["status"]=="passed" and row["support"]=="R1" and row["answer"]["decode_ok"]
                        and row["body_sha256"]==body_hash(q) and row["asked_id"]==q.get("asked_id",qid)
                        and all(row[k]==q[k] for k in IDENTITY), "J8 identity")
                old[key] = row,dict(path=filename,line=line,key=row["key"],fingerprint=shard["meta"],
                                    sha256=shard["sha256"])
    require(old.keys()=={(a,m,qid) for qid in qs for a,m in (("DD","base"),("SS","base"),("SS","shift"))},
            "missing J8 input")
    return old


def visual(host,model,sample,ref,ref_z,item,old,ledger):
    px = load(sample.data/item["image"],host.device)
    if model=="ad":
        features = host.pair(ref[0],px[0],taps=())
        ref_z,qry_z = features["ref"]["z"],features["qry"]["z"]
        ledger.add(paired_tower=1)
    else:
        qry_z = host.features(*px,taps=())["z"]
        ledger.add(query_vision=1)
    row,link = old["DD","base",item["view_id"]+"::type"]
    s = row["selection"]
    hashes = [tensor_digest(ref_z),tensor_digest(qry_z)]
    require(s["row_hashes"][::2]==hashes and s["query_pixels"]==tensor_digest(px[0])
            and s["ref_pixels"]==tensor_digest(ref[0]), "J8 full image changed")
    return ref_z,qry_z,dict(view_id=item["view_id"],pixels=s["query_pixels"],raster=hashes,parent=link)


def prepare(host,model,q,inp,info,donor_inp,donor_info,prev):
    lm = host.lm
    ad = model=="ad"
    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
    pack,sel = packed_input(host,q,ids,pos,inp,dict(info,row_hashes=identity(inp)))
    alt,evidence = packed_input(host,q,ids,pos,donor_inp,dict(info,query_pixels=donor_info["pixels"],
                                                              row_hashes=identity(donor_inp)))
    align(pack,alt,pack.query_rows)
    require(sel==prev["selection"] and boundaries(pack)==boundaries(alt)
            and all(sel[k]==v for k,v in evidence.items() if k not in ("row_hashes","embeds_sha256","query_pixels"))
            and sel["row_hashes"][2]!=evidence["row_hashes"][2]
            and tensor_digest(alt.embeds[0,alt.query_rows])==evidence["row_hashes"][2],
            "SS template, donor or recipient changed")
    return pack,sel,alt,evidence


def response(r):
    return json.loads(json.dumps({k:r[k] for k in RESPONSE},allow_nan=False))


def measure(lm,pack,q,sel,m,ledger):
    rec = answer_record(lm,pack,q,sel,m,"R1")
    require(rec["answer"]["decode_ok"] and lm.text.config._attn_implementation=="sdpa", "decode or restoration")
    ledger.add(generations=1,generated_tokens=rec["answer"]["steps"])
    return rec


def question(lm,model,q,m,packs,prev,link,source,store,fp,ledger):
    pack,sel,alt,evidence = packs
    bounds = boundaries(pack)
    with capture(lm,alt) as donor:
        ordinary = measure(lm,alt,q,evidence,m,ledger)
    require(donor["steps"]==ordinary["answer"]["steps"], "incomplete donor cache checks")
    ledger.add(ordinary=1)
    supply = dict(source,selection=evidence,kv=donor["hashes"],steps=donor["steps"])
    for arm in ARMS:
        key = arm,m,q["question_id"]
        if store.has(*key):
            continue
        with mixed(lm,pack,bounds,donor["kv"],arm) as trace:
            rec = measure(lm,pack,q,sel,m,ledger)
        require(trace["steps"]==rec["answer"]["steps"] and rec["input"]==prev["input"],
                "incomplete answer or changed input")
        if arm=="111":
            require(response(rec)==response(prev), "J8 answer mismatch")
            ledger.add(replays=1)
        elif arm=="000":
            require(response(rec)==response(ordinary), "all-donor path did not reproduce ordinary donor")
            rec.update(ordinary=response(ordinary),ordinary_seconds=ordinary["seconds"])
        rec.update(test="inc-text-source",arm=arm,model=model,parent=link,replay=arm=="111",bounds=bounds,
                   source=supply,trace=trace,fingerprint=fp)
        store.put(key,rec)
        ledger.add(records=1,extra_sdpa=LAYERS)


@torch.no_grad()
def run(source,pairs,model):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    root,src = run_dir(),source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json", "private shard required")
    sample = Sample(src)
    batch = selected(sample,pairs)
    donors = successors(sample.pairs)
    menus,qs,coords,proof = inputs(sample)
    old = originals(sample,model,qs,proof)
    meta = metadata(sample,pairs,model,proof)
    path = root/"provenance/text-source.json"
    if not path.exists():
        write_json(path,meta)
    require(meta==read(path), "resume provenance")
    fp = digest(path)
    store = Store(root/"answers/text-source.jsonl")
    expected = [(arm,m,item["view_id"]+"::type") for p in batch for _,item in sample.sides(p)
                for m in MENUS for arm in ARMS]
    for i,r in enumerate(store.all()):
        require(r["status"]=="passed" and r["fingerprint"]==fp and tuple(r["key"])==expected[i],
                "stale record or order")
    ledger = Ledger("inc-text-source",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(store.keys)):
        host = ADHost() if model=="ad" else QwenHost()
        require(host.lm.n_layers==LAYERS, "expected a 28-layer decoder")
        for i,p in enumerate(batch):
            rid,pid = p["support"]["R1"],p["pair_id"]
            ref = load(sample.support_image(rid),host.device)
            ref_z = None
            if model=="qwen":
                ref_z = host.features(*ref,taps=())["z"]
                ledger.add(ref_vision=1)
            d = donors[pid]
            normal = sample.items[d["normal"]["view_id"]]
            dr,dq,di = visual(host,model,sample,ref,ref_z,normal,old,ledger)
            for _,item in sample.sides(p):
                view = item["view_id"]
                qid = view+"::type"
                data = coords[view+"::binary"]
                a = data["choices"]["a"]
                r,z,live = visual(host,model,sample,ref,ref_z,item,old,ledger)
                require(a["donor"]==rid and live["pixels"]==data["query_pixels"] and torch.equal(r,dr),
                        "R1 or live image changed")
                inp = j8.routes(r,z,a["cells"])["SS"]
                alt = j8.routes(dr,dq,a["cells"])["SS"]
                require(torch.equal(alt[2],torch.stack([dq[i] for i in a["cells"]])),
                        "donor coordinates changed")
                info = dict(support_view_id=rid,support="R1",ref_pixels=tensor_digest(ref[0]),
                            query_pixels=live["pixels"],comparison="off" if model=="ad" else "absent",
                            selector_sha=token(data),menu_pair_id=menus[pid])
                for m,q in qs[qid].items():
                    if all(store.has(arm,m,qid) for arm in ARMS):
                        continue
                    prev,link = old["SS",m,qid]
                    packs = prepare(host,model,q,inp,info,alt,di,prev)
                    question(host.lm,model,q,m,packs,prev,link,dict(donor=di,live=live,donor_pair=d["pair_id"]),
                             store,fp,ledger)
            progress(f"{model} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==set(expected), "incomplete shard")
        ledger.notes(answers_sha=digest(store.path),expected=len(expected),parent=AUDIT)


if __name__=="__main__":
    run(**j8.arguments())
