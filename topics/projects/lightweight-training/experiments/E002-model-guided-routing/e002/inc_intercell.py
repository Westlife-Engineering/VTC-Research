"""O3/K10. Within-image causal reads on X, J8 SS, two K7 endpoint images.

Both unmodified streams are really replayed for each question. The first
bit controls the live input, the second selects predecessor K/V. Mixed
responses are compared with the original label for diagnosis only.
"""
import torch

from . import inc_text_source as k7, inc_text_source_attention as ops, inc_wordswap as k9
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_camera_inputs import token
from .inc_intercell_attention import ANCHORS, ARMS, DOSE, ERRORS, mixed
from .inc_label_inputs import MENUS, inputs, read, require
from .inc_relay import selected
from .inc_wordswap import PARENT, anchors
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

FILES = k9.FILES + ["e002/inc_intercell.py","e002/inc_intercell_attention.py"]


def metadata(sample,split,model,proof):
    m = k7.metadata(sample,split,model,proof)
    return dict(m,schema="e002/intercell-v1",k7=PARENT,files={n:digest(EXP/n) for n in FILES},
                arms=list(ARMS),anchors={"11":"111","00":"000"},
                groups=["live prefix [0,81)","query [81,105)","live text and decode"],
                intervention="all layers, strict query predecessors only, stock BF16 plus FP32 difference",
                sources={"10":"original self, donor K/V","01":"donor self, original K/V",
                         "value":"original self and K, donor V","mask":"original self, omit prior cells"},
                dose=dict(format="base64 little-endian float32",shape=[28,28,4],
                          fields=DOSE,mean_over="readers 82 through 104"),
                errors=ERRORS,scales=["stock_float_maxabs","modified_float_maxabs"])


def question(lm,model,q,m,packs,prev,link,source,ends,store,fp,ledger):
    pack,sel,alt,evidence = packs
    bounds = ops.boundaries(pack)
    qid = q["question_id"]
    parents = {a:ends[a,m,qid][0] for a in k9.ANCHORS}
    refs = {a:ends[a,m,qid][1] for a in k9.ANCHORS}
    require(k7.response(parents["111"])==k7.response(prev)
            and k7.response(parents["000"])==parents["000"]["ordinary"]
            and all(r["selection"]==sel and r["bounds"]==bounds and r["parent"]==link
                    for r in parents.values()),"K7 input or answer mismatch")
    # Rebuild both anchors even on a partial resume so each mixed arm uses
    # full-precision provenance from this invocation's own BF16 captures.
    endpoints = {}
    for arm in ARMS:
        if arm not in ANCHORS and store.has(arm,m,qid):
            continue
        x,s = (alt,evidence) if arm in ("00","01") else (pack,sel)
        src = {"10":"00","value":"00","01":"11"}.get(arm)
        prior = endpoints[src][0] if src else None
        with mixed(lm,x,arm,prior) as trace:
            rec = k7.measure(lm,x,q,s,m,ledger)
        kv = trace.pop("kv")
        require(trace["steps"]==rec["answer"]["steps"] and rec["input"]==prev["input"],
                "decode count or input mismatch")
        if arm in ANCHORS:
            anchor = parents[arm+arm[0]]
            hashes = anchor["trace"]["live"] if arm=="11" else anchor["source"]["kv"]
            require(k7.response(rec)==k7.response(anchor) and trace["live"]==hashes,
                    "K7 answer or KV mismatch")
            endpoints[arm] = kv,trace,rec
            ledger.add(replays=1)
            if arm=="00":
                supply = dict(source,selection=evidence,kv=trace["live"],steps=trace["steps"])
                require(all(r["source"]==supply for r in parents.values()),"K7 donor provenance changed")
                for key,(_,proof,record) in endpoints.items():
                    if not store.has(key,m,qid):
                        put(store,record,key,m,qid,model,link,refs,bounds,proof,supply,fp)
            continue
        base = endpoints["00" if arm=="01" else "11"][1]
        require(all(trace[k]==base[k] for k in ("first","initial"))
                and trace["prior"]==(endpoints[src][1]["live"] if src else None),
                "first cell, layer one or prior operand changed")
        put(store,rec,arm,m,qid,model,link,refs,bounds,trace,supply,fp)


def put(store,rec,arm,m,qid,model,link,refs,bounds,trace,supply,fp):
    rec.update(test="inc-intercell",arm=arm,model=model,parent=link,replay=arm in ANCHORS,
               bounds=bounds,source=supply,anchors=refs,trace=trace,fingerprint=fp)
    store.put((arm,m,qid),rec)


@torch.no_grad()
def run(source,pairs,model):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    root,src = run_dir(),source.resolve(strict=True)
    require(root.parents[1]==src.parent/"work" and pairs.resolve()==root/"pairs.json", "private shard required")
    sample = Sample(src)
    batch = selected(sample,pairs)
    donors = k7.successors(sample.pairs)
    menus,qs,coords,proof = inputs(sample)
    old = k7.originals(sample,model,qs,proof)
    ends = anchors(sample,model,batch,proof)
    meta = metadata(sample,pairs,model,proof)
    path = root/"provenance/intercell.json"
    if not path.exists():
        write_json(path,meta)
    require(meta==read(path), "resume provenance")
    fp = digest(path)
    store = Store(root/"answers/intercell.jsonl")
    expected = [(arm,m,item["view_id"]+"::type") for p in batch for _,item in sample.sides(p)
                for m in MENUS for arm in ARMS]
    for i,r in enumerate(store.all()):
        require(r["status"]=="passed" and r["fingerprint"]==fp and tuple(r["key"])==expected[i],
                "stale record or order")
    ledger = Ledger("inc-intercell",run=root,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch),previous=len(store.keys)):
        host = ADHost() if model=="ad" else QwenHost()
        require(host.lm.n_layers==ops.LAYERS, "expected a 28-layer decoder")
        for i,p in enumerate(batch):
            rid,pid = p["support"]["R1"],p["pair_id"]
            ref = load(sample.support_image(rid),host.device)
            ref_z = None
            if model=="qwen":
                ref_z = host.features(*ref,taps=())["z"]
                ledger.add(ref_vision=1)
            d = donors[pid]
            normal = sample.items[d["normal"]["view_id"]]
            dr,dq,di = k7.visual(host,model,sample,ref,ref_z,normal,old,ledger)
            for _,item in sample.sides(p):
                view = item["view_id"]
                qid = view+"::type"
                data = coords[view+"::binary"]
                a = data["choices"]["a"]
                r,z,live = k7.visual(host,model,sample,ref,ref_z,item,old,ledger)
                require(a["donor"]==rid and live["pixels"]==data["query_pixels"] and torch.equal(r,dr),
                        "R1 or live image changed")
                inp = k7.j8.routes(r,z,a["cells"])["SS"]
                alt = k7.j8.routes(dr,dq,a["cells"])["SS"]
                require(torch.equal(alt[2],torch.stack([dq[i] for i in a["cells"]])),
                        "donor coordinates changed")
                info = dict(support_view_id=rid,support="R1",ref_pixels=tensor_digest(ref[0]),
                            query_pixels=live["pixels"],comparison="off" if model=="ad" else "absent",
                            selector_sha=token(data),menu_pair_id=menus[pid])
                for m,q in qs[qid].items():
                    if all(store.has(arm,m,qid) for arm in ARMS):
                        continue
                    prev,link = old["SS",m,qid]
                    packs = k7.prepare(host,model,q,inp,info,alt,di,prev)
                    question(host.lm,model,q,m,packs,prev,link,dict(donor=di,live=live,donor_pair=d["pair_id"]),
                             ends,store,fp,ledger)
            progress(f"{model} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==set(expected), "incomplete shard")
        ledger.notes(answers_sha=digest(store.path),expected=len(expected),parent=PARENT)


if __name__=="__main__":
    run(**k7.j8.arguments())
