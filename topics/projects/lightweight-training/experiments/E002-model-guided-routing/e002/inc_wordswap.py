"""K9. Switch which image is read directly by complete class names or paired prefixes.

Each prefill keeps its live text history. The bits are W (name), P (prefix)
and R (remaining post-image rows including decoding), in that order. No reader
is chosen using a label. Mixed responses are counterfactual.
"""
from contextlib import contextmanager
import json
from pathlib import Path

import torch

from . import inc_text_source as k7, inc_text_source_attention as ops, lm as engine
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_camera_inputs import token
from .inc_label_inputs import MENUS, inputs, read, require
from .inc_relay import selected
from .inc_word_attention import REMOVED, readers
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

PARENT = "0aa7cb5d4cac47b21c7881e81babfb35e6996000141db168a330e4280294c0f2"
BITS = dict(zip(("000","111","W_only","P_only","W_drop","P_drop"),
                ("000","111","100","010","011","101"),strict=True))
ARMS = tuple(BITS)
ANCHORS = ARMS[:2]
FILES = k7.FILES + ["e002/"+f+".py" for f in ("inc_wordswap","inc_word_attention","inc_focus")]


def metadata(sample,split,model,proof):
    m = k7.metadata(sample,split,model,proof)
    return dict(m,schema="e002/wordswap-v1",k7=PARENT,files={n:digest(EXP/n) for n in FILES},
                groups=["all concrete class tokens","equal-width preceding prefix","rest including decode"],
                bits=BITS,arms=list(ARMS),anchors="K7 replay first pair per shard, reuse otherwise")


def anchors(sample,model,batch,proof):
    """Read only the two end conditions, verifying the frozen K7 shard and source digests."""
    audit = sample.run.parent/"summary/text-source/audit.json"
    require(digest(audit)==PARENT,"unexpected K7 audit")
    doc = read(audit)
    require(doc["selection"]==proof and doc["parent"]==k7.AUDIT and doc["manifest"]==sample.manifest_sha256
            and doc["source"]==str(sample.run),"foreign K7 source")
    wanted = {item["view_id"]+"::type" for p in batch for _,item in sample.sides(p)}
    out = {}
    for name,entry in doc["shards"].items():
        if entry["model"]!=model:
            continue
        f = Path(name)
        meta = f.parents[1]/"provenance/text-source.json"
        require(f.resolve()==f and f.parents[3]==sample.run.parent/"work"
                and digest(f)==entry["sha256"] and digest(meta)==entry["meta"]
                and read(meta)==k7.metadata(sample,f.parents[1]/"pairs.json",model,proof),"K7 shard changed")
        with f.open("rb") as stream:
            for line,raw in enumerate(stream,1):
                if b'"arm": "000"' not in raw and b'"arm": "111"' not in raw:
                    continue
                r = json.loads(raw)
                arm,m,qid = key = tuple(r["key"])
                if qid not in wanted:
                    continue
                require(key not in out and arm in ANCHORS and r["status"]=="passed" and r["model"]==model
                        and r["fingerprint"]==entry["meta"] and r["test"]=="inc-text-source"
                        and [r["arm"],r["variant"],r["question_id"]]==list(key),"K7 key or origin")
                out[key] = r,dict(path=name,line=line,sha256=entry["sha256"],key=r["key"])
    require(out.keys()=={(a,m,qid) for qid in wanted for m in MENUS for a in ANCHORS},"K7 endpoints")
    return out


def reader_rows(tok,pack,q):
    """Use H3 literal span checks. AD has 200 extra *unpacked* placeholders."""
    n = pack.embeds.size(1)
    extra = pack.input_ids.size(1)-n-REMOVED
    require(extra in (0,200),"unexpected uncompressed length")
    spans = readers(tok,pack.input_ids[:,extra:],pack.option_rows,q["menu"],q["options"])
    words,prefix = [],[]
    for s in spans:
        a,b = s["dot"],s["end"]
        require(b-a in (1,2),"unexpected class width")
        words.extend(range(a+1,b+1))
        prefix.extend(range(a-(b-a)+1,a+1))
    require(len(words)==len(prefix)==13 and len(set(words+prefix))==26
            and set(words+prefix)<=set(pack.option_rows.tolist()),"word/prefix collision")
    return [words,prefix]


def groups(rows,n,device):
    """W, P and remaining row indices used for counting differences only."""
    words,prefix = rows
    rest = sorted(set(range(105,n))-set(words+prefix))
    require(len(words)==len(prefix)==13 and sorted(words+prefix+rest)==list(range(105,n))
            and rest[-1]==n-1,"reader partition")
    return [torch.tensor(s,device=device) for s in (words,prefix,rest)]


def route(stock,other,mask,index):
    """No reordering of causal attention or of the prompt."""
    result = torch.where(mask,stock,other)
    counts = []
    for a,b in ((stock,other),(result,stock),(result,other)):
        delta = (a!=b).flatten(2).any(2)[0]
        counts.append(torch.stack([delta.index_select(0,g).sum() for g in index]))
    return result,torch.stack(counts)


@contextmanager
def mixed(lm,pack,rows,donor,arm):
    """K7's two stock SDPA calls with a non-contiguous output mask and live text KV."""
    n = ops.boundaries(pack)[-1]
    bits = BITS[arm]
    require(lm.n_layers==ops.LAYERS and donor.shape==(28,2,1,4,24,128) and donor.dtype==torch.bfloat16,
            "invalid K9 donor cache")
    index = groups(rows,n,donor.device)
    mask = torch.ones(n,device=donor.device,dtype=torch.bool)
    for bit,group in zip(bits,index,strict=True):
        mask[group] = bit=="1"
    mask = mask.view(1,n,1,1)
    table,name = engine.ALL_ATTENTION_FUNCTIONS,engine.ATTENTION_NAME
    original = table[name]
    require(original is engine._attention and engine._REQUEST is None,"inherited instrumentation")
    local,used,changed,checks = [],[],[],[]
    state = {}

    def attention(module,query,key,value,attention_mask=None,dropout=0.,scaling=None,is_causal=None,**kw):
        i = module.layer_idx
        require(i==len(local) and query.shape==(1,28,n,128) and key.shape==value.shape==(1,4,n,128)
                and query.dtype==key.dtype==value.dtype==torch.bfloat16 and module.is_causal
                and attention_mask is None and not dropout and is_causal is not False
                and scaling==128**-.5 and kw.get("sliding_window") is None,"unexpected prefill")
        stock,extra = original(module,query,key,value,attention_mask,dropout,scaling,is_causal,**kw)
        local.append(torch.stack((key[:,:,ops.SLOT],value[:,:,ops.SLOT])))
        alt = [key.clone(),value.clone()]
        for dest,src in zip(alt,donor[i],strict=True):
            dest[:,:,ops.SLOT].copy_(src)
        used.append(torch.stack([x[:,:,ops.SLOT] for x in alt]))
        other,_ = original(module,query,*alt,attention_mask,dropout,scaling,is_causal,**kw)
        out,c = route(stock,other,mask,index)
        changed.append(c)
        return out,extra

    def cache(module,args,output):
        require(len(local)==ops.LAYERS,"incomplete prefill")
        past = output.past_key_values
        if not checks:
            live = state["local"] = torch.stack(local)
            checks.append((ops.query_cache(past,n)==live).all() & (torch.stack(used)==donor).all()
                          & torch.isfinite(live).all())
            if bits[-1]=="0":
                for (k,v),(dk,dv) in zip(past,donor,strict=True):
                    k[:,:,ops.SLOT].copy_(dk)
                    v[:,:,ops.SLOT].copy_(dv)
        now = ops.query_cache(past,n+len(checks)-1)
        checks.append((now==(state["local"] if bits[-1]=="1" else donor)).all())

    hook = lm.text.register_forward_hook(cache)
    table[name] = attention
    try:
        yield state
    finally:
        table[name] = original
        hook.remove()
    require(len(checks)>=2 and torch.stack(checks).all().item(),"incorrect prefill or decoding cache")
    live = state.pop("local")
    counts = torch.stack(changed).tolist()
    ops.verify_counts(counts,bits,[105,118,131,n])
    diff = (live!=donor).any(-1).any(3).squeeze(2).sum(-1).tolist()
    require(all(min(x)>0 for x in diff),"identical image operands")
    state.update(live=ops.digest_pair(live),changed=counts,kv_diff=diff,steps=len(checks)-1,
                 cache_source=bits[-1],cache_checked=True)


def question(lm,model,q,m,packs,prev,link,source,ends,first,store,fp,ledger):
    pack,sel,alt,evidence = packs
    bounds,rows = ops.boundaries(pack),reader_rows(lm.tok,pack,q)
    qid = q["question_id"]
    parents = {a:ends[a,m,qid][0] for a in ANCHORS}
    refs = {a:ends[a,m,qid][1] for a in ANCHORS}
    with ops.capture(lm,alt) as donor:
        ordinary = k7.measure(lm,alt,q,evidence,m,ledger)
    ledger.add(ordinary=1)
    supply = dict(source,selection=evidence,kv=donor["hashes"],steps=donor["steps"])
    require(donor["steps"]==ordinary["answer"]["steps"] and k7.response(ordinary)==k7.response(parents["000"])
            and k7.response(prev)==k7.response(parents["111"]) and all(
                r["source"]==supply and r["selection"]==sel and r["bounds"]==bounds and r["parent"]==link
                for r in parents.values()),"K7 endpoint or source mismatch")
    for arm in ARMS:
        key = arm,m,qid
        if store.has(*key):
            continue
        reuse = arm in ANCHORS and not first
        replay = arm in ANCHORS and first
        if reuse:
            rec = {k:v for k,v in parents[arm].items() if k not in (
                "key","status","ordinary","ordinary_seconds","trace")}
            rec.update(seconds=0.,reused_from=refs[arm])
            ledger.add(reused=1)
        else:
            with mixed(lm,pack,rows,donor["kv"],arm) as trace:
                rec = k7.measure(lm,pack,q,sel,m,ledger)
            frozen = parents["111"]["trace"]
            require(trace["steps"]==rec["answer"]["steps"] and rec["input"]==prev["input"]
                    and all(trace[k]==frozen[k] for k in ("kv_diff","live")),"K7 image trajectory changed")
            if replay:
                require(k7.response(rec)==k7.response(parents[arm]),"K7 replay mismatch")
            rec.update(trace=trace)
            ledger.add(replays=int(replay),extra_sdpa=ops.LAYERS)
        if arm=="000":
            rec.update(ordinary=k7.response(ordinary),ordinary_seconds=ordinary["seconds"])
        rec.update(test="inc-wordswap",arm=arm,model=model,parent=link,replay=replay,bounds=bounds,readers=rows,
                   source=supply,anchors=refs,fingerprint=fp)
        store.put(key,rec)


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
    path = root/"provenance/wordswap.json"
    if not path.exists():
        write_json(path,meta)
    require(meta==read(path), "resume provenance")
    fp = digest(path)
    store = Store(root/"answers/wordswap.jsonl")
    expected = [(arm,m,item["view_id"]+"::type") for p in batch for _,item in sample.sides(p)
                for m in MENUS for arm in ARMS]
    for i,r in enumerate(store.all()):
        require(r["status"]=="passed" and r["fingerprint"]==fp and tuple(r["key"])==expected[i],
                "stale record or order")
    ledger = Ledger("inc-wordswap",run=root,extra=dict(fingerprint=fp))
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
                             ends,i==0,store,fp,ledger)
            progress(f"{model} {i+1}/{len(batch)} {len(store.keys)}/{len(expected)}",run=root)
        require(store.keys==set(expected), "incomplete shard")
        ledger.notes(answers_sha=digest(store.path),expected=len(expected),parent=PARENT)


if __name__=="__main__":
    run(**k7.j8.arguments())
