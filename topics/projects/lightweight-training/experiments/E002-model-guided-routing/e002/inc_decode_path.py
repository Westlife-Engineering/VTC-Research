"""C2. Separate normal context carried by U from context read directly after U.

R1/R2 in --support identify the fixed partition only. All six donors, both
normal objects and all four matched/mismatched paths are used on each image.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch

from . import inc_camera_inputs as views, inc_source_swap as shifts, inc_restore as restore
from .inc_restore import design, vision, inc_native, b8, MODELS
from .cohort import Sample
from .config import EXP,digest,run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_mlp_hook import _fingerprints
from .inc_relay import selected, layer_io, align
from .main_table import answer_record,candidates,grid
from .records import Store
from .runlog import Ledger,progress,stage,tensor_digest,write_json

VIEWS = tuple("abcdef")
SUP = dict(views.SUP,e="R2",f="R2")
NATURAL = tuple(k+k for k in VIEWS)
CROSS = ("ab","ba","cd","dc","ac","ca")
FLOWS = NATURAL+CROSS
REGIONS = ("t","p")
ARMS = ("x","r")
FILES = sorted(set(restore.FILES+["e002/"+k+".py" for k in
    ("inc_decode_path","inc_source_swap","inc_camera_inputs","inc_cross","inc_mlp_hook")]))


def anchor(i):
    return "R2" if sha256(("C2-"+i).encode()).digest()[0] % 2 else "R1"


def ids(root,s):
    return [i for i in design.eligible_ids(root) if anchor(i)==s]


def choices(sample):
    result = views.allocation(sample)
    other = shifts.allocation(sample.pairs)
    for i,d in result.items():
        d.update(e=other[i]["10"],f=other[i]["11"])
        require(set(d)==set(VIEWS) and len(set(d.values()))==6,"donor collision")
    return result


def header(source,pairs,s,model,files=None):
    return dict(schema="C2-v1",manifest=X_MANIFEST,model=model,anchor=s,source=str(source),pairs=digest(pairs),
                regions=list(REGIONS),flows=list(FLOWS),arms=list(ARMS),
                parent=restore.header(source,pairs,s,model,files),
                files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def reused(flow,anchor,same):
    return flow in ("aa","cc") and (same or SUP[flow[0]]==anchor)


def bank(entries):
    result = {}
    for (model,s,v),d in entries.items():
        key = model,d["ref"]
        hashes = d["ref_pixels"],d["ref_z_sha"]
        require(result.setdefault(key,hashes)==hashes,"support depends on the query")
    require(len(result)==360,"M7 normal bank")
    return result


def as_native(host,sample,choice,model,query,z,store,lookup,ledger):
    """One image per native support; AD keeps its two-image visual shape."""
    out = {}
    for src,rid in choice.items():
        if rid not in store:
            px = load(sample.support_image(rid),host.device)
            if model=="ad":
                both = host.pair(px[0],query[0],taps=())
                require(torch.equal(both["qry"]["z"],z),"AD query changes with support")
                value = both["ref"]["z"].clone()
            else:
                value = host.features(*px,taps=())["z"]
            hashes = tensor_digest(px[0]),tensor_digest(value)
            require(lookup[model,rid]==hashes,"donor is not the frozen support")
            store[rid] = (value,hashes)
            ledger.add(**{"donor_pair" if model=="ad" else "donor_single":1})
        out[src] = store[rid]
    return out


def trace_summary(trace,rows):
    require(len(trace)==28 and all(z.shape==(rows,3584) and z.dtype==torch.bfloat16 for z in trace),
            "wrong trajectory")
    return _fingerprints({str(i+1):z for i,z in enumerate(trace)})


def differences(left,right):
    """All rows, all columns. Reference-dose summaries use the Frobenius norm."""
    require(len(left)==len(right)==28 and torch.equal(left[0],right[0]),"initial U changed")
    result = []
    for a,b in zip(left,right):
        require(a.shape==b.shape and a.dtype==b.dtype==torch.bfloat16,"unaligned U")
        u = a.float()
        v = b.float()
        result.append(torch.stack(((a!=b).any(-1).sum(),(u-v).norm(),u.norm(),v.norm())))
    return torch.stack(result).tolist()


def capture(host,pack,q,sel,flow,region,a,model,mode,fp,ledger,store,base=None):
    """Record exactly one natural prefill or replace the U rows of every prefill layer."""
    src,direct = flow[-2:]
    lm = host.lm
    with layer_io(lm,pack,pack.query_rows,base) as active:
        if mode=="prefill":
            # A one-token limit executes the identical cached prefill and both heads.
            first = lm.answer(pack,1,candidates=candidates(q))
            observed = dict(library=first.library_token,top=list(first.top),first=first.first_token,
                            tie=first.bf16_tie,scores=first.scores.tolist())
            ledger.add(prefill=1)
        else:
            row = answer_record(lm,pack,q,sel,a,SUP[direct])
            row.update(test="inc-decode-path",model=model,arm=flow,region=region,fingerprint=fp,origin=mode)
            require(row["answer"]["decode_ok"],"failed generation")
            store.put((region,a,flow,q["question_id"]),row)
            ledger.add(generations=1,tokens=row["answer"]["steps"],**{mode:1})
            observed = None
    trace = active.pop("trace")
    require(active["layers"]==28,"missing LM layer")
    if mode=="prefill":
        require(active["decode_steps"]==0,"unexpected decode")
    else:
        require(active["decode_steps"]==row["answer"]["steps"]-1,"mismatched decode")
    if base is not None:
        require(active["changed"][0]==0 and active["max_abs"][0]==0,"mixed input at first layer")
        if src==direct:
            require(not any(active["changed"]),"same-source replay changed activations")
        else:
            require(any(active["changed"]),"inert intervention")
    # layer_io verifies equality of every element. Retain a sparse fingerprint per layer.
    return trace,dict(origin=mode,trace=active,sample=trace_summary(trace,len(pack.query_rows)),
                      existing=observed,selection=sel)


def one_grid(host,model,q,anchor,same,choice,refs,pixels,cells,ids,pos,region,a,first,fp,ledger,store):
    rows = torch.arange(576,device=host.device)
    active = {}
    packs,links,record = {},{},{}
    for k in VIEWS:
        ref,hashes = refs[k]
        inp = ref,rows,pixels,cells,{}
        info = dict(support=SUP[k],support_view_id=choice[k],ref_pixels=hashes[0],row_hashes=inc_native.identity(inp))
        pack,sel = packed_input(host,q,ids,pos,inp,info)
        require(torch.equal(pack.embeds[0].index_select(0,pack.query_rows),pixels)
                and torch.equal(pack.embeds[0].index_select(0,pack.ref_rows),ref),"wrong physical rows")
        if packs:
            align(packs["a"],pack,pack.ref_rows)
        flow = k+k
        mode = ("replay" if first else "prefill") if reused(flow,anchor,same) else "new"
        args = (host,pack,q,sel,flow,region,a,model,mode,fp,ledger,store)
        state,links[flow] = capture(*args)
        if k in "abcd":
            active[k] = state
            packs[k],record[k] = pack,sel
        del state
    doses = {p:differences(active[p[0]],active[p[1]]) for p in ("ab","cd","ac")}
    extra = ("=aa","=bb","=cc","=dd") if first else ()
    for flow in CROSS+extra:
        k,direct = flow[-2:]
        mode = "self_repeat" if k==direct else "cross"
        state,links[flow] = capture(host,packs[direct],q,record[direct],flow,region,a,model,mode,
                                    fp,ledger,store,active[k])
        del state
        require(links[flow]["sample"]==links[k+k]["sample"],"clamp source")
    return dict(links=links,doses=doses)


def one_image(host,sample,model,choice,s,same,trial,query,pixels,q,entry,cache,lookup,first,fp,ledger,store,study=None):
    ad = model=="ad"
    lm = host.lm
    require(lm.prefix==q["prefix"] and q["kind"]=="binary" and
            tensor_digest(pixels[0])==entry["ref_pixels"] and tensor_digest(query[0])==entry["query_pixels"],
            "M7 input")
    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
    z,variants,trace = vision.encode(host,pixels,query,ad,trial["truth"],[trial["placebo"]])
    ledger.add(**trace["counts"])
    (arms,) = variants
    require(tensor_digest(arms["a"])==entry["query_sha"] and
            (not ad or tensor_digest(z)==entry["ref_z_sha"]),"S9 replay")
    donors = as_native(host,sample,choice,model,query,arms["a"],cache,lookup,ledger)
    cells = torch.tensor(trial["readable"],device=host.device)
    results = {}
    for g in REGIONS:
        for a in ARMS:
            u = arms[g if a=="x" else "r"+g].index_select(0,cells)
            generate = study.one_grid if study else one_grid
            results[g+a] = generate(host,model,q,s,same,choice,donors,u,cells,ids,pos,g,a,first,fp,ledger,store)
            ledger.add(tests=study.tests if study else len(FLOWS))
    return dict(ref=entry["ref"],ref_z=entry["ref_z_sha"],ref_pixels=entry["ref_pixels"],
                query_pixels=entry["query_pixels"],m7=entry["row_sha"],trace=trace,donors=choice,same_p=same,
                results=results)


@torch.no_grad()
def run(source,pairs,model,support,study=None):
    from .qwen import QwenHost
    from .adcopilot import ADHost
    out = run_dir()
    root = out.parents[2]
    filename = study.name if study else "decode-path"
    allowed = (study.stage,) if study else ("decodepath01","decodepath02")
    require(__debug__ and source==root/"dataset" and out.parent.parent==root/"work" and out.parent.name in allowed
            and pairs.resolve()==out/"pairs.json","private shard")
    sample = Sample(source)
    require(sample.manifest_sha256==X_MANIFEST and len(sample.pairs)==360,"X only")
    donors = study.choices(sample) if study else choices(sample)
    trials = design.index(root)
    batch = selected(sample,pairs)
    endpoints,_ = b8.index(root)
    lookup = bank(endpoints)
    proof = out/f"provenance/{filename}.json"
    cert = Store(out/"provenance/items.jsonl")
    store = Store(out/f"answers/{filename}.jsonl")
    require(not any(p.exists() for p in (proof,store.path,cert.path)),"new shard")
    configure = study.header if study else header
    write_json(proof,configure(source,pairs,support,model))
    fp = digest(proof)
    ledger = Ledger("inc-"+filename,run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        host = ADHost() if model=="ad" else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa","attention")
        left = Counter(v for p in batch for v in donors[p["pair_id"]].values())
        cache = {}
        for j,p in enumerate(batch):
            i = p["pair_id"]
            rid = p["support"][support]
            doc = trials[i,support][0]
            require(support==anchor(i) and doc["support_id"]==rid,"wrong partition")
            same = trials[i,"R1"][0]["placebo"]==trials[i,"R2"][0]["placebo"]
            px = load(sample.support_image(rid),host.device)
            for role,item in sample.sides(p):
                view = item["view_id"]
                q = sample.by_question[view+"::binary"]
                entry = endpoints[model,support,view]
                query = load(sample.data/item["image"],host.device)
                result = one_image(host,sample,model,donors[i],support,same,doc,query,px,q,entry,
                                   cache,lookup,j==0,fp,ledger,store,study)
                cert.put((view,),dict(view_id=view,pair_id=i,role=role,image=item["image_sha256"],
                         model=model,support=support,fingerprint=fp,**result))
                ledger.add(queries=1)
            for v in donors[i].values():
                left[v]-=1
                if not left[v]:
                    del cache[v]
            progress(f"{filename} {model} {support} {j+1}/{len(batch)} {len(store.keys)}")
        require(not cache and len(cert.keys)==2*len(batch),"coverage")
        ledger.notes(answers=digest(store.path),certificates=digest(cert.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    run(**vars(p.parse_args()))
