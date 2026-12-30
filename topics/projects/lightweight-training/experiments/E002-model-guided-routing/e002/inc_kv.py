"""R9. A reusable causal cache of a full normal prefix with layer-wise key/value selection.

No query or question suffix goes into cache construction. The suffix starts at
the first vision_end. Calls use native positions and greedy generation, with a
variable prefix length per layer. This is a quality experiment, not a timer.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import torch
from torch.nn import functional as F
from torch.nn.attention.bias import causal_lower_right
from transformers.cache_utils import DynamicCache

from . import lm as engine, inc_native as native, inc_routes as routes
from .config import digest, EXP, run_dir
from .cohort import Sample
from .images import load
from .main_table import answer_record, asked_questions, grid
from .records import Store
from .runlog import Ledger, stage, tensor_digest, write_json, progress

LAYERS=tuple(range(1,29))
BLOCKS={f"w{i+1}":LAYERS[7*i:7*i+7] for i in range(4)}
SCHEDULES={"dense":LAYERS,"thin":(),**BLOCKS,
           **{"no"+k:tuple(t for t in LAYERS if t not in v) for k,v in BLOCKS.items()},
           "front":LAYERS[:14],"end":LAYERS[14:],"every4":LAYERS[::4]}


def signature(pack):
    # Positions are the same across questions but must still be checked before reuse.
    return tensor_digest(pack.embeds[:,:591]),tensor_digest(pack.pos[:,:,:591])


def construct(lm,pack):
    assert lm.n_layers==28 and not lm.text.has_sliding_layers
    assert len(pack.ref_rows)==576 and int(pack.ref_rows[0])==15 and int(pack.ref_rows[-1])==590
    assert lm.text.config._attn_implementation=="sdpa"
    inp=pack.embeds[:,:591].contiguous()
    pos=pack.pos[:,:,:591].contiguous()
    out=lm.text(inputs_embeds=inp,position_ids=pos,use_cache=True,return_dict=True)
    data=tuple((k,v) for k,v in out.past_key_values)
    assert len(data)==28
    # Compute hashes per support, never per question.
    assert all(x.shape==(1,4,591,128) and x.dtype==torch.bfloat16 for pair in data for x in pair)
    merged=torch.stack([torch.cat(pair,dim=0) for pair in data])
    assert torch.isfinite(merged).all()
    return dict(data=data,full_hash=tensor_digest(merged),prefix=signature(pack))


def choose(cache,idx,layers):
    assert tuple(sorted(set(layers)))==tuple(layers) and set(layers)<=set(LAYERS)
    assert len(idx)==64 and int(idx[0])==0 and int(idx[-1])<576 and bool((idx.diff()>0).all())
    keep=torch.cat([torch.arange(15,device=idx.device),15+idx])
    small=tuple(tuple(x.index_select(2,keep) for x in pair) for pair in cache["data"])
    return tuple(pair if i+1 in layers else small[i] for i,pair in enumerate(cache["data"]))


class Tracker(DynamicCache):
    def __init__(self,bank):
        super().__init__()
        self.calls=[]
        self.width=[k.size(2) for k,v in bank]
        for i,(k,v) in enumerate(bank):
            assert k.size()==v.size() and k.size(2) in (79,591)
            super().update(k,v,i)

    def update(self,key_states,value_states,layer_idx,cache_kwargs=None):
        step,idx=divmod(len(self.calls),28)
        n=key_states.shape[-2]
        assert idx==layer_idx
        if idx or step:
            assert n==(1 if step else self.calls[0][1])
        dst=super().update(key_states,value_states,idx,cache_kwargs)
        assert dst[0].shape==dst[1].shape and dst[0].size(2)==self.width[idx]+(self.calls[0][1] if step else n)+step
        self.calls.append((idx,n,dst[0].size(2)))
        return dst


def suffix_sdpa(query,key,value,groups,scale):
    n,w=query.size(-2),key.size(-2)
    assert w>n>1
    k=engine.repeat_kv(key,groups).contiguous()
    v=engine.repeat_kv(value,groups).contiguous()
    output=F.scaled_dot_product_attention(query.contiguous(),k,v,
                                        attn_mask=causal_lower_right(n,w),dropout_p=0.,scale=scale)
    return output.transpose(1,2).contiguous()


@contextmanager
def suffix(lm,pack,bank,check=False):
    # The standard LM.answer constructs the complete input for position checks.
    # Its text backend receives only the suffix, and the actual selected past.
    table,name=engine.ALL_ATTENTION_FUNCTIONS,engine.ATTENTION_NAME
    original=table[name]
    assert original is engine._attention and engine._REQUEST is None
    track=Tracker(bank)
    prefill=pack.embeds.shape[1]-591
    trace=dict(widths=track.width,suffix=prefill)
    called=[]
    diffs=[]
    def feed(module,args,kwargs):
        assert not args and kwargs["use_cache"] and kwargs.get("attention_mask") is None
        kwargs["attention_mask"]={"full_attention":None}
        if kwargs.get("past_key_values") is None:
            assert not track.calls and kwargs["inputs_embeds"] is pack.embeds and kwargs["position_ids"] is pack.pos
            kwargs.update(inputs_embeds=pack.embeds[:,591:].contiguous(),position_ids=pack.pos[:,:,591:].contiguous(),
                          past_key_values=track)
        else:
            assert kwargs["past_key_values"] is track and kwargs["inputs_embeds"].shape[1]==1
        return args,kwargs

    def attention(module,query,key,value,attention_mask=None,dropout=0.,scaling=None,**kwargs):
        idx=len(called)
        assert module.layer_idx==idx and not dropout and attention_mask is None
        assert query.size(2)==prefill and key.size(2)==value.size(2)==track.width[idx]+prefill
        out=suffix_sdpa(query,key,value,module.num_key_value_groups,scaling)
        if check:
            # Independently mask a native square causal SDPA at the same indices.
            full=F.pad(query,(0,0,track.width[idx],0))
            gold=engine.sdpa_attention_forward(module,full,key,value,None,0.,scaling,True)[0][:,-prefill:]
            diffs.append(torch.stack([(out.float()-gold.float()).abs().max(),gold.float().abs().max()]))
        called.append(idx)
        return out,None

    hook=lm.text.register_forward_pre_hook(feed,with_kwargs=True)
    table[name]=attention
    try:
        yield trace
        assert called==list(range(28)) and len(track.calls)%28==0 and track.calls[0][1]==prefill
        trace["steps"]=len(track.calls)//28
        trace["last_widths"]=[r[-1] for r in track.calls[-28:]]
        if check:
            delta=torch.stack(diffs)
            trace["square_absolute_relative"]=[float(delta[:,0].max()),float((delta[:,0]/delta[:,1]).max())]
            assert torch.isfinite(delta).all() and trace["square_absolute_relative"][1]<.01
    finally:
        hook.remove()
        table[name]=original


def check(row):
    trace=row["selection"]["kv"]
    prefix,arm=row["arm"].split(".")
    widths=[591 if i in SCHEDULES[arm] else 79 for i in LAYERS]
    assert prefix=="kv24" and widths==trace["widths"] and len(trace["full_hash"])==64
    assert row["input"]["length"]==trace["suffix"]+591 and trace["steps"]==row["answer"]["steps"]
    assert trace["last_widths"]==[w+trace["suffix"]+trace["steps"]-1 for w in widths]
    assert row["input"]["rows_ref"]==576 and row["input"]["rows_query"]==24 and row["answer"]["decode_ok"]
    assert trace["sparse_anchors"]==[i*24+j for i in range(0,24,3) for j in range(0,24,3)]


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    root,src=run_dir(),args.source.resolve(strict=True)
    assert not root.is_relative_to(src) and args.pairs.resolve()==root/"pairs.json"
    ids=json.loads(args.pairs.read_text())
    sample=Sample(src)
    lookup={p["pair_id"]:p for p in sample.pairs}
    sup=args.support
    assert not args.shift and not args.witness
    variant="base" if sup=="R1" else "r2"
    assert ids and len(set(ids))==len(ids) and set(ids)<=set(lookup)
    assert args.arms and len(set(args.arms))==len(args.arms)
    assert set(args.arms)<={"kv24."+a for a in SCHEDULES}
    meta=dict(source=str(src),manifest=sample.manifest_sha256,pairs_sha=digest(args.pairs),
              module=digest(native.__file__),routes=digest(__file__),pilot=digest(EXP/"pilot.json"),
              arms=args.arms,kinds=args.kinds,support=sup,shift=False,schedules=SCHEDULES)
    write_json(root/"provenance/native.json",meta)
    sig=digest(root/"provenance/native.json")
    ledger=Ledger("inc-kv",run=root,extra=dict(fingerprint=sig))
    store=Store(root/"answers/native.jsonl")
    expected={(a,variant,q["question_id"]) for q in sample.questions if q["pair_id"] in ids
              and q["kind"] in args.kinds for a in args.arms}
    for row in store.all():
        assert row["fingerprint"]==sig and tuple(row["key"]) in expected
        check(row)
    with stage(ledger,pairs=len(ids),previous=len(store.keys)):
        host=QwenHost()
        lm=host.lm
        for j,pid in enumerate(ids):
            pair=lookup[pid]
            refid=pair["support"][sup]
            ref=host.features(*load(sample.support_image(refid),host.device))
            ledger.add(ref_vision=1)
            cache=None
            for side,item in sample.sides(pair):
                x,fp=native.load_query(host,sample,item,sup,ref,refid,ledger,args.cache)
                spec=routes.route("late24.full",x,ref["z"],item["resized_sha256"])
                idx=torch.arange(576,device=host.device).reshape(24,24)[::3,::3].flatten()
                old=spec[-1]
                old.update(row_hashes=native.identity(spec),support=sup,support_view_id=refid,
                           source=str(fp),source_hash=digest(fp))
                for q in asked_questions(sample,item,"base"):
                    if q["kind"] not in args.kinds:
                        continue
                    full=lm.ids_for(lm.template(q["body"]),[576,576])
                    pos=lm.positions(full,grid(host.device))
                    pack=native.assemble(host,q,full,pos,spec)
                    if cache is None:
                        cache=construct(lm,pack)
                        ledger.add(prefix=1,prefix_tokens=591)
                    assert signature(pack)==cache["prefix"]
                    meta0=dict(old,pos_sha256=tensor_digest(pack.pos),template_sha256=tensor_digest(full))
                    marker=(j==0 and side=="normal" and q["kind"]==args.kinds[0])
                    for a in args.arms:
                        key=(a,variant,q["question_id"])
                        if store.has(*key):
                            continue
                        schedule=SCHEDULES[a.split(".")[1]]
                        bank=choose(cache,idx,schedule)
                        sel=dict(meta0)
                        with suffix(lm,pack,bank,check=marker) as info:
                            rec=answer_record(lm,pack,q,sel,variant,sup)
                        info.update(full_hash=cache["full_hash"],sparse_anchors=idx.tolist(),
                                    prefix_sha256=list(cache["prefix"]))
                        sel["kv"]=info
                        rec.update(arm=a,fingerprint=sig,test="inc-kv")
                        check(rec)
                        if marker and a==args.arms[0]:
                            with suffix(lm,pack,choose(cache,idx,schedule)) as test:
                                replay=answer_record(lm,pack,q,meta0,variant,sup)
                            assert native.same(replay,rec) and info["last_widths"]==test["last_widths"]
                            stock=answer_record(lm,pack,q,meta0,variant,sup)
                            write_json(root/"acceptance/kv.json",dict(passed=True,arm=a,stock=stock,replay=replay))
                            ledger.add(witness=2,witness_generated=stock["answer"]["steps"]+replay["answer"]["steps"])
                        store.put(key,rec)
                        ledger.add(records=1,generations=1,generated_tokens=rec["answer"]["steps"],
                                   suffix_tokens=info["suffix"],prefix_kv_access=sum(info["widths"]))
            progress(f"kv {j+1}/{len(ids)} {pid} {len(store.keys)}/{len(expected)}",run=root)
        assert store.keys==expected
        ledger.notes(expected=len(expected),answers_sha=digest(store.path))


if __name__=="__main__":
    run(native.arguments())
