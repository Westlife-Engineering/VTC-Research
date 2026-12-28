"""K8. Equal-length context reference on the *training* images only.

Query activations are sampled at exactly the same 16 original coordinates in
the long and short sequences. The two 64-position passes share a suffix mask.
"""
from contextlib import ExitStack, contextmanager
import gzip
import time

import torch
from torch.nn import functional as F

from .host import make_slots, slot_info, tensor_hash
from .key_depth import DepthMode, masks
from .locks import disk
from .score_io import check
from .worker import SINGLES, dump, note

VERSION="hidden-reference-v1"
SOURCE="ab21f9814845e98d3da57fc3b77cf0af5e1b207d428dcfc2290d48397436c2e2"
TUNE="05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d"
BLOCKS=(0,6,13,27)
TARGET=13
MODES=("short","core4","open4")


def validate(c):
    check(c["action"]=="prepare" and c["hidden_reference"]==VERSION and c["label"]=="K8-ref"
          and c["init_sha256"]==SOURCE and c["arch"]=="m512" and c["require_cache"]
          and c["deterministic"] and c["seed"]==42 and c["fields"]==list(SINGLES)
          and c["start"]==0 and c["stop"] is None and c["stride"]==1 and c["side"]==448
          and c["slots"]==[0] and c["taps"]==c["ref_k"]==[16] and c["k"]==64
          and c["routes"]==["wide"] and c["panels"]==["tune"]
          and list(c["manifests"].values())==[TUNE],"K8 training-only activation cache")
    check(not any(c.get(k) for k in ("key_depth","key_share","key_access","mass_base","control",
              "feature","core_context","receiver","conditioning","budgets","menu","math_lm",
              "coordinate_edit","coordinate_cue","grid_amplify","map_factor","pool","auxiliary",
              "contrast","swap","vision_position","tile_views","resolution","hidden_delta")),
          "K8 isolated reference")


@contextmanager
def capture(layers,indices,blocks=(TARGET,)):
    """Trace only the inspection anchors. Also used on a differentiable student pass."""
    check(len(layers)==28 and indices.dtype==torch.long and indices.shape==(16,)
          and torch.all(indices.diff()>0) and int(indices[0])>=0,"K8 locations")
    outputs={}
    def hook(i):
        def save(_module,_args,out):
            h=out[0] if isinstance(out,tuple) else out
            check(i not in outputs and h.shape[0]==3 and h.ndim==3 and h.dtype==torch.bfloat16
                  and h.shape[-1]==3584 and h.shape[1]>int(indices[-1]),"K8 block output")
            outputs[i]=h.index_select(1,indices)
        return save
    with ExitStack() as stack:
        for i in blocks:
            stack.callback(layers[i].register_forward_hook(hook(i)).remove)
        yield outputs
    check(tuple(outputs)==blocks,"K8 trace incomplete")


def packed_trace(packed):
    check(len(packed)==3 and all(p[3]==packed[0][3] for p in packed),"K8 spans")
    return dict(lengths=[len(p[0]) for p in packed],spans=packed[0][3],
                embedded=[tensor_hash(p[0]) for p in packed],positions=[tensor_hash(p[1]) for p in packed])


def normalized(h):
    return F.normalize(h.float(),dim=-1,eps=1e-6)


def diagnostics(t):
    """RMS chord distance in the normalized hidden space and energy of the across-anchor mean."""
    short,core,opened=normalized(t).unbind()
    d=opened-core
    drift=core-short
    energy=lambda x:x.square().sum(-1).mean()
    directions=(d*d).sum(-1)
    check(torch.isfinite(t).all() and (t.float().norm(dim=-1)>0).all(),"K8 activations")
    return dict(effect=float(energy(d)),length_drift=float(energy(drift)),
                common=float(energy(d.mean(1,keepdim=True))),spatial=float(energy(d-d.mean(1,keepdim=True))),
                question_spread=float(energy(d-d.mean(0,keepdim=True))),
                min=float(directions.min()),max=float(directions.max()),zero=int((directions==0).sum()))


@torch.no_grad()
def example(host,base,row,repeat=False):
    routes=host.images(row,[0],must_hit=True)
    short=make_slots(routes,"wide",16,[16])
    long=make_slots(routes,"wide",64,[16])
    core=short[-1]["idx"]
    idx=long[-1]["idx"]
    loc=torch.searchsorted(idx,core)
    check((loc<64).all() and torch.equal(idx[loc],core)
          and torch.equal(short[-1]["z"],long[-1]["z"][loc])
          and torch.equal(short[0]["z"],long[0]["z"]),"K8 same raw tokens")
    questions=[row["questions"][k] for k in SINGLES]
    batch=lambda slots:[host.pack(slots,q,base) for q in questions]
    a,b=batch(short),batch(long)
    abr,bbr=packed_trace(a),packed_trace(b)
    start,end=a[0][3][-1]
    check(end-start==16 and b[0][3][-1]==(start,start+64)
          and all(len(y[0])-len(x[0])==48 for x,y in zip(a,b)),"K8 packing")
    small=torch.arange(start,end,device=idx.device)
    big=start+loc
    for x,y in zip(a,b,strict=True):
        check(torch.equal(x[0][:start],y[0][:start]) and torch.equal(x[0][end:],y[0][end+48:])
              and torch.equal(x[1],torch.cat((y[1][:,:start],y[1][:,big],y[1][:,end+48:]),1)),
              "K8 prompts or positions differ")
    packed_delta=(a[0][0][small].float()-b[0][0][big].float()).abs()
    spec,bank=masks(b,idx,core,4)
    modules=[layer.self_attn for layer in host.lm.layers]
    def forward(mode):
        with capture(host.lm.layers,small if mode=="short" else big,BLOCKS) as trace:
            if mode=="short":
                out=host.logits(a)
            else:
                with DepthMode(mode,bank).track(modules):
                    out=host.logits(b,mass=spec)
        return trace,tensor_hash(out)
    values={}
    logits={}
    for mode in MODES:
        values[mode],logits[mode]=forward(mode)
        if repeat:
            h2,z2=forward(mode)
            check(z2==logits[mode] and all(torch.equal(h2[i],values[mode][i]) for i in BLOCKS),
                  "K8 repeated pass")
    tensors={i:torch.stack([values[m][i] for m in MODES]) for i in BLOCKS}
    rec=dict(view=row["view_id"],group=row["group_id"],support=row["support_view_ids"][0],
             qids=[q["question_id"] for q in questions],short=slot_info(short),long=slot_info(long),
             short_pack=abr,long_pack=bbr,core_in_long=loc.tolist(),
             embedding_max=float(packed_delta.max()),embedding_changed=int((packed_delta!=0).sum()),
             logits=logits,masks={n:tensor_hash(t) for n,t in bank.items()},
             blocks={str(i):dict(**diagnostics(t),sha256=tensor_hash(t)) for i,t in tensors.items()},
             replay=repeat)
    return rec,tensors[TARGET].cpu()


@torch.no_grad()
def prepare(host,rows,c,out,start):
    from .learn import frozen_init, model_hash
    validate(c)
    check(len(rows)==len({r["group_id"] for r in rows})==384 and all(r["role"]=="train" for r in rows),
          "K8 tune split")
    disk(2 << 30)
    base=frozen_init(c,host).eval().requires_grad_(False)
    weights=model_hash(base)
    cache=torch.empty((384,3,3,16,3584),dtype=torch.bfloat16)
    done=0
    with gzip.open(out/"hidden.jsonl.gz","xt",compresslevel=1) as audit:
        for i,row in enumerate(rows):
            if time.monotonic()-start>=c["soft_limit"]:
                return dict(complete=False,processed=done,weights=weights)
            info,h=example(host,base,row,repeat=(i==0))
            cache[i].copy_(h)
            dump(audit,info)
            done+=1
            if done==1 or done%16==0:
                note(processed=done,elapsed=time.monotonic()-start,signal=info["blocks"][str(TARGET)]["effect"],
                     peak_bytes=torch.cuda.max_memory_allocated())
    check(done==384 and host.hits==768 and host.writes==0 and model_hash(base)==weights,
          "K8 reference coverage")
    with (out/"layer14.pt").open("xb") as f:
        torch.save(dict(version=VERSION,modes=MODES,block=TARGET,hidden=cache),f)
    return dict(complete=True,processed=done,weights=weights,model_hash=weights,
                teacher_calls=3*done+3,blocks=list(BLOCKS),modes=list(MODES),
                shape=list(cache.shape),tensor_sha256=tensor_hash(cache))
