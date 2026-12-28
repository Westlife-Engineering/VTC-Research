"""J4. Pair real defects with one matched attribute. Keep inference unchanged."""
from __future__ import annotations

import gzip
import math
import time
from statistics import mean

import torch
from torch.nn import functional as F

from . import attribute_pairs as data
from .host import slot_info,tensor_hash
from .learn import frozen_init,inputs,model_hash,save,stream
from .locks import digest
from .objectives import NONE,scales
from .score_io import check
from .worker import SINGLES,dump,note,optimizer,put,task_ce

VERSION="attribute-change-v1"
LOCK="68c4d7aae3739e836cd4880eca5b788d4e64799f5b84fcacd06cc21da5acc45c"
INIT="d53e7877a51ce3116d6dcaab6c411813f9c10b0649734aa8e9e85f9f8c200ab3"
FACTORS=("raw_point","raw_change","point","change","keep")
ACTIVE={"task":(),**{name:(name,) for name in FACTORS},
        "point_keep":("point","keep"),"change_keep":("change","keep")}
FEATURES={"map":"map","peak":"ctx_peak"}
FLOOR=.25
BETA=.15


def validate(c):
    check(c["attribute_change"]==VERSION and c["action"]=="train" and c["objective"] in ACTIVE
          and c["feature"] in FEATURES.values() and c["arch"]=="m512"
          and c["init_sha256"]==INIT and c["panels"]==["j4_attribute_384"]
          and list(c["manifests"].values())==[LOCK] and c["deterministic"] and c["require_cache"]
          and c["seed"]==42 and c["start"]==0 and c["stop"] is None and c["stride"]==1
          and c["fields"]==list(SINGLES) and c["slots"]==[0] and c["ref_k"]==c["taps"]==[16]
          and c["k"]==64 and c["routes"]==["wide"] and c["side"]==448
          and c["objects_per_step"]==8 and c["lr"]==.001 and c["save_steps"]==[24,48]
          and c.get("epochs",1)==1,"J4 matched training")
    check(not any(c.get(f) for f in ("auxiliary","binding_signal","contrast","menu","core_context",
              "train_mass","w2","readout","hidden_delta","receiver","pair_mode","math_lm","pool",
              "resolution","control","conditioning","pixel_mirror","coordinate_cue","tile_views",
              "resume","budgets","split_signal","project","context_residual","context_template")),
          "J4 isolated intervention")


def bind(rows,c):
    validate(c)
    data.grouped_quartets(rows)
    order=stream(rows,c)
    for r,it in zip(rows,order,strict=True):
        for k in ("quartet_kind","quartet_id","pair_kind","pair_id","pair_batch","pair_side"):
            it[k]=r[k]
        it["parents"]=[r["questions"][k]["parent_question_id"] for k in SINGLES]
    return order


def center(z):
    check(z.ndim==2 and z.shape[0]==2 and z.shape[1] in (4,8) and torch.isfinite(z).all(),
          "J4 concrete scores")
    a=z-z.mean(dim=-1,keepdim=True)
    # Clamp before the square root for an all-tied menu.
    r2=a.square().mean()
    u=a/r2.clamp_min(FLOOR**2).sqrt()
    return a,u,float(r2.detach().sqrt())


def choices(z,t):
    check(len(t)==len(set(t))==2 and 0<=min(t)<=max(t)<z.size(1),"J4 changed truths")
    a,b=t
    loss=lambda v,y:-v.log_softmax(-1)[y]
    v=(z[0]-z[1])*.5
    point=.5*(loss(z[0],a)+loss(z[1],b))
    change=.5*(loss(v,a)+loss(-v,b))
    return point,change


def penalties(changed,target,stable):
    check(changed.shape!=stable.shape,"J4 opposite attributes")
    a,u,r=center(changed)
    _,fixed,s=center(stable)
    raw_p,raw_c=choices(a,target)
    p,c=choices(u,target)
    keep=(fixed[0]-fixed[1]).square().mean()*.25
    return dict(raw_point=raw_p,raw_change=raw_c,point=p,change=c,keep=keep),dict(r=r,s=s)


def concrete(logits,examples,field):
    offset=SINGLES.index(field)
    pair=[examples[i] for i in (offset,offset+3)]
    (e,q),(f,t)=pair
    letters=q["letters"]
    order=[q["option_ids"][l] for l in letters]
    check(letters==t["letters"] and q["prompt"]==t["prompt"] and q["option_ids"]==t["option_ids"]
          and list(e[2])==list(f[2]) and order.count(NONE)==1 and len(order)==len(set(order)),
          "J4 unmatched prompt")
    concrete=[j for j,s in enumerate(order) if s!=NONE]
    check(len(concrete)==(8 if field=="type" else 4),"J4 answer set")
    target=[concrete.index(x["target"]) for _,x in pair]
    ids=[e[2][j] for j in concrete]
    return torch.stack([logits[i,ids] for i in (offset,offset+3)]),target


def local(logits,examples,kind):
    check(kind in ("T","L") and len(logits)==len(examples)==6,"J4 visible pair")
    field="type" if kind=="T" else "loc"
    z,t=concrete(logits,examples,field)
    y,f=concrete(logits,examples,"loc" if kind=="T" else "type")
    check(f[0]==f[1] and t[0]!=t[1],"J4 changed field mismatch")
    loss,stats=penalties(z,t,y)
    # The two concrete score vectors are sufficient to audit all five terms.
    stats.update(field=field,truth=t,unchanged=f,changed=z.detach().tolist(),stable=y.detach().tolist(),
                 values={k:float(v.detach()) for k,v in loss.items()})
    return loss,stats


def batch(host,m,rows,items,c,step,*,weights=None,audit=None):
    probing=weights is None
    check(probing==(audit is None) and len(items)==8 and
          sorted(it["pair_kind"] for it in items[::2])==["L","NI","NI","T"],"J4 batch")
    if probing:
        w=m.up.weight
        grads={k:torch.zeros_like(w) for k in ("task",*FACTORS)}
    costs=[]
    amounts={k:0. for k in FACTORS}
    for i in range(0,8,2):
        first,second=items[i:i+2]
        kind=first["pair_kind"]
        check(first["pair_id"]==second["pair_id"] and first["pair_side"]==0 and second["pair_side"]==1
              and first["pair_batch"]==second["pair_batch"]==step,"J4 order")
        slots=[]
        examples=[]
        for it in (first,second):
            row=rows[it["i"]]
            r=host.images(row,[0],must_hit=True)
            visual=inputs(r,"wide",64,c,m)
            slots.append(visual)
            examples.extend((host.pack(visual,q,m),q) for q in (row["questions"][k] for k in SINGLES))
        logits=host.logits([p for p,q in examples])
        ce=task_ce(logits,examples).reshape(2,3)
        task=ce.sum()/24
        if kind!="NI":
            terms,stats=local(logits,examples,kind)
            for k in FACTORS:
                amounts[k]+=stats["values"][k]/2
        else:
            terms,stats={},None
        if probing:
            parts=[("task",task)]+[(k,x*.5) for k,x in terms.items()]
            for j,(name,part) in enumerate(parts):
                grads[name].add_(torch.autograd.grad(part,w,retain_graph=j+1<len(parts))[0])
            del part,parts
        else:
            loss=task
            if terms:
                for k in ACTIVE[c["objective"]]:
                    loss=loss+terms[k]*(.5*weights[k])
            loss.backward()
            del loss
            for j,it in enumerate((first,second)):
                e=examples[3*j:3*j+3]
                dump(audit,dict(**it,step=step,ce=ce[j].detach().tolist(),slots=slot_info(slots[j]),
                     logits=[logits[3*j+h,p[2]].detach().tolist() for h,(p,q) in enumerate(e)],
                     lengths=[len(p[0]) for p,q in e],positions=[tensor_hash(p[1]) for p,q in e],
                     pair=stats if not j else None))
        costs.extend(ce.mean(1).detach().tolist())
        del ce,logits,task,terms,examples,slots,visual
    if not probing:
        return mean(costs),amounts
    check(all(p.grad is None for p in m.parameters()),"J4 probe side effects")
    norms={k:float(v.norm()) for k,v in grads.items()}
    cos={k:float(F.cosine_similarity(v.flatten(),grads["task"].flatten(),dim=0))
         for k,v in grads.items() if k!="task"}
    check(all(math.isfinite(v) and v>0 for v in norms.values()),"J4 unusable gradient")
    return dict(batch=step,norms=norms,cos=cos,ce=mean(costs),penalties=amounts,
                gradient_sha256={k:tensor_hash(v) for k,v in grads.items()})


def train(host,rows,c,out,start):
    order=bind(rows,c)
    m=frozen_init(c,host).train()
    opt,sched=optimizer(m,c["lr"])
    trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)
    mode=c["objective"]
    init,base=model_hash(m),model_hash(m.base)
    check(trainable==(463488 if c["feature"]=="map" else 774848)
          and all(not p.requires_grad for p in m.base.parameters()),"J4 frozen base")
    versions=[p._version for p in host.model.parameters()]
    put(out,"stream.json",order)
    history=[batch(host,m,rows,order[j*8:j*8+8],c,j) for j in range(3)]
    check(init==model_hash(m),"J4 probe changed weights")
    calibration={k:scales(history,BETA,names=(k,)) for k in FACTORS}
    weights={k:v["all_weights"][k] for k,v in calibration.items()}
    put(out,"change.json",dict(version=VERSION,source=digest(__file__),init=init,base=base,trainable=trainable,
          manifest=LOCK,stream=digest(out/"stream.json"),mode=mode,active=list(ACTIVE[mode]),
          weights=weights,probe=history,calibration=calibration,floor=FLOOR,beta=BETA))
    sid=digest(out/"change.json")
    note(initial=init,trainable=trainable,mode=mode,weights=weights,stream=sid)
    save(out,m,opt,sched,0,sid)
    prefix=time.monotonic()
    updates=[]
    with (out/"updates.jsonl").open("x") as log,gzip.open(out/"inputs.jsonl.gz","xt",compresslevel=1) as audit:
        for j in range(48):
            tick=time.monotonic()
            opt.zero_grad(set_to_none=True)
            ce,amounts=batch(host,m,rows,order[8*j:8*j+8],c,j,weights=weights,audit=audit)
            grad=float(torch.nn.utils.clip_grad_norm_(m.parameters(),float("inf"),error_if_nonfinite=True))
            proj={k:float(getattr(m,k).weight.grad.norm()) for k in ("up","down","content_up","content_down")
                  if hasattr(m,k)}
            check(grad>0 and proj["up"]>0 and all(p.grad is None for p in host.model.parameters())
                  and all(p.grad is None for p in m.base.parameters()),"J4 gradients")
            lr=opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            torch.cuda.synchronize()
            step=j+1
            total=ce+sum(weights[k]*amounts[k] for k in ACTIVE[mode])
            stats=dict(step=step,ce=ce,objective=total,auxiliary=amounts,lr=lr,grad=grad,**proj,
                       seconds=time.monotonic()-tick,elapsed=time.monotonic()-start,
                       peak=torch.cuda.max_memory_allocated())
            dump(log,stats)
            updates.append(stats)
            if step==1 or step%4==0:
                note(**stats)
                log.flush()
            if step in c["save_steps"]:
                save(out,m,opt,sched,step,sid)
            if time.monotonic()-start>=c["soft_limit"]:
                break
    save(out,m,opt,sched,step,sid)
    check(versions==[p._version for p in host.model.parameters()] and base==model_hash(m.base)
          and all(torch.isfinite(p).all() for p in m.parameters())
          and host.hits==2*(step*8+24) and not host.writes,"J4 run integrity")
    return dict(complete=step==48,step=step,initial_step=0,total_steps=48,trainable=trainable,
                arch=m.name,model_hash=model_hash(m),stream=sid,base=base,initial=init,
                optimizer_s=time.monotonic()-prefix,training_routes={"wide":step*8},teacher_calls=0,
                mean_ce=mean(x["ce"] for x in updates),mean_objective=mean(x["objective"] for x in updates),
                change=mode,probe_items=24,weights=weights)
