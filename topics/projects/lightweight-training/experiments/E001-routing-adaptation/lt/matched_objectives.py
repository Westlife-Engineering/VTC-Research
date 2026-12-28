"""J2. Compare two independent answers to identical prompts, with matched image-level CE."""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F

from .locks import digest
from .matched_train import grouped_pairs
from .objectives import scales, SINGLES

LOCK="bd095af6457b287b9d9c438800ef870d078ba6ff3ef3ec21cecd454fb444b8f8"
COUNTS={"VV":2,"VN":3,"VI":3,"NI":0}
MODES=("task","point","difference","weak")


def bind(rows,order,c):
    assert c["contrast"] in MODES and c["action"]=="train" and c["panels"]==["j2_matched_384"]
    assert c["fields"]==SINGLES and c["slots"]==[0] and c["ref_k"]==[16]
    assert c["objects_per_step"]==8 and c["k"]==64 and c["routes"]==["wide"] and len(order)==384
    assert c["feature"] in ("map","ctx_peak") and c["require_cache"]
    assert list(c["manifests"].values())==[LOCK]
    assert not any(k in c for k in ("auxiliary","menu","train_mass","pair_mode","pool","control","budgets"))
    grouped_pairs(rows)
    for i,(row,item) in enumerate(zip(rows,order,strict=True)):
        assert item["i"]==i and row["view_id"]==item["view_id"]
        item.update(pair_id=row["pair_id"],pair_kind=row["pair_kind"],pair_side=row["pair_side"],
                    parents=[row["questions"][f]["parent_question_id"] for f in SINGLES])


def terms(x,y,mode):
    """x and y are own-minus-foil logits on opposite images. Higher is better for both."""
    if mode=="point":
        return (F.softplus(-x)+F.softplus(-y))/2
    if mode=="difference":
        return F.softplus(-(x+y)/2)
    if mode=="weak":
        return F.softplus(torch.logaddexp(-x,-y)-math.log(2.))
    if mode=="task":
        return x.new_zeros(())
    raise ValueError("unknown contrast")


def preferences(logits,examples,kind,mode):
    if logits.shape[0]!=6 or len(examples)!=6 or kind not in COUNTS:
        raise ValueError("expected one matched pair, two triplets")
    margins={}
    penalties=[]
    for f,i in zip(SINGLES,range(3),strict=True):
        (p,a),(q,b)=examples[i],examples[i+3]
        if (a["prompt"]!=b["prompt"] or a["option_ids"]!=b["option_ids"] or
                list(p[2])!=list(q[2]) or a["question_id"]==b["question_id"]):
            raise ValueError("pair menu mismatch")
        if a["semantic_answer"]==b["semantic_answer"]:
            continue
        own,other=p[2][a["target"]],p[2][b["target"]]
        assert own!=other
        x=logits[i,own]-logits[i,other]
        y=logits[i+3,other]-logits[i+3,own]
        margins[f]=[float(x.detach()),float(y.detach())]
        penalties.append(terms(x,y,mode))
    assert len(penalties)==COUNTS[kind]
    return (torch.stack(penalties).sum() if penalties else logits.new_zeros(())),margins


def batch(host,m,rows,items,c,step,*,scale=None,audit=None):
    from .learn import inputs
    from .host import slot_info
    from .worker import dump,task_ce
    mode=c["contrast"]
    probing=scale is None
    assert (probing and mode!="task" and audit is None) or (not probing and audit is not None)
    assert len(items)==8 and {s["pair_kind"] for s in items}==set(COUNTS)
    if probing:
        w=m.up.weight
        gradients={"task":torch.zeros_like(w),mode:torch.zeros_like(w)}
    ce_values=[]
    penalty=0.
    count=0
    for i in range(0,8,2):
        a,b=items[i:i+2]
        assert a["pair_id"]==b["pair_id"] and a["pair_side"]==0 and b["pair_side"]==1
        ex,views=[],[]
        for it in (a,b):
            row=rows[it["i"]]
            assert row["pair_batch"]==step
            routes=host.images(row,c["slots"],must_hit=True)
            slots=inputs(routes,it["route"],it["k"],c,m)
            views.append(slots)
            for f in SINGLES:
                q=row["questions"][f]
                ex.append((host.pack(slots,q,m),q))
        # Batch only, never concatenate the two photographs in a request.
        logits=host.logits([p for p,q in ex])
        ce=task_ce(logits,ex).reshape(2,3)
        task=ce.mean(1).sum()/8
        aux,margins=preferences(logits,ex,a["pair_kind"],mode)
        # Every update contains exactly 8 changed fields across 4 pairs.
        aux=aux/8
        if probing:
            gradients["task"].add_(torch.autograd.grad(task,w,retain_graph=bool(margins))[0])
            if margins:
                gradients[mode].add_(torch.autograd.grad(aux,w)[0])
        else:
            (task+scale*aux).backward()
            for j,it in enumerate((a,b)):
                lengths=[len(p[0]) for p,_ in ex[j*3:j*3+3]]
                dump(audit,dict(**it,step=step,lengths=lengths,ce=ce[j].detach().tolist(),
                                 slots=slot_info(views[j]),pair_margins=margins,
                                 contrast=mode,contribution=float(aux.detach()) if j==0 else 0.))
        count+=len(margins)
        penalty+=float(aux.detach())
        ce_values+=ce.mean(1).detach().tolist()
        del task,aux,logits,ce,ex,views,slots
    assert count==8 and len(ce_values)==8
    if not probing:
        return ce_values,penalty
    assert all(p.grad is None for p in m.parameters())
    norms={k:float(v.norm()) for k,v in gradients.items()}
    assert all(math.isfinite(v) and v>0 for v in norms.values())
    cos=F.cosine_similarity(gradients["task"].flatten(),gradients[mode].flatten(),dim=0)
    return dict(batch=step,norms=norms,cosine=float(cos))


def prepare(host,m,rows,order,c,out,exposure):
    from .learn import model_hash
    from .worker import note,put
    init=model_hash(m)
    mode=c["contrast"]
    scale=0.
    rec=dict(mode=mode,initial=init,stream=exposure,manifest=LOCK,lr=c["lr"],source=digest(__file__),
             gradients=[])
    if mode!="task":
        rec["gradients"]=[batch(host,m,rows,order[i*8:i*8+8],c,i) for i in range(3)]
        rec.update(scales(rec["gradients"],c["contrast_beta"],names=(mode,)))
        scale=rec["all_weights"][mode]
    assert model_hash(m)==init
    put(out,"contrast.json",dict(**rec,weight=scale))
    note(contrast=mode,weight=scale,probe_batches=len(rec["gradients"]))
    return scale,digest(out/"contrast.json")
