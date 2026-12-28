"""J1 paired prompts. Calibrate at the frozen initial state, never on development labels."""
import math

import torch
from torch.nn import functional as F

from . import menu_train
from .locks import digest
from .objectives import SINGLES, scales


def bind(rows, order, c):
    mode = c["menu"]
    assert mode in ("same","rotate","semantic","letter")
    assert c["action"]=="train" and c["fields"]==SINGLES and c["panels"]==["tune"]
    assert c["slots"]==[0] and c["ref_k"]==[16] and c["routes"]==["wide"] and c["k"]==64
    assert c["feature"]=="map" and not any(c.get(k) for k in
        ("train_mass","auxiliary","control","pool","pair_mode","budgets","context_control"))
    assert len(rows)==len(order)==384 and c["objects_per_step"]==8
    ids=set()
    for item in order:
        questions=rows[item["i"]]["questions"]
        assert item["qids"]==[questions[f]["question_id"] for f in SINGLES]
        alt=[menu_train.second(questions[f],f,same=mode=="same") for f in SINGLES]
        item["qids"] += [q["question_id"] for q in alt]
        item.update(menu=mode,second_shift=[q["order_shift"] for q in alt])
        ids.update(item["qids"])
    assert len(ids)==6*len(rows)


def extend(host, slots, m, examples, item):
    assert len(examples)==3
    second=[menu_train.second(q,f,same=item["menu"]=="same")
            for f,(_,q) in zip(SINGLES,examples,strict=True)]
    examples += [(host.pack(slots,q,m),q) for q in second]
    assert [q["question_id"] for _,q in examples]==item["qids"]
    for (p,_),(o,_) in zip(examples[:3],examples[3:],strict=True):
        assert p[0].shape==o[0].shape and torch.equal(p[1],o[1])


def probe(host, m, rows, order, c):
    from .learn import inputs
    mode=c["menu"]
    assert mode in ("semantic","letter")
    history=[]
    w=m.up.weight
    n=c["objects_per_step"]
    for b in range(3):
        grads={k:torch.zeros_like(w) for k in ("task",mode)}
        for item in order[b*n:(b+1)*n]:
            row=rows[item["i"]]
            routes=host.images(row,c["slots"],must_hit=True)
            slots=inputs(routes,item["route"],item["k"],c,m)
            ex=[(host.pack(slots,row["questions"][f],m),row["questions"][f]) for f in SINGLES]
            extend(host,slots,m,ex,item)
            logits=host.logits([p for p,_ in ex])
            ce, penalty=menu_train.loss(logits,ex[:3],ex[3:],mode)
            grads["task"].add_(torch.autograd.grad(ce/n,w,retain_graph=True)[0])
            grads[mode].add_(torch.autograd.grad(penalty/n,w)[0])
            del logits,ce,penalty,ex,slots
        assert all(p.grad is None for p in m.parameters())
        norms={k:float(v.norm()) for k,v in grads.items()}
        assert all(math.isfinite(v) and v>0 for v in norms.values())
        cos=F.cosine_similarity(grads["task"].flatten(),grads[mode].flatten(),dim=0)
        history.append(dict(batch=b,norms=norms,cosine=float(cos)))
    return history


def prepare(host,m,rows,order,c,out,exposure):
    from .learn import model_hash
    from .worker import note,put
    mode=c["menu"]
    initial=model_hash(m)
    weight=0.
    rec=dict(mode=mode,stream=exposure,initial=initial,source=digest(__file__),
             operator=digest(menu_train.__file__),lr=c["lr"],gradients=[])
    if mode in ("semantic","letter"):
        rec["gradients"]=probe(host,m,rows,order,c)
        rec.update(scales(rec["gradients"],c["menu_beta"],names=(mode,)))
        weight=rec["all_weights"][mode]
    assert initial==model_hash(m)
    put(out,"menu.json",dict(**rec,weight=weight))
    note(menu=mode,weight=weight,probe_batches=len(rec["gradients"]))
    return weight,digest(out/"menu.json")


def update(logits, examples, losses, mode, weight):
    ce,penalty=menu_train.loss(logits,examples[:3],examples[3:],mode)
    assert torch.allclose(ce.detach(),losses.detach().mean())
    assert 0 <= weight <= 1 and (weight>0)==(mode in ("semantic","letter"))
    value=ce+weight*penalty
    return value,dict(objective=float(value.detach()),penalty=float(penalty.detach()))

