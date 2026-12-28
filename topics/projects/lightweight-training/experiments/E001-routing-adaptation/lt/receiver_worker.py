"""I1. Full-query teacher and three short answers per Real-IAD training image."""
from collections import Counter
from contextlib import nullcontext
import gzip
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import time

import torch

from .host import Adapter, make_slots, slot_info, tensor_hash
from .learn import evaluate, model_hash, save
from .locks import digest
from .receiver import VERSION, WARM, SIZE, OBJECTIVES, Receiver, view, view_slot, cosine_lr, kl
from .worker import SINGLES, put, dump, note, restore, snapshot, task_ce


def check(c):
    assert c["receiver"] == VERSION and c["arch"] in SIZE and c["objective"] in OBJECTIVES
    assert c["side"]==448 and c["slots"]==[0] and c["ref_k"]==[16] and c["taps"]==[16]
    assert c["deterministic"] and c["start"]==0 and c["stride"]==1 and c["seed"]==42
    assert c["require_cache"] and not set(c).intersection(
        ("feature","math_lm","mass_base","pool","resolution","tile_views","pair_mode"))
    if c.get("resume"):
        assert c["action"]=="train" and digest(c["resume"])==c["resume_sha256"]
    if c["action"]=="eval":
        assert c["panels"]==["dev1","dev2"] and c["stop"] is None and c["micro_eval"]==4
        assert c["fields"]==[*SINGLES,"binding"] and c["k"] in (16,64)
        assert c["adapter"]==f"i1_{c['arch']}_{c['objective']}"
        assert c["routes"] in (["wide","global","div"],["wide","global","div","full"])
        ckpt = Path(c["init"])
        assert ckpt.name=="step-00096.pt" and digest(ckpt)==c["init_sha256"]
        assert ckpt.parent.name in c["parents"]
        parent = json.loads((ckpt.parent/"config.json").read_bytes())
        assert parent["action"]=="train"
        check(parent)
        assert all(c[k]==parent[k] for k in ("arch","objective","model_revision","dataset_revision"))
    else:
        assert c["action"] in ("train","smoke") and c["panels"]==["warm"]
        assert list(c["manifests"].values())==[WARM] and c["routes"]==["grid","random","fps","full"]
        assert c["fields"]==list(SINGLES) and c["objects_per_step"]==8 and c["lr"]==2e-5
        assert c["stop"]==(16 if c["action"]=="smoke" else None) and "init" not in c
        assert c["k"]==256 and c["schedule_steps"]==96


def build(family,device):
    if family=="mlp":
        m = Adapter("m512")
        m.name = VERSION+"-mlp"
    else:
        m = Receiver(family)
    assert sum(p.numel() for p in m.parameters())==SIZE[family]
    assert all(p.requires_grad and p.dtype==torch.float32 for p in m.parameters())
    return m.to(device)


def bind(m,host):
    return m.bind(host.lm) if isinstance(m,Receiver) else nullcontext()


def enable(m):
    return m.enable() if isinstance(m,Receiver) else nullcontext()


def frozen_state(host):
    assert not host.model.training
    assert all(not p.requires_grad and p.grad is None for p in host.model.parameters())
    return [(id(p),p._version) for p in host.model.parameters()]


def host_fingerprint(host):
    """Bound CPU memory by hashing 64 MiB chunks of each resident host tensor."""
    h = hashlib.sha256()
    for name, tensor in sorted(host.model.state_dict().items()):
        h.update(json.dumps((name,str(tensor.dtype),tuple(tensor.shape))).encode())
        data = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
        for chunk in data.split(64 << 20):
            h.update(chunk.cpu().numpy())
    return h.hexdigest()


def make_optimizer(m,c):
    opt = torch.optim.AdamW(m.parameters(),lr=c["lr"],weight_decay=0.)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s,c["schedule_steps"]))
    return opt,sched


def predict(host,slots,questions,m=None):
    calls = getattr(m,"calls",0)
    with enable(m):
        packed = [host.pack(slots,q,m) for q in questions]
        z = host.logits(packed)
    if isinstance(m,Receiver):
        assert m.calls==calls+56
    assert z.shape==(len(questions),152064) and torch.isfinite(z).all()
    return z, list(zip(packed,questions,strict=True))


def sim_stream(rows):
    out = []
    for i,row in enumerate(rows):
        qids = [row["questions"][k]["question_id"] for k in SINGLES]
        out.append(dict(view(i,768),view_id=row["view_id"],group=row["group_id"],
                        supports=[row["support_view_ids"][0]],qids=qids))
    return out


def split_views(host,row,item):
    routes = host.images(row,[0],must_hit=True)
    whole = make_slots(routes,"full",256,[16])
    compressed = [whole[0],view_slot(routes.z,item)]
    assert [len(v["idx"]) for v in whole]==[16,256]
    assert [len(v["idx"]) for v in compressed]==[16,item["k"]]
    return whole,compressed,[row["questions"][k] for k in SINGLES]


def update_one(host,m,row,item,objective,step,audit):
    whole,compressed,qs = split_views(host,row,item)
    teach = None
    logged = {"step":step}
    if objective!="task":
        with torch.no_grad():
            teach, teacher_inputs = predict(host,whole,qs)
            logged.update(teacher=tensor_hash(teach),teacher_lengths=[len(a[0]) for a,q in teacher_inputs],
                          teacher_query=tensor_hash(whole[-1]["z"]))
            del teacher_inputs
    student, examples = predict(host,compressed,qs,m)
    ce = task_ce(student if objective!="kl" else student.detach(), examples)
    loss = ce
    if teach is not None:
        distance = kl(student,teach)
        assert torch.isfinite(distance).all() and distance.min()>-1e-4
        loss = distance if objective=="kl" else distance+ce
        logged.update(kl=distance.detach().tolist())
    assert loss.requires_grad and loss.shape==(3,)
    (loss.mean()/8).backward()
    logged.update(ce=ce.detach().tolist(), objective=loss.detach().tolist(),
                  lengths=[len(a[0]) for a,q in examples],positions=[tensor_hash(a[1]) for a,q in examples],
                  slots=slot_info(compressed))
    dump(audit,dict(**item,**logged))
    return float(ce.detach().mean()),float(loss.detach().mean())


@torch.no_grad()
def smoke_logits(host,m,example):
    whole, compressed, qs = example
    teacher = predict(host,whole,qs)[0]
    bare = predict(host,compressed,qs)[0]
    m.eval()
    adapted = predict(host,compressed,qs,m)[0]
    m.train()
    return teacher,bare,adapted


def fit(host,rows,c,out,start):
    family, objective = c["arch"],c["objective"]
    smoke = c["action"]=="smoke"
    assert len(rows)==len(set(row["group_id"] for row in rows))==(16 if smoke else 768)
    assert all(r["role"]==r["support_role"]=="train" for r in rows)
    m = build(family,host.device).train()
    opt,sched = make_optimizer(m,c)
    order = sim_stream(rows)
    put(out,"stream.json",order)
    sid = digest(out/"stream.json")
    total = len(rows)//8
    step, stats, counts = 0,[],Counter()
    versions = frozen_state(host)
    if c.get("resume"):
        from .continuation import verify
        state = torch.load(c["resume"],map_location="cpu",weights_only=False)
        restore(state,m,opt,sched)
        verify(c,out,state,m,opt,sched,order,sid)
        step = state["step"]
        assert 0<step<total
    else:
        save(out,m,opt,sched,step,sid)
    initial_step = step
    initial = model_hash(m)
    note(arch=m.name,trainable=SIZE[family],stream=sid,initial=initial,initial_step=step)
    if smoke:
        host_before = host_fingerprint(host)
        sample = split_views(host,rows[0],order[0])
        with torch.no_grad():
            detached0 = predict(host,sample[0],sample[2])[0]
    with bind(m,host), (out/"updates.jsonl").open("x") as log, gzip.open(
            out/"inputs.jsonl.gz","xt",compresslevel=1) as audit:
        if smoke:
            old = smoke_logits(host,m,sample)
            assert torch.equal(old[0],detached0) and torch.equal(old[1],old[2])
        while step<total:
            t0 = time.monotonic()
            opt.zero_grad(set_to_none=True)
            batch = order[8*step:8*(step+1)]
            ce, losses = [], []
            for item in batch:
                a,b = update_one(host,m,rows[item["i"]],item,objective,step,audit)
                ce.append(a)
                losses.append(b)
                counts[item["route"]] += 1
            grad = float(torch.nn.utils.clip_grad_norm_(m.parameters(),float("inf"),error_if_nonfinite=True))
            assert all(p.grad is not None for p in m.parameters())
            up, down = [float(torch.stack([p.grad.norm() for name,p in m.named_parameters()
                                          if key in name]).norm()) for key in ("up.","down.")]
            assert math.isfinite(grad) and grad>0 and up>0 and (step>0 or down==0.)
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            step += 1
            torch.cuda.synchronize()
            rec = dict(step=step,ce=sum(ce)/8,objective=sum(losses)/8,lr=lr,grad=grad,
                       up=up,down=down,seconds=time.monotonic()-t0,
                       peak=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-start)
            stats.append(rec)
            dump(log,rec)
            if step==1 or step%4==0:
                log.flush()
                note(**rec)
            if step in (24,48) or (smoke and step==1):
                save(out,m,opt,sched,step,sid)
            if time.monotonic()-start>=c["soft_limit"]:
                break
        save(out,m,opt,sched,step,sid)
        if smoke:
            new = smoke_logits(host,m,sample)
            assert torch.equal(old[0],new[0]) and torch.equal(old[1],new[1])
            assert not torch.equal(new[1],new[2]) and stats[-1]["down"]>0.
    assert frozen_state(host)==versions and model_hash(m)!=initial
    assert all(torch.isfinite(p).all() for p in m.parameters())
    if smoke:
        state = torch.load(out/f"step-{step:05d}.pt",map_location="cpu",weights_only=False)
        copy = build(family,host.device)
        restore(state,copy)
        assert model_hash(copy)==model_hash(m)
        with bind(copy,host):
            after = smoke_logits(host,copy,sample)
        assert all(torch.equal(x,y) for x,y in zip(new,after,strict=True))
        with torch.no_grad():
            detached1 = predict(host,sample[0],sample[2])[0]
        assert torch.equal(detached0,detached1)
        from .continuation import same
        checkpoint = torch.load(out/"step-00001.pt",map_location="cpu",weights_only=False)
        o2,s2 = make_optimizer(copy,c)
        restore(checkpoint,copy,o2,s2)
        copy.train()
        o2.zero_grad(set_to_none=True)
        with bind(copy,host):
            log = StringIO()
            for item in order[8:16]:
                update_one(host,copy,rows[item["i"]],item,objective,1,log)
            torch.nn.utils.clip_grad_norm_(copy.parameters(),float("inf"),error_if_nonfinite=True)
            o2.step()
            s2.step()
        repeated = snapshot(copy,o2,s2,2,sid)
        assert same(repeated,state), [k for k,v in repeated.items() if not same(v,state[k])]
        host_after = host_fingerprint(host)
        assert host_before==host_after and frozen_state(host)==versions
        put(out,"identity.json",dict(host_before=host_before,host_after=host_after,step_replay=True,
            teacher=tensor_hash(new[0]),initial=tensor_hash(old[2]),
            final=tensor_hash(new[2]),reload=tensor_hash(after[2]),bare=tensor_hash(new[1]),
            changed=float((new[2]-new[1]).abs().max()),frozen=True))
    return dict(complete=step==total,step=step,total_steps=total,initial_step=initial_step,stream=sid,
                arch=m.name,trainable=SIZE[family],initial_model=initial,model_hash=model_hash(m),
                mean_ce=sum(r["ce"] for r in stats)/len(stats),mean_objective=sum(r["objective"] for r in stats)/len(stats),
                training_routes=dict(counts),training_questions=len(stats)*24,
                teacher_calls=len(stats)*8 if objective!="task" else 0,frozen=True)


def run(host,rows,c,out,start):
    check(c)
    if c["action"]!="eval":
        return fit(host,rows,c,out,start)
    m = build(c["arch"],host.device)
    state = torch.load(c["init"],map_location="cpu",weights_only=False)
    restore(state,m)
    assert state["step"]==96
    parent = json.loads((Path(c["init"]).parent/"result.json").read_bytes())
    assert model_hash(m)==parent["model_hash"] and parent["stream"]==state["stream"]
    m.eval().requires_grad_(False)
    versions = frozen_state(host)
    with bind(m,host),enable(m):
        result = evaluate(host,rows,c,out,start,receiver_model=m)
    if isinstance(m,Receiver):
        assert m.calls==56*result["layouts"]
    assert frozen_state(host)==versions
    return dict(result,frozen=True,trainable=0,active_parameters=SIZE[c["arch"]])
