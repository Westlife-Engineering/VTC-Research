"""NU01. Distill full-width suffix states on Real-IAD trainfit normal images alone."""
import json
import random
import sys
import time

import torch
from torch.nn import functional as F

from attentionqa.mass import representation,bias
from common import OUT, PRODUCTS, EXPAND, product_rows, expired, save, sha
from engine import Engine,tensor_hash
from learnmerge.pooling import Fusion,from_state
from multitask.precision import recover
from roles.data import load_rgb
from scorecard import parents,table

TASKS = ("Briefly describe this product and its visible parts.",
         "What materials and surface textures do you see?",
         "How are the main parts of this object arranged?")
DEPTHS = (8,20,36)
SEED = 47031
TRAIN = PRODUCTS+EXPAND[:2]
DEV = EXPAND[2:]
EPOCHS = 4


def select():
    cohorts = {}
    for product in TRAIN+DEV:
        data = product_rows(product,"trainfit",("trainfit",))["trainfit"]
        assert len(data)==16 and all(x["official_pool"]=="train" and not x["label"] and
                                     x["cohort"]!="transfer" for x in data)
        cohorts[product] = data
    for key in ("id","file_sha256","rgb_sha256","group"):
        groups = [r[key] for a in cohorts.values() for r in a]
        assert len(set(groups))==len(groups)
    return cohorts


def order():
    rng = random.Random(SEED)
    result = []
    for epoch in range(EPOCHS):
        entries = []
        for p in TRAIN:
            ix = list(range(16))
            rng.shuffle(ix)
            for j in range(0,16,2):
                entries.append((epoch,p,epoch%2,ix[j:j+2]))
        rng.shuffle(entries)
        result.extend(entries)
    return result


@torch.no_grad()
def template(e,image,question):
    p = e.inputs(image,392,question)
    pre,n = p["prefix"],p["n"]
    assert pre==15 and n==196
    pos,_ = e.model.get_rope_index(p["ids"],p["grid"],attention_mask=p["mask"])
    z = e.model.get_input_embeddings()(p["ids"])
    return dict(ids=p["ids"],before=z[:,:pre],after=z[:,pre+n:],pos=pos,pre=pre)


def forward(e,t,v,arm,op=None):
    b,n,d = v.shape
    assert n==196 and d==e.width
    if op is None:
        assert arm=="full"
        y,idx = v,torch.arange(n,device=v.device)
    else:
        assert arm in ("mean","both")
        y,idx = op(v)
    k = len(idx)
    pos,pre = t["pos"],t["pre"]
    coords = torch.cat((pos[:,:,:pre],pos[:,:,pre:pre+n].index_select(2,idx),pos[:,:,pre+n:]),2)
    x = torch.cat((t["before"].expand(b,-1,-1),y,t["after"].expand(b,-1,-1)),1)
    pad = torch.ones(x.shape[:2],device=v.device,dtype=torch.long)
    att = bias(arm,pre,k,pad,x.dtype) if arm=="both" else pad
    outputs = e.lm(inputs_embeds=x,position_ids=coords.expand(-1,b,-1),attention_mask=att,
                   use_cache=False,output_hidden_states=True)
    z = torch.stack([outputs.hidden_states[layer][:,pre+k:] for layer in DEPTHS],1).float()
    assert z.shape==(b,len(DEPTHS),t["after"].size(1),d) and torch.isfinite(z).all()
    return F.normalize(z,dim=-1)


def error(student,teacher):
    """Squared distances of normalized text states and of their differences between images."""
    delta = student-teacher
    assert student.shape==teacher.shape and len(delta)%2==0
    direct = delta.square().sum(-1).mean(2)
    paired = (delta[0::2]-delta[1::2]).square().sum(-1).mean(2)
    return direct,paired


def objective(student,teacher,loss):
    direct,pair = error(student,teacher)
    # Sum over channels after unit-length normalization, then average over suffix and depth.
    if loss=="state":
        return direct.mean()
    assert loss=="change"
    return pair.mean()/2


def prepare(e,smoke):
    groups = select()
    templates,rows = [],[]
    data = {}
    for product in TRAIN+DEV:
        if smoke and product not in (TRAIN[0],DEV[0]):
            continue
        features = []
        for row in groups[product][:(2 if smoke else 16)]:
            expired()
            im = load_rgb(row)
            if not templates:
                templates = [template(e,im,t) for t in TASKS]
            with torch.inference_mode():
                p = e.prepare(im,392,taps=(16,),prompt=TASKS[0])
                fix = recover(e,p)
            x = p["visual"].clone()
            t = templates[0]
            assert torch.equal(t["ids"],p["ids"]) and torch.equal(t["pos"],p["pos"])
            assert torch.equal(t["before"],p["before"]) and torch.equal(t["after"],p["after"])
            assert torch.isfinite(x).all() and not torch.is_inference(x)
            features.append(x)
            rows.append(dict(product=product,uid=row["id"],file=row["file_sha256"],pixels=row["rgb_sha256"],
                             visual=tensor_hash(x),repair=fix,role="fit" if product in TRAIN else "check"))
        data[product] = torch.stack(features)
    save("inputs.json",rows)
    return data,templates


@torch.no_grad()
def measure(e,op,data,templates,arm,baseline):
    records = []
    for p in DEV:
        if p not in data:
            continue
        for t,q in enumerate(templates):
            stats = []
            for x in data[p].split(2):
                expired()
                ref = forward(e,q,x,"full")
                a = error(forward(e,q,x,arm,op),ref)
                b = error(forward(e,q,x,arm,baseline),ref)
                c = error(torch.zeros_like(ref),ref)
                stats.append(torch.stack([a[0].mean(0),a[1].mean(0),b[0].mean(0),b[1].mean(0),c[1].mean(0)]))
            values = torch.stack(stats).mean(0)
            assert torch.isfinite(values).all()
            for name,v in list(zip(DEPTHS,values.T,strict=True))+[("avg",values.mean(1))]:
                x,y,r,s,spread = v.tolist()
                records.append(dict(product=p,prompt=t,seen_prompt=t<2,read=arm,n=len(data[p]),depth=name,
                        state=x,change=y,before=r,before_change=s,teacher_change=spread,
                        ratio=x/r,ratio_change=y/s))
    return records


def main():
    arm,loss,run = sys.argv[1:]
    assert arm in ("mean","both") and loss in ("state","change") and run in ("smoke","train")
    smoke = run=="smoke"
    t0 = time.monotonic()
    e = Engine()
    e.model.requires_grad_(False)
    assert not e.model.training and not any(p.requires_grad for p in e.model.parameters())
    torch.manual_seed(SEED)
    op = Fusion().to(e.device)
    baseline = Fusion().to(e.device).eval().requires_grad_(False)
    data,ts = prepare(e,smoke)
    print("features",list(data),round(time.monotonic()-t0,2))
    for v in data.values():
        a,idx = op(v)
        for i,x in enumerate(v):
            ref,ix = representation(x,"mean")
            assert torch.equal(a[i],ref) and torch.equal(idx,ix)
    seq = order() if not smoke else [(0,TRAIN[0],0,[0,1]),(1,TRAIN[0],1,[0,1])]
    optim = torch.optim.AdamW(op.parameters(),lr=.008,weight_decay=.001)
    curve = []
    for step,(epoch,p,t,ix) in enumerate(seq):
        expired()
        assert p in TRAIN and t<2
        x = data[p][ix]
        with torch.no_grad():
            ref = forward(e,ts[t],x,"full")
        optim.zero_grad(set_to_none=True)
        pred = forward(e,ts[t],x,arm,op)
        value = objective(pred,ref,loss)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(op.parameters(),1,error_if_nonfinite=True)
        assert norm>0 and all(param.grad is not None for param in op.parameters())
        optim.step()
        curve.append(dict(step=step,epoch=epoch,product=p,prompt=t,loss=value.item(),grad=norm.item()))
        if not step%16:
            print(step,round(value.item(),6),round(norm.item(),6),round(time.monotonic()-t0,2))
    table("train.csv",curve)
    state = {k:t.tolist() for k,t in op.state_dict().items()}
    save("weights.json",state)
    reloaded = from_state(json.loads((OUT/"weights.json").read_bytes()),e.device)
    with torch.no_grad():
        v = next(iter(data.values()))
        p = op(v)[0]
        assert torch.equal(p,reloaded(v)[0]) and not torch.equal(p,baseline(v)[0])
    assert all(p.grad is None for p in e.model.parameters())
    report = measure(e,reloaded,data,ts,arm,baseline)
    table("transfer.csv",report)
    print("checked",len(report),round(time.monotonic()-t0,2))
    save("summary.json",dict(inputs=parents(),arm=arm,loss=loss,run=run,steps=len(seq),
        parameters=sum(p.numel() for p in op.parameters()),model="3B",seed=SEED,tasks=TASKS,
        prompts=[t["ids"].tolist()[0] for t in ts],depths=DEPTHS,fit=TRAIN,check=DEV,counts={k:len(v) for k,v in data.items()},
        sequence=seq,weight_sha=sha((OUT/"weights.json").read_bytes()),input_sha=sha((OUT/"inputs.json").read_bytes()),
        peak=torch.cuda.max_memory_allocated(),reloaded=True,initial_mean=True))


if __name__=="__main__":
    main()
