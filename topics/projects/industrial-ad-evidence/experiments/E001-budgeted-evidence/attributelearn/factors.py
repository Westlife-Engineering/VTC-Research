"""PF03. Restore vector length separately from direction and factor the two learnable heads."""
import copy
import json
import sys

import torch

from attentionqa.mass import group_indices
from amend.design import LETTERS
from amend.read import CAP
from attributelearn.design import partition
from attributelearn.fit import content
from attributelearn.geometry import KEYS
from attributelearn.read import weights
from common import OUT,expired,parent_file,read_jsonl,save
from engine import tensor_hash
from fruitqa.read import setup
from learnmerge.pooling import from_state
from scorecard import parents,read

FACTOR = ("row","axis","size","direction","energy")


def head_split(op):
    out = {}
    for name,other in (("row","axis"),("axis","row")):
        sub = copy.deepcopy(op)
        getattr(sub,other)[-1].requires_grad_(False)
        getattr(sub,other)[-1].weight.zero_()
        getattr(sub,other)[-1].bias.zero_()
        out[name] = sub
    return out


def cast(x):
    assert x.ndim==2 and x.shape[0]==49
    return x.float().norm(dim=-1,keepdim=True).clamp_min(1e-8)


def crossed(v,base,learned):
    g = group_indices(v.device)
    x = v.float()[g]
    a,b = cast(base),cast(learned)
    e = x.square().sum(2).mean(1,keepdim=True).sqrt()
    assert torch.all(a>1e-7) and torch.all(b>1e-7)
    arms = dict(size=base.float()*(b/a),direction=learned.float()*(a/b),energy=base.float()*(e/a))
    for name,target in (("size",b),("direction",a),("energy",e)):
        arms[name] = arms[name].to(v.dtype)
        torch.testing.assert_close(cast(arms[name]),target,atol=1e-6,rtol=.001)
    return arms


def inputs(ids,model,fold):
    k = 4+int(model=="7B")
    rid = ids[k+fold]
    h = read(rid)
    assert h["model"]==model and h["fold"]==fold and h["inputs"][:k]==ids[:k]
    cats,data,by,checks = partition(h["inputs"],model,fold,False)
    fit = weights(h["inputs"],model,fold,{q["sha256"] for q in data})
    assert h["fit_ids"]==fit
    old = {x["ticket"]:x for x in read_jsonl(parent_file(rid,"answers.jsonl"))}
    assert set(old)==set(by)
    return data,by,checks,fit["contrast"],old


@torch.inference_mode()
def main():
    model,folds = sys.argv[1:]
    ids = parents()
    assert folds in ("0","1","2","01","12","012")
    e,rd = setup(model,ids,LETTERS)
    count = 0
    with (OUT/"answers.jsonl").open("x") as file:
        for f in map(int,folds):
            data,by,checks,uid,old = inputs(ids,model,f)
            op = from_state(read(uid,"weights.json"),e.device)
            partial = head_split(op)
            for i,q in enumerate(data):
                expired()
                t,c = q["ticket"],q["category"]
                p,ts,base,ix = content(e,q,checks[t],KEYS,not i)
                v = p["visual"]
                learned,loc = op(v)
                assert tensor_hash(learned)==old[t]["arms"]["contrast"]["content"] and torch.equal(ix,loc)
                d = dict(ticket=t,digest=q["sha256"],fold=f,fit=uid,base=tensor_hash(base),
                         learned=tensor_hash(learned),ids=ix.tolist(),property={},arms={})
                arms = {a:sub(v)[0] for a,sub in partial.items()}
                arms.update(crossed(v,base,learned))
                assert tuple(arms)==FACTOR
                for a,y in dict(contrast=learned,**arms).items():
                    assert y.shape==base.shape and torch.isfinite(y).all()
                    diff,want = y.float()-base.float(),learned.float()-base.float()
                    z = (diff*want).sum()/want.square().sum()
                    similarity = (torch.nn.functional.cosine_similarity(y.float(),base.float(),dim=1))
                    magn = cast(y)/cast(base)
                    d["property"][a] = dict(proj=z.item(),sim=similarity.mean().item(),gain=magn.mean().item(),
                        spread=magn.std().item(),size=diff.norm().item()/want.norm().item(),
                        residual=(diff-want).norm().item()/want.norm().item())
                    if a=="contrast":
                        continue
                    ans = rd.run(p,list(ts.values()),y,ix,a,(1,4) if not i else (),CAP)
                    d["arms"][a] = dict(content=tensor_hash(y),answers=dict(zip(KEYS,ans,strict=True)))
                print(json.dumps(d,separators=(",",":"),allow_nan=False),file=file,flush=True)
                count += 1
                print(f,i+1,len(data),rd.calls,flush=True)
    assert rd.calls==len(FACTOR)*count
    save("summary.json",dict(inputs=ids,model=model,n=count,folds=folds,tokens=rd.ids,checks=rd.checks,
         arms=FACTOR,calls=rd.calls,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
