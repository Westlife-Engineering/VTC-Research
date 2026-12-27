"""PF01. Product-held-out contrasts, repeated on the identical data stream in every arm."""
from itertools import product
import random

import torch
from torch.nn import functional as F

from amend.panel import SETS
from attributelearn.geometry import SPLITS,target
from common import sha,parent_file,read_jsonl
from scorecard import read

LOSSES = ("point","contrast","selective","teacher")
FIELDS = ("kind","where")
SEED = 47031
EPOCHS = 2
KEYS_FIT = tuple(a+str(j) for j in (0,1) for a in FIELDS)


def schedule(fold):
    assert fold in (0,1,2)
    rng = random.Random(SEED)
    train = [c for c in SETS if c not in SPLITS[fold]]
    out = []
    for epoch in range(EPOCHS):
        todo = []
        for c,field,j in product(train,FIELDS,(0,1)):
            axes = list(product((0,1),repeat=2))
            ix = {key:rng.sample(range(3),3) for key in axes}
            cross = [(target(y,w,field),ix[y,w][0]) for y,w in axes]
            todo.append((epoch,c,field,j,"cross",cross))
            for w in (0,1):
                same = [(target(y,w,field),ix[y,w][1+k]) for y,k in axes]
                todo.append((epoch,c,field,j,"same"+str(w),same))
        rng.shuffle(todo)
        out.extend(todo)
    assert len(out)==96
    return out


def objective(d,name,teacher=None):
    """d[y,k] is semantic option 0 minus semantic option 1. The two rows have opposite truth."""
    assert name in LOSSES and d.shape==(2,2)
    delta = (d[0]-d[1])/2
    if name=="point":
        return F.softplus(torch.cat([-d[0],d[1]])).mean()
    if name=="teacher":
        assert teacher.shape==d.shape and not teacher.requires_grad
        return F.smooth_l1_loss(delta,(teacher[0]-teacher[1])/2)
    z = F.softplus(-delta).mean()
    if name=="selective":
        z = z+.15*F.smooth_l1_loss(d[:,0],d[:,1])
    return z


def partition(ids,model,fold,train):
    assert model in ("3B","7B") and fold in range(3)
    first = read(ids[0])
    orig = first["inputs"]
    k = 1 if model=="3B" else 2
    of = ids[k:k+3]
    assert of==[orig[0],*orig[2*k-1:2*k+1]]
    p = parent_file(ids[0],"folds.jsonl")
    assert sha(p.read_bytes())==first["rows"] and first["folds"]==[list(t) for t in SPLITS]
    rows = read_jsonl(p)
    assert len(rows)==len({r["digest"] for r in rows})==len({r["ticket"] for r in rows})==72
    cats = tuple(c for c in SETS if (c in SPLITS[fold])!=train)
    subset = [x for x in rows if (x["fold"]==fold)!=train]
    assert len(subset)==12*len(cats) and {x["category"] for x in subset}==set(cats)
    by = {x["ticket"]:x for x in subset}
    assert len({(x["category"],x["code"],x["rep"]) for x in subset})==len(subset)
    data = []
    for q in read_jsonl(parent_file(of[0],"queries.jsonl")):
        if q["ticket"] in by:
            x = by[q["ticket"]]
            assert q["sha256"]==x["digest"] and q["category"]==x["category"]
            data.append(q)
    assert len(data)==len(by) and {q["ticket"] for q in data}==set(by)
    # Read no labels or responses from OF for model fitting. Only content, position and template receipts.
    checks = {}
    for r in of[1:]:
        assert read(r)["model"]==model and read(r)["inputs"][0]==of[0]
        for x in read_jsonl(parent_file(r,"edits.jsonl")):
            t = x["ticket"]
            if t in by:
                assert x["image"]==by[t]["digest"] and t not in checks
                checks[t] = dict(template=x["template"],full=x["arms"]["full"]["content"],
                    mean=x["arms"]["mean"]["content"],ids=x["arms"]["mean"]["ids"])
    assert set(checks)==set(by)
    return cats,data,by,checks
