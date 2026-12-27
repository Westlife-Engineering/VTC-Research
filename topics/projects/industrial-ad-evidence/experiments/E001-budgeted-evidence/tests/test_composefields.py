from itertools import product
import numpy as np

from composefields.design import plan,mixtures,indices
from composefields.measure import choices,diagnostic,margins,moves,pairs,rank
from queryfields.measure import analyze
from queryfields.design import KEYS
from amend.design import desired,index,spec


def test_plan_identifiers():
    labels = [dict(category="c",defect=a,where=b,order=i,ticket=f"{a}{b}{i}",image=f"{a}{b}{i}")
              for a,b,i in product(range(2),range(2),range(3))]
    for r in plan(labels,("c",)):
        z = [r[k] for k in ("target","type","side","opposite")]
        assert len(set(z))==4 and all(int(t[2])==r["rep"] for t in z)
        assert z[0][0]==z[1][0]!=z[2][0]==z[3][0]
        assert z[0][1]==z[2][1]!=z[1][1]==z[3][1]
    labels[0]["ticket"]=labels[1]["ticket"]
    try:
        plan(labels,("c",))
    except AssertionError:
        return
    raise AssertionError("duplicate ticket accepted")


def test_arithmetic():
    import torch
    for n in (64,256):
        # An additive latent code with a shared positional component.
        p = torch.arange(n,dtype=torch.float32)[:,None].repeat(1,3)
        z = [p+torch.tensor([a,b,1]) for a,b in product(range(2),repeat=2)]
        for j in range(4):
            _,a,b,c = indices(j)
            v = mixtures(z[a],z[b],z[c])
            assert torch.equal(v["add"],z[j].half())
            assert torch.equal(v["mean"],(z[0]+z[3]).half()/2)
            assert not torch.equal(v["flip"],v["add"])
            assert torch.allclose(v["flip"].float().norm(dim=1),z[j].norm(dim=1),rtol=.001)


def perfect(code):
    out = {}
    for k in KEYS:
        j = index(k,desired(k,code))
        s = [0]*4
        s[j] = 2
        s[spec(k)[3]-1-j] = -2
        out[k] = dict(raw="ABCD"[j],stop="eos",scores=s)
    return out


def test_semantic_alignment_and_foils():
    d = {k:analyze([perfect(i^x) for i in range(4)],list(range(4)))
         for x,k in enumerate(("target","type","side","opposite"))}
    d["mean"] = analyze([perfect(0)]*4,list(range(4)))
    diagnostic(d)
    for name in ("target","invert","neg"):
        for k,p in choices(d[name]).items():
            assert np.array_equal(p,d[name]["truth"][k])
        assert all(v["rank"]==1 for v in rank(d[name],np.arange(4)))
    assert all(v["rank"]==.5 for v in rank(d["mean"],np.arange(4)))
    for role in ("fields","joint"):
        t,w = margins(d["type"],role)
        assert (t>0).all() and (w<0).all()
        t,w = margins(d["side"],role)
        assert (t<0).all() and (w>0).all()


def test_quartet_pairing():
    for bit in (1,2,3):
        i,j = pairs(np.arange(72),bit)
        assert len(i)==36 and np.array_equal(i^bit,j)
        assert np.array_equal(i//4,j//4)


def test_paired_change():
    a = np.array([[1,1],[1,0],[1,0]])
    b = np.array([[0,1],[0,1],[1,1]])
    assert moves(a,b,np.ones_like(a))==dict(n=6,change=4,gain=2,loss=2,both_gain=1,both_loss=1)


def test_quartet_draws():
    from composefields.measure import draws,summarize
    idx = draws()
    assert idx.shape==(4096,18)
    assert (idx//3==np.arange(18)//3).all()
    z = np.repeat([1.,-1.],36)
    s = summarize(z,idx)
    assert s["delta"]==s["lo"]==s["hi"]==0
    assert s["products_up"]==s["products_down"]==3
    assert s["quartets_up"]==s["quartets_down"]==9


def test_synthetic_scoring():
    from collections import defaultdict
    from composefields.design import SOURCES,ARMS
    from composefields.measure import contrasts
    from composefields.score import score,totals
    from amend.panel import SETS
    codes = list(range(4))*18
    data = {k:analyze([perfect(i^(x%4)) for i in codes],codes) for x,k in enumerate(SOURCES)}
    data.update({k:analyze([perfect(i) for i in codes],codes) for k in ARMS})
    diagnostic(data)
    tab = defaultdict(list)
    score(64,data,np.repeat(list(SETS),12),tab)
    score(256,data,np.repeat(list(SETS),12),tab)
    assert all(row["hit"]==144 for row in totals(tab) if row["arm"]=="add")
    assert all(row["rank"]==1 for row in tab["signal"] if row["arm"]=="add")
    assert all(row["delta"]==0 for row in contrasts({64:data,256:data}))
