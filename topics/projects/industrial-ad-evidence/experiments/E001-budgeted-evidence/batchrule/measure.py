"""Keep changing the picture, changing just its label and changing a rule's polarity separate."""
from itertools import product
import numpy as np

from batchrule.design import CAP,FACTORS,LETTERS,PRESENT,code

TRANSITIONS = {
    "change_photo": (1,0,0,0),
    "change_label": (1,0,1,0),
    "reverse_codes": (0,1,0,0),
    "reverse_order": (0,0,0,1),
}


def answer(z,period=True):
    assert len(z["scores"])==2 and np.isfinite(z["scores"]).all() and 0<len(z["tokens"])<=CAP
    assert (z["tokens"][-1] in (151643,151645))==(z["stop"]=="eos")
    a = z["raw"].strip()
    if period:
        a = a.removesuffix(".")
    return a if a in LETTERS and z["stop"]=="eos" else ""


def expected(q,f):
    r,j,t,o = f
    return LETTERS[r^int(q[-1])] if q.startswith("rule") else code(q,r,j)


def stratum(q):
    return "rule" if q.startswith("rule") else "change" if q in PRESENT else "fixed"


def record(q,obs):
    assert set(obs)==set(FACTORS)
    rows = {}
    for f,v in obs.items():
        y = expected(q,f)
        p = answer(v)
        gap = (v["scores"][0]-v["scores"][1])*(1 if y=="A" else -1)
        rows[f] = dict(truth=y,pred=p,valid=int(bool(p)),bare=int(answer(v,False)==y),
                       hit=int(p==y),letter_a=int(p=="A"),margin=gap,tokens=len(v["tokens"]))
    return rows


def linked(rows,delta):
    pairs = []
    for f in FACTORS:
        g = tuple(p^q for p,q in zip(f,delta,strict=True))
        if g<=f:
            continue
        a,b = rows[f],rows[g]
        flip = a["truth"]!=b["truth"]
        sig = (a["margin"]+b["margin"])*.5
        valid = int(a["valid"] and b["valid"])
        pairs.append(dict(flip=int(flip),valid=valid,both=a["hit"]*b["hit"],neither=(1-a["hit"])*(1-b["hit"]),
              change=int(valid and a["pred"]!=b["pred"]),signal=sig,direction=int(sig>0),tie=int(sig==0),
              strong=int(min(a["margin"],b["margin"])>.125)))
    assert len(pairs)==8 and len({u["flip"] for u in pairs})==1
    return pairs


def score(samples):
    assert samples
    raw,linkage,factors = [],[],[]
    arms = list(samples[0]["obs"])
    assert all(list(z["obs"])==arms for z in samples)
    for arm in arms:
        for k in ("rule","change","fixed"):
            obs = [(z,record(z["q"],z["obs"][arm])) for z in samples if stratum(z["q"])==k]
            if not obs:
                continue
            meta = dict(arm=arm,group=k,units=len(obs))
            answers = [t[g] for u,t in obs for g in FACTORS]
            raw.append(dict(**meta,n=len(answers),**{key:sum(v[key] for v in answers)
                            for key in ("valid","bare","hit","letter_a","tokens")},
                            margin=np.mean([x["margin"] for x in answers]),
                            all_variants=sum(all(b["hit"] for b in t.values()) for u,t in obs),
                            all_sites_codes=sum(all(t[r,j,h,o]["hit"] for r,j in product(range(2),repeat=2))
                                for u,t in obs for h,o in product(range(2),repeat=2))))
            for kind,delta in TRANSITIONS.items():
                roll = [a for u,t in obs for a in linked(t,delta)]
                assert len({d["flip"] for d in roll})==1
                linkage.append(dict(**meta,intervention=kind,pairs=len(roll),needs_change=roll[0]["flip"],
                    **{key:sum(v[key] for v in roll) for key in ("valid","both","neither","change","direction","tie","strong")},
                    signal=np.mean([v["signal"] for v in roll])))
            for i,name in enumerate(("site","polarity","pivot","order")):
                for val in (0,1):
                    seq = [t[g] for u,t in obs for g in FACTORS if g[i]==val]
                    factors.append(dict(**meta,factor=name,value=val,n=len(seq),hit=sum(x["hit"] for x in seq),
                                 choose_a=sum(x["letter_a"] for x in seq),margin=np.mean([x["margin"] for x in seq])))
    return raw,linkage,factors
