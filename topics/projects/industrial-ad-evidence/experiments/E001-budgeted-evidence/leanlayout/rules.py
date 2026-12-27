"""OV00. Pick equal-length layouts with opposing effects on the same query. No label-dependent choice."""
from collections import defaultdict
import numpy as np

from common import parent_file,read_jsonl,sha
from handbook.panel import CHAPTERS,retrieve
from scorecard import read
from semanticbudget.layout import MASKS,N

MODES = ("target","neighbor","mismatch","neutral")
FORMS = ("label","linked")
KEYS = tuple(f+str(j) for f in FORMS for j in (0,1))
LIMIT = 6


def control(ticket,a,b):
    """Order a control pair at random. First match the three counts of unchanged regions."""
    assert a!=b
    d = np.bincount(3*MASKS[a]+MASKS[b],minlength=9).reshape(3,3)
    # Marginals and diagonal fix the count leaving each level, but not its directed destinations.
    keep = np.diag(d)
    eq = (MASKS[:,None,:]==MASKS[None,:,:])
    keepers = np.all(np.stack([(eq & (MASKS[:,None,:]==k)).sum(2) for k in range(3)],-1)==keep,-1)
    keepers[[a,b]] = False
    keepers[:,[a,b]] = False
    r,s = np.where(np.triu(keepers,1))
    if not len(r):
        # Keep overall transition count, but label the weaker match explicitly.
        m = np.sum(eq,axis=2)==keep.sum()
        m[[a,b]] = False
        m[:,[a,b]] = False
        r,s = np.where(np.triu(m,1))
        exact = False
    else:
        exact = True
    index = int(sha(("OV.random."+ticket).encode()),16)
    if not len(r):
        free = [z for z in range(N) if z not in (a,b)]
        r,s = free[:1],free[1:2]
    j = (index//2)%len(r)
    v = [int(r[j]),int(s[j])]
    return (v[::-1] if index%2 else v),exact


def select(data):
    pairs = defaultdict(list)
    for i,r in enumerate(data):
        pairs[r["split"],r["category"]].append(i)
    plans = []
    for i,r in enumerate(data):
        group = pairs[r["split"],r["category"]]
        other = group[(group.index(i)+1)%len(group)]
        assert i!=other
        def extrema(v):
            a,b = int(np.argmax(v)),int(np.argmin(v))
            assert v[a]>v[b]
            return [a,b]
        a,b = extrema(r["candidate"])
        neutral,exact = control(r["ticket"],a,b)
        sides = dict(target=[a,b],neighbor=extrema(data[other]["candidate"]),
                     mismatch=extrema(r["wrong"]),neutral=neutral)
        plans.append(dict(ticket=r["ticket"],digest=r["digest"],category=r["category"],split=r["split"],
                        donor=data[other]["ticket"],layouts=sides,strict=exact))
    return plans


def panel(uid,sid):
    h = read(sid)
    q,t,words = retrieve(uid)
    assert h["inputs"][0]==uid and h["masks"]==sha(MASKS.tobytes()) and h["modes"]==list(MODES)
    files = []
    for name in ("plans","details"):
        p = parent_file(sid,name+".jsonl")
        assert sha(p.read_bytes())==h[name]
        files.append(read_jsonl(p))
    plan,details = files
    assert select(details)==plan
    for r,d,g in zip(q,details,plan,strict=True):
        assert r["ticket"]==d["ticket"]==g["ticket"] and r["sha256"]==d["digest"]==g["digest"]
        assert r["category"]==d["category"] and r["split"]==d["split"]
    return q,t,words,plan,details
