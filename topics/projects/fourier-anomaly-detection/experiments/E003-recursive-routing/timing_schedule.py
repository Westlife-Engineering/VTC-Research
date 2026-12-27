"""Deterministic request schedule and frozen square resize conventions. CPU only."""
from __future__ import annotations
from collections import Counter
import math
from statistics import median

FULL="Full"
SIZES={"resize532":532,"resize616":616,FULL:672}
POOLS={"scale":52, "latency_A":200}


def edge(arm):
    if arm.startswith("resize"):
        return SIZES[arm]
    return 672


def sequence(arms, warm, data, pool):
    """Round-robin within image. The second pass reverses both image and arm order."""
    assert pool in POOLS and len(data)==POOLS[pool] and len(warm)==10
    assert arms and len(set(arms))==len(arms)
    assert "shuffle" not in arms
    assert len({s["id"] for s in [*warm,*data]})==len(warm)+len(data)
    assert not {s["group_id"] for s in data} & {s["group_id"] for s in warm}
    assert all(s["role"]=="latency_warm" for s in warm)
    if pool=="scale":
        assert all(s["role"]=="scale" and not s["label"] for s in data)
    else:
        assert all(s["role"]=="A" for s in data)
        assert Counter(s["dataset"] for s in data)==dict(VisA=100,MVTec=100)
    warm_ids=[s["id"] for s in warm]
    ids=[s["id"] for s in data]
    def cycle(j):
        n=j%len(arms)
        return list(arms[n:])+list(arms[:n])
    for j,sid in enumerate(warm_ids):
        yield -1,sid,cycle(j)
    for j,sid in enumerate(ids):
        yield 0,sid,cycle(j)
    for j in range(len(ids)-1,-1,-1):
        yield 1,ids[j],cycle(j)[::-1]


def choose_scale(measured,targets):
    """Pick before any A resize scoring. Exact ties favor the larger resolution."""
    assert set(SIZES)<=set(measured) and set(targets)<=set(measured)
    assert all(len(ms)==2*POOLS["scale"] and all(math.isfinite(x) and x>0 for x in ms)
               for ms in measured.values())
    times={arm:median(ms) for arm,ms in measured.items()}
    result={}
    for arm in targets:
        delta={s:abs(times[s]/times[arm]-1) for s in SIZES}
        chosen=min(SIZES,key=lambda s:(abs(times[s]-times[arm]),-SIZES[s]))
        result[arm]=dict(chosen=chosen,edge=SIZES[chosen],p50_ms=times[arm],scale_p50_ms=times[chosen],
                         ratio=times[chosen]/times[arm],gap=delta[chosen],matched=delta[chosen]<=.05+1e-12)
    return result
