"""DINO32. All online arms have a common information boundary."""
import numpy as np

RESERVE=24.
BASE="need.old.early"
LOW="280b12.old.all"
FIXED=("280b12.old.all","588b12.old.all","588b12f.old.all","784b12f.old.all")


def eligible(head,cut,r=1.5):
    return (head-r<=cut)&(head+r>cut)


def accept(wait,deadline):
    return wait<=deadline-RESERVE


def causal(full,short,need,gap,deadline):
    # Vectorized over replications only. One step per arrival.
    assert full.shape==short.shape==need.shape and full.ndim==2
    waits=np.zeros_like(full)
    allowed=np.zeros_like(need)
    for j in range(full.shape[1]):
        take=accept(waits[:,j],deadline)
        allowed[:,j]=need[:,j]&take
        if j+1<full.shape[1]:
            cost=np.where(need[:,j]&~take,short[:,j],full[:,j])
            waits[:,j+1]=np.maximum(0.,waits[:,j]+cost-gap)
    return allowed,waits


def baseline(name,head,cut,product):
    need=eligible(head,cut)
    if name=="noFeedback":
        return need
    if name=="first":
        return np.zeros_like(need)
    if name=="alternate":
        action=np.zeros_like(need)
        for p in range(6):
            dst=need&(product==p)
            action|=dst&(dst.cumsum(1)%2==1)
        return action
    return eligible(head,cut,{"r10":1.,"r05":.5}[name])


def match(keep,need,product,priority):
    """Offline quota diagnostic. Priority ties use arrival order."""
    out=np.zeros_like(keep)
    for p in range(6):
        dst=need&(product==p)
        count=(dst&keep).sum(1)
        order=np.argsort(np.where(dst,priority,np.inf),kind="stable",axis=1)
        rank=np.argsort(order,axis=1)
        out|=rank<count[:,None]
        assert np.array_equal((out&dst).sum(1),count)
    assert np.all(~out|need) and np.array_equal(out.sum(1),keep.sum(1))
    return out
