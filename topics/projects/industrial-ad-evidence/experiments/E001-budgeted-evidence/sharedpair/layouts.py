"""Fixed two-by-two sites and aligned RGB differences. Every route reads 16 rows per image."""
import numpy as np

RIM=[0,3,4,7,24,31,32,39,56,59,60,63]
EDGES=[0,7,24,31,32,39,56,63]
CENTER=[27,28,35,36]


def options(sites,u,v):
    shape,colour=sites
    both=set(shape+colour)
    a,b=([s[k] for s in sites for k in slots] for slots in ((0,3),(1,2)))
    assert set(a)|set(b)==both and len(both)==8 and both.isdisjoint(RIM)
    q=np.abs(u.astype(int)-v).reshape(8,28,8,28,3).sum((1,3,4)).ravel()
    assert set(np.flatnonzero(q))==both
    slot=np.argsort(-q,kind="stable")[:16].tolist()
    proposals=dict(shape=RIM+shape,colour=RIM+colour,split=RIM+a,complement=RIM+b,
                   both=EDGES+shape+colour,background=RIM+CENTER,
                   uniform=[8*y+x for y in range(1,8,2) for x in range(1,8,2)],rgb=slot,
                   normal=RIM+a,wrong=RIM+a)
    swap=dict(zip(shape+colour,colour+shape))
    out={}
    for tag,ids in proposals.items():
        row=sorted(ids)
        pos=[swap.get(i,i) if tag=="wrong" else i for i in row]
        normal=[tag=="normal" and i in both for i in row]
        assert len(row)==len(set(row))==16 and set(pos)==set(row)
        out[tag]=dict(row=row,position=pos,normal=normal)
    return out
