"""PV00. Frozen four-cell design, one independent quartet per product and replicate."""
from itertools import product

WIDTHS = (64,256)
ARMS = ("mean","add","flip")
SOURCES = ("target","type","side","opposite")


def indices(j):
    """Reference, same type, same side, neither. The latter three are the only inputs."""
    assert 0 <= j < 4
    return j,j^1,j^2,j^3


def plan(labels,products):
    keys = [(r["category"],r["defect"],r["where"],r["order"]) for r in labels]
    assert keys == list(product(products,(0,1),(0,1),range(3)))
    assert len({t["ticket"] for t in labels})==len({t["image"] for t in labels})==len(labels)
    lookup = {k:r["ticket"] for k,r in zip(keys,labels,strict=True)}
    return [dict(category=c,rep=i,code=j,
                 **dict(zip(SOURCES,[lookup[c,z//2,z%2,i] for z in indices(j)],strict=True)))
            for c,i,j in product(products,range(3),range(4))]


def mixtures(a,b,c):
    assert a.shape==b.shape==c.shape and len(a) in WIDTHS and a.ndim==2
    ab = a.float()+b.float()
    add = ab-c.float()
    flip = ab-c.float().reshape(-1,16,c.shape[-1]).flip(1).reshape_as(c)
    # Align each row norm, independently of what the missing image looks like.
    flip = flip*(add.norm(dim=1,keepdim=True)/flip.norm(dim=1,keepdim=True))
    return dict(mean=(ab/2).half(),add=add.half(),flip=flip.half())
