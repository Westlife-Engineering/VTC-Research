"""C12 proposal and forced decision. No image labels, masks or language traces."""
from hashlib import sha256
import numpy as np

G=14
CODES=("LR.p.p","LR.m.p")
WORDS=("defective","normal")
CENTRES = np.array([[r*G+c+d for d in (0,1,G,G+1)] for r in range(G-1) for c in range(G-1)])


def primary_order(uid):
    return 1 if sha256(("C12/42/"+uid).encode()).digest()[0]<128 else -1


def candidates(d):
    assert d.shape==(G*G,) and np.isfinite(d).all()
    sums = d[CENTRES].astype(float).sum(-1)
    top = int(sums.argmax())
    a = CENTRES[top]
    allowed = ~np.isin(CENTRES,a).any(1)
    second = int(np.where(allowed,sums,-np.inf).argmax())
    b = CENTRES[second]
    assert not (set(a)&set(b))
    return np.stack([a,b])


def gaps(d,win):
    a = d[win].astype(float)
    two = np.sort(a)[:,-2:].mean(1)
    all4 = a.mean(1)
    return dict(top2=float(two[0]-two[1]),mean=float(all4[0]-all4[1]))


def pick(score):
    """Proposal 0 is the incumbent. Equal scores retain it."""
    return int(score<0)


def decode(raw,o,labels):
    assert o in (1,-1)
    y = {}
    for wi,w in enumerate(WORDS):
        a = []
        for ii,i in enumerate((o,-o)):
            for j,c in enumerate(CODES):
                q = raw[i][w+"."+c]
                assert q["gap"]==q["logits"][0]-q["logits"][1]
                a.append(q["gap"]*i*(1 if j==0 else -1))
                if not ii and not j:
                    f = q["first"]
                    y[w+".free"] = i*((f==labels["Left"])-(f==labels["Right"]))
        y.update({w+"."+k:v for k,v in zip(("single","recode","reverse","both"),a,strict=True)})
        y[w+".swap"] = (a[0]+a[2])/2
        y[w+".balanced"] = sum(a)/4
    z = {k:(-v if k.startswith("normal.") else v) for k,v in y.items()}
    for r in ("single","swap","balanced"):
        z["quality."+r] = (y["defective."+r]-y["normal."+r])/2
    return z
