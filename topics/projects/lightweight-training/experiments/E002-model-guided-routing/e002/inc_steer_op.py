"""C7. Signed, dose-matched rotation of a fixed native set along one shared axis."""
from itertools import combinations
import math

import torch

from .inc_fuse import require
from .inc_rank import stable_rank
from .signals import topk_stable
from .runlog import tensor_digest

AXES = tuple("qrdpst")
ARMS = ("a",*(a+d for a in AXES for d in "+-"))
FAMILY = ("q","r","p","u")
D = 3584
BYTES = 12*D*2+4*D*8
ANGLE,LIMIT = .125,.005


def window(i):
    return (i//96)*6+(i%24)//4


def edge(w):
    x,y = divmod(w,6)
    return min(x,y,5-x,5-y)


def layout(order):
    require(len(order)==12 and len(set(order))==12 and
            all(type(i) is int and 0<=i<576 for i in order),"native core")
    core = {window(i) for i in order}
    target = list(dict.fromkeys(window(i) for i in order[:6]))
    free = set(range(36))-core
    place = []
    for t in target:
        def cost(p):
            return abs(edge(t)-edge(p)),max(abs(t//6-p//6),abs(t%6-p%6)),p
        p = min(free,key=cost)
        place.append(p)
        free.remove(p)
    cells = [i for i in range(576) if window(i) in free]
    require(len(cells)==16*(36-len(core)-len(target))>=288 and set(target).isdisjoint(place),"exclusion")
    return dict(order=order,target=target,place=place,core=sorted(core),readable=cells,
                border=sum(abs(edge(t)-edge(p)) for t,p in zip(target,place,strict=True)))


def plan(scores):
    require(scores.shape==(2,576) and scores.dtype==torch.float32 and scores.isfinite().all(),"native scores")
    q = scores.cpu()
    value = (stable_rank(q[0])*stable_rank(q[1])).sqrt()
    return dict(layout(topk_stable(value,12)),scores=tensor_digest(q))


def mean(stages,rows,k):
    x,y = stages[k],stages["r"+k]
    require(x.shape==y.shape==(576,D) and x.dtype==y.dtype==torch.bfloat16,"two endpoints")
    return (y.index_select(0,rows).double()-x.index_select(0,rows).double()).mean(0).cpu()


def encode(core,query,normal,design):
    ids = torch.tensor(design["readable"],device=core.device)
    require(ids.unique().numel()==len(ids) and core.shape==(12,D) and core.dtype==torch.bfloat16,"receiver rows")
    means = torch.stack([mean(states,ids,k) for k in ("t","p") for states in (query,normal)])
    return b"".join(t.cpu().contiguous().view(torch.uint8).numpy().tobytes() for t in (core,means))


def decode(raw):
    require(len(raw)==BYTES,"raw C7 packet")
    y = torch.frombuffer(bytearray(raw),dtype=torch.bfloat16,count=12*D).reshape(12,D)
    x = torch.frombuffer(bytearray(raw),dtype=torch.float64,offset=12*D*2).reshape(4,D)
    return y,dict(zip(FAMILY,x,strict=True))


def norm(x):
    return torch.linalg.vector_norm(x,dim=-1,keepdim=True)


def rotate(raw):
    """CPU FP64, a common orthogonal complement, BF16 inputs actually used."""
    y,mu = decode(raw)
    z = y.double()
    n = norm(z)
    require(y.isfinite().all() and (n>0).all(),"native receiver")
    y0 = z/n
    gram = y0@y0.T
    basis,r = torch.linalg.qr(y0.T,mode="reduced")
    low = float(r.diag().abs().min())
    require(low>1.e-8,"degenerate receivers")
    vectors = dict(mu,d=mu["q"].roll(D//2),s=mu["q"]-mu["r"],t=mu["p"]-mu["u"])
    mat = torch.stack([vectors[a] for a in AXES])
    parts = mat-(mat@basis)@basis.T
    length,kept = norm(mat),norm(parts)
    require(length.isfinite().all() and (kept>1.e-8*length).all(),"degenerate direction")
    h = parts/kept
    error = float((y0@h.T).abs().max())
    require(error<1.e-10,"joint orthogonal complement")
    info = dict(low=low,orthogonality=error,projection={},dose={},cosine={},means={a:tensor_digest(t) for a,t in mu.items()})
    actual = {"a":y}
    cs,sn = math.cos(ANGLE),math.sin(ANGLE)
    target_gram = cs**2*gram+sn**2
    for i,a in enumerate(AXES):
        info["projection"][a] = dict(length=float(length[i]),retained=float(kept[i]/length[i]))
        for sign,d in ((1,"+"),(-1,"-")):
            k = a+d
            val = cs*y0+sign*sn*h[i]
            require(float((val@val.T-target_gram).abs().max())<1.e-10,"Gram identity before rounding")
            actual[k] = t = (n*val).bfloat16()
            u = t.double()/norm(t.double())
            theta = 2*torch.atan2(norm(u-y0),norm(u+y0))
            angle = float((theta-ANGLE).abs().max())
            ne = float((norm(t.double())/n-1).abs().max())
            ge = float((u@u.T-target_gram).abs().max())
            require(max(angle,ne,ge)<LIMIT and (theta>0).all(),"BF16 dose or Gram")
            info["dose"][k] = dict(angle_error=angle,norm_error=ne,gram_error=ge,angle=float(theta.mean()),
                                    l2=float(norm(t.double()-z).mean()),direction=float((sign*u@h[i]).mean()))
    for i,j in combinations(range(len(AXES)),2):
        info["cosine"][AXES[i]+AXES[j]] = dict(raw=float((mat[i]/length[i])@(mat[j]/length[j])),
                                               projected=float(h[i]@h[j]))
    info["rows"] = {k:tensor_digest(t) for k,t in actual.items()}
    require(len(set(info["rows"].values()))==len(ARMS),"inactive or duplicate axis")
    return actual,info
