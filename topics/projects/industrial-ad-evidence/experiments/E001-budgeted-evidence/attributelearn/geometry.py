"""PF. A 2 x 2 attribute grid with three distinct development photographs per cell."""
from itertools import combinations
import numpy as np

from amend.design import desired,parse,spec
from amend.panel import SETS
from amend.period import strip_dot

SPLITS = tuple(tuple(c for i,c in enumerate(SETS) if i%3==f) for f in range(3))
QUERIES = ("kind","where","joint")
KEYS = tuple(k+str(j) for j in range(2) for k in QUERIES)
AXES = ("kind","where","joint_kind","joint_where")


def component(code,field):
    assert field in ("kind","where")
    return code//2 if field=="kind" else code%2


def target(major,minor,field):
    return major*2+minor if field=="kind" else minor*2+major


def decode(ans,axis,j):
    q = ("joint" if axis.startswith("joint") else axis)+str(j)
    field = axis.split("_")[-1]
    a = ans[q]
    z = np.array(a["scores"][:spec(q)[-1]],dtype=float)
    strict = parse(q,a)
    p = parse(q,{**a,"raw":strip_dot(a["raw"])})
    if j:z=z[::-1]
    if len(z)==4:
        z = z.reshape(2,2).mean(1 if field=="kind" else 0)
        if p>=0:p=component(p,field)
    assert p in (-1,0,1) and z.shape==(2,) and np.isfinite(z).all()
    return z[0]-z[1],p,strict>=0


def analyze(records,axis):
    """Canonical logit (0 minus 1), parsed predictions. Axis order is target, nuisance, example, option order."""
    field = axis.split("_")[-1]
    z = np.array([[[[decode(records[target(y,w,field),k],axis,j)
                    for j in range(2)] for k in range(3)] for w in range(2)] for y in range(2)])
    assert z.shape==(2,2,3,2,3)
    gap,p,strict = z.transpose(4,0,1,2,3)
    correct = p==np.arange(2)[:,None,None,None]
    # Contrast only within a fixed value of the unasked attribute (2 x 3 x 3 photo pairs).
    diff = gap[0,:,:,None]-gap[1,:,None,:]
    paired = correct[0,:,:,None]&correct[1,:,None,:]
    nuisance = gap[:,0,:,None]-gap[:,1,None,:]
    a,b = np.array(list(combinations(range(3),2))).T
    same = gap[:,:,a]-gap[:,:,b]
    assert diff.shape==paired.shape==nuisance.shape==(2,3,3,2) and same.shape==(2,2,3,2)
    offset = gap.mean()
    order = (gap[...,0]-gap[...,1]).mean()/2
    relevant = diff.mean()/2
    wrong = (gap[:,0]-gap[:,1]).mean()/2
    cross = (gap[0,0]-gap[0,1]-gap[1,0]+gap[1,1]).mean()/4
    within = gap.mean(3).std(axis=2)
    # Four balanced cell means, exactly reconstructed by four orthogonal coefficients.
    ms = gap.mean((2,3))
    signs = np.array([1,-1])
    recon = offset+relevant*signs[:,None]+wrong*signs[None,:]+cross*np.outer(signs,signs)
    np.testing.assert_allclose(ms,recon,atol=1e-7)
    reg = dict(n=24,valid=int((p>=0).sum()),strict=int(strict.sum()),hit=int(correct.sum()),
        both=int(correct.all(-1).sum()),pairs=18,direction=int((diff>0).all(-1).sum()),
        reverse=int((diff<0).all(-1).sum()),either_tie=int((diff==0).any(-1).sum()),
        four=int(paired.all(-1).sum()),effect=relevant,offset=offset,order=order,
        other=wrong,interaction=cross,within_rms=np.sqrt(np.mean(within**2)),abs_signal=np.abs(diff).mean(),
        abs_unasked=np.abs(nuisance).mean(),abs_within=np.abs(same).mean())
    return reg,dict(gap=gap,p=p,hit=correct,direction=(diff>0).all(-1),four=paired.all(-1))


def whole(records):
    votes = []
    for (code,k),ans in sorted(records.items()):
        hits = [parse(key,{**ans[key],"raw":strip_dot(ans[key]["raw"])})==desired(key,code) for key in KEYS]
        votes.append(hits)
    v = np.asarray(votes).reshape(12,2,3)
    return dict(joint=int(v[:,:,2].sum()),joint_both=int(v[:,:,2].all(1).sum()),
        fields=int(v[:,:,:2].all(-1).sum()),fields_both=int(v[:,:,:2].all((1,2)).sum()),
        all_six=int(v.all((1,2)).sum()))
