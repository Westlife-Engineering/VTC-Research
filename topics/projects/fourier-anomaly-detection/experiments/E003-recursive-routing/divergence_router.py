"""R83. Switch exactly one naturally conflicting decision, then resume the original rule."""
import numpy as np
import torch
import code_router as cr
import direction_router as dr
import vote_router as vr
import divergence as dv
from control import get,sha
from route_arms import row_signature
from runio import sha_tensor
from study import path_for

PARENT=dr.PARENT
MODES=("vote","mixed8")
INPUTS=(*vr.INPUTS,"D79")
REFERENCES=dict(vote="r74_vote",mixed8="r79_mixed8")
CORNERS=("alt_once","full_once")
RULE={f"r83_{m}_{c}":(m,c) for m in MODES for c in CORNERS}
ARMS=list(RULE)
CHECK="r83_full"
IDENTITY={f"r83_{m}":m for m in MODES}
ALL=[CHECK,*IDENTITY,*ARMS]


def needs(arm):
    if arm not in ALL:raise KeyError(arm)
    return cr.needs(cr.MIXED8)


def _bank(product,device):
    raw=product.raw["merger"]
    if not hasattr(product,"_r83_bank"):
        book=get(path_for("D79","out/orders.json"))[product.name]
        method=cr.validate(product.ids,sha(product.folder/"verified.json"),sha_tensor(raw),book)["mixed8"]
        normal=cr._unit(raw,"mixed8",method,device)
        assert sha_tensor(raw)==book["merger_sha"]
        product._r83_bank=raw,product.name,normal,method
    source,name,normal,method=product._r83_bank
    assert source is raw and name==product.name and device==normal.device
    return normal,method


def alternatives(f,mode,audit):
    if mode=="vote":
        item,sub=vr._subset(f.bank,mode)
        rows=dr.lp.unit_rows(sub.to(f.query.device))
        binding=dict(positions_sha=item["positions_sha"],subset_sha=item["merger_sha"])
    else:
        assert mode=="mixed8"
        rows,item=_bank(f.bank,f.query.device)
        binding=dict(packed_sha=item["packed_sha"],decoded_sha=item["decoded_sha"])
    q=f.query
    nn=dr.lp.neighbors(q,rows,verify=audit).contiguous()
    residual=dr.lp._residual_gram(q,rows,nn)
    if audit:
        vec,_=dr.directions(q,rows,nn)
        assert torch.equal(vec@vec.T,residual)
    mat=residual.cpu().numpy()
    return mat,dict(**binding,search=sha_tensor(nn),residual_sha=row_signature(mat))


def experiment(f,s,mode,audit):
    full=s["order"]
    alt,proof=alternatives(f,mode,audit)
    other=cr._lf(f,alt,192)
    args=(f.gram,f.maps[0],f.residual,alt,full,other)
    sf,fs,diag=dv.compare(*args,verify=audit)
    feedback=dv.cross(*args,verify=audit)
    natural=dict(full_nn=sha_tensor(f.indices),full_residual_sha=row_signature(f.residual),
                 other_sha=row_signature(other),mode=mode,**proof)
    intervention=dict(**natural,**diag,**feedback)
    return other,dict(zip(CORNERS,(sf,fs),strict=True)),intervention


def pick(f,arm,k=192):
    needs(arm)
    assert k==192
    if not hasattr(f,"_r83"):
        f._r83=(f.p,f.p.query,f.bank,dr.lp.original(f,k),arm==CHECK,{})
    p,q,bank,s,audit,store=f._r83
    assert p is f.p and q is f.p.query and bank is f.bank
    if arm==CHECK or s["common"]["branch"]=="H":
        assert arm!=CHECK or audit
        return s["order"],dict(s["common"])
    mode=IDENTITY[arm] if arm in IDENTITY else RULE[arm][0]
    if mode not in store:store[mode]=experiment(f,s,mode,audit)
    other,changed,stats=store[mode]
    if arm in IDENTITY:
        assert audit
        order=other
    else:
        order=changed[RULE[arm][1]]
    return order,dict(s["common"],intervention=stats)


def audit(root,frozen):
    from divergence_verify import audit as check
    return check(root,frozen)
