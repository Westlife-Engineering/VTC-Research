"""Frozen-layout counterfactuals on decoded Qwen embeddings. Quality or offline attribution only."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import torch

from budget_source import ACTIONS
from carrier_verify import ARMS, MODES, SCOPES, load_layouts, validate
from control import append,digest
from frontend import Host,Product,Fields,prepare,prewarm,prompt_signature,audit_preparation,read_cache,score
from route_arms import greedy
from runio import Shard,rows,grouped,product,rgb,sha_tensor
from worker import get_cache,mask_evidence,balanced
import swap_matched


def switch(p,q):
    assert q.shape==p.query.shape and q.dtype==p.query.dtype==torch.bfloat16
    h=p.hidden.clone()
    h[0,p.qpos]=q
    return replace(p,query=q,hidden=h)


def intervene(p,carrier,cells):
    idx=torch.tensor(cells,dtype=torch.long,device=p.query.device)
    q=p.query.clone()
    q.index_copy_(0,idx,carrier.index_select(0,idx))
    return switch(p,q)


def template_witness(y,other,f,templates):
    """Same physical lookup, independent dense sort, no query scores or labels."""
    from frontend import native,FULL_GRID
    from torch.nn.functional import normalize
    # Keep the deployment GEMM geometry. Only ranking is dense here: no
    # top-20 block truncation or streaming merge. Check the real lookup too.
    q=normalize(y.float(),dim=-1,eps=1e-8)
    ref=f.normal
    assert torch.equal(q,f.query) and len(ref)==len(other)
    parts=[]
    for x,b in zip(other.split(2048),ref.split(2048),strict=True):
        u=normalize(x.to(y.device).float(),dim=-1,eps=1e-8)
        assert torch.equal(u,b)
        parts.append(1.-(q @ u.T).clamp_(-1,1))
    dist=torch.cat(parts,dim=1)
    assert torch.isfinite(dist).all()
    nn=torch.argsort(dist,dim=1,stable=True)[:,:10].contiguous()
    a=dist.gather(1,nn[:,:1]).flatten()
    assert torch.equal(f.indices,nn) and torch.equal(f.a,a)
    del parts,dist
    # Reconstruct the inputs to the shared native LF / UB selector. Keep
    # sequential FP32 accumulation, including the near-zero fallback.
    center=torch.zeros_like(q)
    for col in nn.unbind(1):
        center.add_(ref.index_select(0,col))
    r=q-center/10
    length=torch.linalg.vector_norm(r,dim=1,keepdim=True)
    direction=torch.where(length<1e-8,q,r/length.clamp_min(1e-8))
    gram=(q @ q.T).cpu()
    residual=(direction @ direction.T).cpu()
    assert torch.equal(gram,torch.from_numpy(f.gram))
    assert torch.equal(residual,torch.from_numpy(f.residual))
    a,nn=a.cpu(),nn.cpu()
    for key,action in (("L","X_RO_2_FO"),("H","X_OO_8_FO")):
        want,details=native.select(action,FULL_GRID,192,gram.numpy(),a.numpy(),
                                   residual.numpy() if key=="L" else None)
        assert details["action"]==action and templates[key]==want.tolist()
    return dict(a=a.tolist(),nn=nn.tolist(),gram_sha=sha_tensor(gram),
                residual_sha=sha_tensor(residual),fallback=int((length<1e-8).sum()))


def prepare_donors(host,bank,support,audit,templates,cross):
    raw=bank.raw["merger"]
    assert raw.shape==(bank.n*576,3584) and raw.dtype==torch.bfloat16
    result,proof=[],[]
    assert bank.ids==[r["id"] for r in support]
    for i in (0,bank.n-1):
        row=bank.receipt["refs"][i]
        begin=i*576
        y=raw[begin:begin+576].to(host.device)
        assert row["id"]==bank.ids[i] and row["image"]==support[i]["sha256"]
        assert sha_tensor(y)==row["visual_hash"]
        if audit:
            with rgb(support[i]) as img:
                p=prepare(host,img,check=True)
                assert torch.equal(p.query,y) and sha_tensor(p.pos)==row["position_hash"]
        record=dict(index=i,source_sha=bank.source_sha,visual_sha=row["visual_hash"],
                    uid_hash=digest(row["id"]),templates={})
        if templates:
            other=torch.cat((raw[:begin],raw[begin+576:]),0).pin_memory()
            assert len(other)==(bank.n-1)*576
            f=Fields(SimpleNamespace(query=y),SimpleNamespace(raw={"merger":other}))
            for b,a in ACTIONS.items():
                order,tr=greedy(f,a,192)
                assert tr["action"]==a and tr["steps"]==192
                record["templates"][b]=order.tolist()
            record.update(lookup_rows=len(other),lookup_sha=sha_tensor(other),
                          nn_sha=sha_tensor(f.indices),distance_sha=sha_tensor(f.a),
                          gram_sha=sha_tensor(torch.from_numpy(f.gram)),
                          residual_sha=sha_tensor(torch.from_numpy(f.residual)))
            if cross:
                record["witness"]=template_witness(y,other,f,record["templates"])
            del f,other
        proof.append(record)
        result.append(y)
    assert proof[0]["uid_hash"]!=proof[1]["uid_hash"]
    return result,proof


class Reader:
    def __init__(self,host,audit):
        self.host,self.audit=host,audit
        self.results={}
        self.calls=0

    def read(self,p,selected,name):
        ids=torch.tensor(selected,device=p.query.device,dtype=torch.long) if selected else None
        qrows=p.query if ids is None else p.query[ids]
        actual=p.hidden[0,p.qpos if ids is None else p.qpos[ids]]
        assert torch.equal(qrows,actual) and qrows.shape[0]==(len(selected) or 576)
        h=sha_tensor(qrows)
        key=tuple(selected),h
        if not self.audit and key in self.results:
            return dict(self.results[key])
        raw,yes,no,pos=score(self.host,p,ids,audit=self.audit)
        assert len(pos.shape)==3 and pos.shape[-1]==len(actual)+37
        record=dict(yes=yes,no=no,score=raw,position_hash=sha_tensor(pos),active_sha=h)
        if key in self.results:
            assert all(v==self.results[key][k] for k,v in record.items())
        self.calls+=1
        record["readout_arm"]=name
        self.results[key]=record
        return dict(record)


def transfer(reader,p,y,proof,layouts):
    """No label or mask enters the fixed carrier and precomputed template comparison."""
    gate=layouts["branch"]
    query_sig=prompt_signature(p)
    for j,z in enumerate(y):
        swapped=switch(p,z)
        sig=prompt_signature(swapped)
        assert sig["visual_hash"]==proof[j]["visual_sha"]
        for key,setting in MODES.items():
            name="c110_"+key.format(i=j)
            if setting in ("R","M"):
                selected=layouts[setting]
                use,signature=swapped,sig
                side=setting
            else:
                side=gate if setting=="gate" else setting
                selected=sorted(proof[j]["templates"][side])
                use,signature=p,query_sig
            ans=reader.read(use,selected,name)
            yield dict(arm=name,branch=side,gate=gate,donor=j,source=setting,selected=selected,
                       active_source=signature["visual_hash"],original=query_sig["visual_hash"],k=192,
                       **ans,**signature)


def diagnose(reader,p,carriers,layouts,target):
    """Subsequent A-only diagnostic. Layouts are already frozen. Never recalibrate on interventions."""
    grid={"R":layouts["R"],"M":layouts["M"],"F":[]}
    original={k:reader.read(p,selected,k) for k,selected in grid.items()}
    out=[]
    if target:
        q=p.query.float().cpu().numpy()
        for j,z in enumerate(carriers):
            cost=swap_matched.cost(q,z.float().cpu().numpy())
            for a,t in SCOPES:
                base=grid[a]
                restrict=None
                if t=="exclusive":
                    restrict=set(base)-set(grid["M" if a=="R" else "R"])
                pair=swap_matched.choose_cost(cost,base or range(576),target,exclusive=restrict)
                r=dict(donor=j,arm=a,scope=t,**pair)
                for treatment in ("treated","control"):
                    v=None
                    if pair["status"]=="ok":
                        u=intervene(p,z,pair[treatment])
                        name=f"{j}/{a}/{t}/{treatment}"
                        v=reader.read(u,base,name)
                    r[treatment+"_score"]=v["score"] if v else None
                    r[treatment+"_evidence"]=v
                out.append(r)
    return dict(base=original,swap=out)


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    validate(cfg)
    study=cfg["round"]
    audit=cfg["audit"]
    samples=rows(cfg["samples"])
    data=balanced(samples,ex.i,ex.n)
    # First shard containing each product owns its dense GPU witness. All
    # other shards must agree on the physical source, fields and both orders.
    owners={}
    for j,s in enumerate(samples):
        name=product(s)
        owners[name]=min(owners.get(name,ex.n),j%ex.n)
    layouts=load_layouts(cfg,[s["id"] for s in data])
    support=grouped(rows(["support"]))
    cache=get_cache(cfg["reference_run"])
    prewarm()
    host=Host()
    log,meta=[ex.w/p for p in ("predictions.jsonl","donors.jsonl")]
    bank=None
    primary=output=0
    for i,s in enumerate(data):
        sid,k=s["id"],product(s)
        if bank is None or k!=bank.name:
            bank=Product(k,{"merger"})
            cross=study=="R110" and owners[k]==ex.i
            y,proof=prepare_donors(host,bank,support[k],audit,study=="R110",cross)
            witnesses=[z.pop("witness") for z in proof] if cross else []
            append(meta,dict(product=k,donors=proof,witnesses=witnesses))
        g=layouts.pop(sid)
        record=cache[sid]
        assert s["sha256"]==record["image"]==g["sha256"] and s["role"]==g["role"]
        p0,_=read_cache(host,bank,sid,record["file"])
        assert prompt_signature(p0)==record["signature"]
        if audit:
            with rgb(s) as image:
                p=prepare(host,image,check=True)
                audit_preparation(host,p,image)
            assert all(torch.equal(getattr(p,key),getattr(p0,key))
                       for key in ("inputs","pos","mask","qpos","query","hidden"))
        else:
            p=p0
        reader=Reader(host,audit)
        identity=dict(id=sid,role=s["role"],sha256=s["sha256"])
        if study=="R110":
            if audit:
                # Use the unmodified absolute readout as well as the counterfactual.
                check={a:reader.read(p,g[a],"orig_"+a) for a in ("R","M")}
            else:
                check=None
            for v in transfer(reader,p,y,proof,g):
                append(log,dict(**identity,**v,check=check if v["arm"]==ARMS[0] else None,
                                **mask_evidence(s,v["selected"])))
                output+=1
        else:
            r=diagnose(reader,p,y,g,s["target"][0] if s["label"] else None)
            append(log,dict(**identity,branch=g["branch"],**prompt_signature(p),**r,primary=reader.calls))
            output+=1
        primary+=reader.calls
        if i==0 or (i+1)%10==0 or i+1==len(data):
            ex.progress(rows=i+1,total=len(data),id=sid,predictions=output,primary_forwards=primary,
                        peak=torch.cuda.max_memory_allocated())
        del reader,p,p0
    assert not layouts
    ex.finish([log,meta],images=len(data),rows=output,primary_forwards=primary,audit=audit,
              study=study,id_hash=digest([s["id"] for s in data]))


if __name__=="__main__":
    main()
