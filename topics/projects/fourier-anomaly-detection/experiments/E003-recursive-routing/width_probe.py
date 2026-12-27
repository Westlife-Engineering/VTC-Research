"""Q56. Collect fixed-width maps with verified queries and physical image exclusion."""
from __future__ import annotations
import torch
from audit_gpu import verify_cache
from control import append,digest
from runio import Shard,product,rgb,sha_tensor
from worker import get_cache
from frontend import Product,Host,prepare,prompt_signature,_upload,_patches,normalize,patch_scores,TAP
from map_store import part,save_block
import width_features as features
from width_verify import queries,FILES,SHAPE,FIELDS


def masked(query,matrix,omit):
    q=normalize(query)
    best=q.new_full((len(q),),-torch.inf)
    for j,reference in enumerate(matrix.split(4608)):
        sim=q@normalize(reference).T
        if omit is not None and j==omit//2:
            offset=(omit%2)*features.N
            sim[:,offset:offset+features.N]=-torch.inf
        best=torch.maximum(best,sim.amax(1))
        del sim
    return (1.-best.clamp(-1,1)).view(-1,4).amax(1)


def compare(actual,expected):
    diff=(actual-expected).abs()
    gap=float(diff.max())
    assert gap<=1.e-5
    return int((diff!=0).sum()),gap


class Bank:
    def __init__(self,key,host,transform,audit):
        self.b=Product(key,FIELDS)
        self.t=transform
        self.audit=audit
        self.raw=[_upload(self.b.raw[f],host.device) for f in FIELDS]
        self.packed=[]
        self.meta=[]
        for layer,raw in zip(TAP,self.raw,strict=True):
            assert raw.shape==(self.b.n*features.N,features.D)
            packed,stats=features.reference(raw,self.t,audit)
            assert packed.shape==(len(features.ALL),len(raw),features.Q) and packed.dtype==raw.dtype==torch.bfloat16
            self.packed.append(packed)
            self.meta.append(dict(layer=layer,bank=sha_tensor(packed),**stats))
        self.bank=digest([(x["layer"],x["bank"]) for x in self.meta])

    def probe(self,which,q,omit,expected):
        assert q.shape==(features.N,features.D) and q.dtype==torch.bfloat16
        probes,exact=self.t.project(q,self.audit)
        bank=self.packed[which]
        if omit is not None:
            assert torch.equal(probes,bank[:,features.N*omit:features.N*(omit+1)])
        result=[];changes=0;peak=0.
        for query,all_rows in zip(probes,bank,strict=True):
            refs=features.omit_image(all_rows,omit)
            assert refs.shape==((self.b.n-int(omit is not None))*features.N,features.Q)
            actual=patch_scores(query,refs,576)[0]
            if self.audit:
                test=masked(query,all_rows,omit)
                diff,gap=compare(actual,test)
                changes+=diff
                peak=max(peak,gap)
            result.append(actual)
        rec=dict(masked_changes=changes,masked_gap=peak,masks=len(result) if self.audit else 0)
        if self.audit:
            raw=features.omit_image(self.raw[which],omit)
            full=patch_scores(q,raw,576)[0]
            count,gap=compare(full.cpu(),expected)
            assert omit is not None or gap==0.
            rnd=(probes[4:].transpose(0,1).float()-exact).abs()
            rec.update(full_changes=count,full_gap=gap,rounded=int(rnd.count_nonzero()),max_round=float(rnd.max()))
        return torch.stack(result),rec


def extract(r,host,bank,index):
    b=bank.b
    sig=None
    if r["role"]=="support":
        omit=b.ids.index(r["id"])
        x=b.receipt["refs"][omit]
        assert x["id"]==r["id"] and x["image"]==r["sha256"]
        patch=[raw.view(b.n,features.N,features.D)[omit] for raw in bank.raw]
        full=[torch.from_numpy(v) for v in b.normal[omit]]
        visual=x["visual_hash"]
    else:
        omit=None
        assert r["role"] in ("A","calibration")
        with rgb(r) as image:p=prepare(host,image,TAP,check=bank.audit)
        sig=prompt_signature(p)
        saved=verify_cache(r,index[r["id"]],b,sig,p)
        patch=[_patches(p.blocks[j],576,host.device,p.inverse) for j in TAP]
        full=[saved[k] for k in ("a",*FIELDS)]
        visual=sig["visual_hash"]
    layers=[];checks=[]
    for k,q in enumerate(patch):
        v,check=bank.probe(k,q,omit,full[k+1])
        layers.append(v)
        checks.append(check)
    mid=torch.stack(layers,1).cpu().reshape(-1,576)
    d=torch.cat([full[0][None],mid])
    assert d.shape==SHAPE and d.dtype==torch.float32 and torch.isfinite(d).all() and d.min()>=0 and d.max()<=2
    rec=dict(id=r["id"],role=r["role"],image=r["sha256"],key=b.name,n=b.n,support_index=omit,
             visual=visual,signature=digest(sig) if sig else None,query=[sha_tensor(q) for q in patch],
             merger=sha_tensor(full[0]),bank=bank.bank,checks=checks)
    return rec,d.numpy()


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    assert cfg["basis"]==features.fingerprint()
    items=part(queries(cfg),ex.i,ex.n)
    assert items and cfg["audit"]==(cfg["map_pool"]!="full")
    index=get_cache(cfg["prompt_source"])
    host=Host()
    transform=features.Transform(host.device)
    paths=[ex.w/f for f in FILES]
    bank=None
    with paths[0].open("xb") as out:
        for i,r in enumerate(items,1):
            key=product(r)
            if bank is None or key!=bank.b.name:
                bank=None
                bank=Bank(key,host,transform,cfg["audit"])
                append(paths[2],dict(key=key,bank=bank.bank,layers=bank.meta,n=bank.b.n))
            rec,d=extract(r,host,bank,index)
            rec.update(shard=ex.i,distances=save_block(out,d))
            append(paths[1],rec)
            if i==1 or i%20==0 or i==len(items):
                ex.progress(id=r["id"],rows=i,total=len(items),bytes=out.tell(),peak=torch.cuda.max_memory_allocated())
    ex.finish(paths,images=len(items),rows=len(items),id_hash=digest([r["id"] for r in items]),
              map_pool=cfg["map_pool"],arms=cfg["arms"],basis=cfg["basis"])


if __name__=="__main__":main()
