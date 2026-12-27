"""Q22. Compare equal-size, physically compact middle-layer searches on a fresh tower."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from audit_gpu import verify_cache
from control import R,append,get,sha,digest
from runio import Shard,product,rgb,sha_tensor
from worker import get_cache
from frontend import Product,Host,prepare,prompt_signature,_upload,_patches,normalize,patch_scores,TAP
from map_store import part,save_block
import row_memory as mem
import spatial_mean as spatial
from row_verify import queries,FILES,SHAPE


def masked_scores(q,raw,indices):
    """Independent audit: preserve original GEMM dimensions, mask refs before reducing."""
    assert raw.ndim==2 and raw.dtype==torch.bfloat16
    keep=torch.zeros(len(raw),dtype=torch.bool,device=q.device)
    keep[indices]=True
    query=normalize(q)
    best=query.new_full((len(q),),-torch.inf)
    for chunk,mask in zip(raw.split(4608),keep.split(4608),strict=True):
        sim=query @ normalize(chunk).T
        sim.masked_fill_(~mask[None],-torch.inf)
        best=torch.maximum(best,sim.amax(1))
        del sim
    assert torch.isfinite(best).all()
    return (1.-best.clamp(-1,1)).view(-1,4).amax(1)


def measure(q,raw,kept,omit,*,audit):
    """The producer receives no record, product labels or image metadata."""
    distances=[];checks=0;changed=0;peak=0.
    for mode,indices in kept.items():
        cols=mem.leave_out(indices,omit)
        compact=raw.index_select(0,cols.to(raw.device))
        d=patch_scores(q,compact,mem.CELLS)[0]
        if audit:
            test=masked_scores(q,raw,cols.to(raw.device))
            gap=float((d-test).abs().max())
            assert gap<=1.e-5
            peak=max(peak,gap)
            changed+=int((d!=test).sum())
            checks+=1
        distances.append(d)
    return torch.stack(distances),dict(checks=checks,changed=changed,peak=peak)


class Bank:
    def __init__(self,key,cfg,stats,host):
        self.b=Product(key,mem.FIELDS)
        assert set(mem.FIELDS)==set(self.b.raw) and self.b.n==stats["n"]
        path=R/cfg["row_directory"]/(key+".npy")
        assert sha(path)==stats["sha256"]
        local=torch.from_numpy(np.load(path,allow_pickle=False))
        self.kept=mem.rebuild(self.b,stats,local)
        self.images=stats["whole"]
        self.full=[_upload(self.b.raw[f],host.device) for f in mem.FIELDS]
        self.spatial=[spatial.Reference(x.view(self.b.n,mem.LENGTH,mem.WIDTH)) for x in self.full]

    def probe(self,q,omit,saved,*,audit):
        count=mem.sizes(self.b.n,self.images,omit)
        distances=[];checks=[]
        for k,query in enumerate(q):
            assert query.shape==(mem.LENGTH,mem.WIDTH) and query.dtype==torch.bfloat16
            ids={mode:v[k] for mode,v in self.kept.items()}
            assert tuple(ids)==mem.POLICIES
            assert all(len(mem.leave_out(i,omit))==count[mode] for mode,i in ids.items())
            raw=self.full[k]
            d,info=measure(query,raw,ids,omit,audit=audit)
            extra=self.spatial[k].maps(query,omit)
            assert extra.shape==(len(spatial.MODES),mem.CELLS)
            if audit:
                direct=spatial.direct(query,raw.view(self.b.n,mem.LENGTH,mem.WIDTH),omit)
                peak=float((extra-direct).abs().max())
                assert peak<=1.e-5
                info.update(spatial_gap=peak,spatial_changes=int((extra!=direct).sum()))
                original=torch.arange(len(raw))
                original=mem.leave_out(original,omit)
                complete=patch_scores(query,raw.index_select(0,original.to(raw.device)),mem.CELLS)[0]
                expected=saved[mem.FIELDS[k]] if omit is None else torch.from_numpy(self.b.normal[omit,k+1])
                gap=float((complete.cpu()-expected).abs().max())
                assert gap<=1.e-5 and (omit is not None or gap==0.)
                info.update(full_gap=gap,full_changes=int((complete.cpu()!=expected).sum()))
            distances.append(torch.cat([d,extra]))
            checks.append(info)
        return torch.stack(distances,1),checks,count


def extract(r,host,bank,index,*,audit):
    sid=r["id"];b=bank.b;omit=None;sig=None;saved=None
    if r["role"]=="support":
        omit=b.ids.index(sid)
        ref=b.receipt["refs"][omit]
        assert sid==ref["id"] and r["sha256"]==ref["image"]
        q=[x.view(b.n,mem.LENGTH,-1)[omit] for x in bank.full]
        merger=torch.from_numpy(b.normal[omit,0])
        visual=ref["visual_hash"]
    else:
        assert r["role"] in ("calibration","A")
        with rgb(r) as image:
            p=prepare(host,image,TAP,check=audit)
        sig=prompt_signature(p)
        saved=verify_cache(r,index[sid],b,sig,p)
        q=[_patches(p.blocks[j],576,host.device,p.inverse) for j in TAP]
        merger=saved["a"]
        visual=sig["visual_hash"]
    layers,checks,count=bank.probe(q,omit,saved,audit=audit)
    distances=torch.cat([merger[None],layers.cpu().reshape(-1,mem.CELLS)])
    assert distances.shape==SHAPE and distances.dtype==torch.float32
    assert torch.isfinite(distances).all() and distances.min()>=0 and distances.max()<=2
    row=dict(id=sid,key=b.name,role=r["role"],support_index=omit,n=b.n,image=r["sha256"],
             query=[sha_tensor(x) for x in q],visual=visual,signature=digest(sig) if sig else None,
             checks=checks,row_counts=count,merger=sha_tensor(merger))
    return row,distances.numpy()


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    items=part(queries(cfg),ex.i,ex.n)
    assert items and cfg["audit"]==(cfg["map_pool"]!="full")
    index=get_cache(cfg["prompt_source"])
    catalog=get(R/cfg["row_directory"]/"summary.json")
    assert catalog["methods"]==list(mem.POLICIES)
    host=Host();bank=None
    paths=[ex.w/f for f in FILES]
    with paths[0].open("xb") as out:
        for i,r in enumerate(items,1):
            key=product(r)
            if bank is None or key!=bank.b.name:
                bank=None
                bank=Bank(key,cfg,catalog["products"][key],host)
            rec,d=extract(r,host,bank,index,audit=cfg["audit"])
            rec.update(shard=ex.i,distances=save_block(out,d))
            append(paths[1],rec)
            if i==1 or i%20==0 or i==len(items):
                ex.progress(id=r["id"],rows=i,total=len(items),bytes=out.tell(),peak=torch.cuda.max_memory_allocated())
    ex.finish(paths,images=len(items),rows=len(items),id_hash=digest([r["id"] for r in items]),
              map_pool=cfg["map_pool"],arms=cfg["arms"])


if __name__=="__main__":
    main()
