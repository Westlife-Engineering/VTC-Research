"""H03. Separate image-specific centering from removal of an invariant channel offset.

Test 392^2 only. Keep pre-normalization norms. A norm trim affects the estimated
centre only, never drops a query patch from the retrieval step.
Also cross each normal fit pool with the old and new reference banks.
"""
import json
import numpy as np
import torch
import torch.nn.functional as F

from common import PRODUCTS, OUT, expired, paired, product_rows, save
from engine import Engine, tensor_hash
from evidence.memory import reference_distance
from evidence.verify import groups, load_map
from roles.data import load_rgb
from scorecard import parents, read
from vision import prefix
from vision.grid import neighbors

SIDE=392
DEPTHS=(16,17,18,19,20,21,22,23,24)
ARMS=("raw","dc","unit","trim","fixed","blend")
FULL=(16,20,24)


def features(v,mean):
    x=v.float()
    length=x.norm(dim=-1,keepdim=True)
    u=F.normalize(x,dim=-1)
    mu=x.mean((0,1),keepdim=True)
    med=length.median()
    bound=med*2
    w=(bound/length.clamp_min(1e-6)).clamp_max(1)
    trim=(x*w).sum((0,1),keepdim=True)/w.sum()
    center=u.mean((0,1),keepdim=True)
    z=(x-mu,u-center,x-trim,x-mean,x-.5*mu)
    vec=torch.stack([u]+[F.normalize(t,dim=-1) for t in z])
    inds=torch.topk(length.view(-1),8).indices
    stats=torch.stack([med,length.max(),(length>bound).float().mean(),mu.norm(),trim.norm(),center.norm(),
                       (mu-mean).norm(),(trim-mu).norm(),torch.cosine_similarity(mu,mean,dim=-1).squeeze(),
                       x.reshape(-1,x.size(-1))[inds].sum(0).norm()/x.sum((0,1)).norm().clamp_min(1e-6)])
    return vec,stats,inds


def get_output(v,refs,far):
    return reference_distance(v,refs,far).amin(0).amax(-1)


@torch.inference_mode()
def main():
    base=parents()[0]
    p,side,rows,h,g,names,maps=load_map(base)
    assert side==SIDE
    original=product_rows(p,"manifest" if p in PRODUCTS else "extension")
    old=original["ref"]
    oldfit=original["fit"]
    new=groups(p)[3]
    queries=rows+h+oldfit
    assert len({r["group"] for r in old+new+queries})==len(old+new+queries)
    e=Engine()
    far=neighbors(side,e.device)
    def encode(row):
        state=prefix.start(e,load_rgb(row),side)
        return {d:prefix.advance(e,state,d).raster() for d in DEPTHS}
    ref=[encode(r) for r in new]
    oldref=[encode(r) for r in old]
    means={d:torch.stack([z[d].float() for z in ref]).mean((0,1,2),keepdim=False)[None,None] for d in DEPTHS}
    banks={}
    initial={}
    for d in DEPTHS:
        banks[d]=torch.stack([features(z[d],means[d])[0] for z in ref],1).contiguous()
        if d in FULL:
            assert tensor_hash(banks[d][0])==read(base,"protocol.json")["bank_sha"][f"{d}.raw"]
            assert tensor_hash(banks[d][1])==read(base,"protocol.json")["bank_sha"][f"{d}.dc"]
            initial[d]=torch.stack([F.normalize(t[d].float(),dim=-1) for t in oldref])
    del ref,oldref
    save("design.json",dict(p=p,side=side,depths=DEPTHS,full=FULL,arms=ARMS,parent=base,
         statistics=["median","max","share_above_twice_median","mu_norm","trim_norm","unit_mu_norm",
                     "mu_bank_gap","trim_gap","mu_bank_cosine","norm_8_sum_over_norm_sum"],
         normal_banks=[[r["id"] for r in b] for b in (new,old)],ids=[r["id"] for r in queries]))
    values=[];prior=[];meta=[];locs=[]
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,row in enumerate(queries):
            expired()
            layers=encode(row)
            heat=[];oldheat=[];stats=[];ix=[]
            for d in DEPTHS:
                ftr,info,top=features(layers[d],means[d])
                heat.append(torch.stack([get_output(v,b,far) for v,b in zip(ftr,banks[d],strict=True)]))
                if d in FULL:
                    oldheat.append(get_output(ftr[0],initial[d],far))
                stats.append(info)
                ix.append(top)
            x=torch.stack(heat).cpu().numpy()
            assert np.isfinite(x).all()
            if i<len(maps):
                for d in FULL:
                    for j in (0,1):
                        before=maps[i,names.index(f"{d}.{ARMS[j]}.eight")]
                        assert np.array_equal(x[DEPTHS.index(d),j],before)
            values.append(x)
            prior.append(torch.stack(oldheat).cpu().numpy())
            meta.append(torch.stack(stats).cpu().numpy())
            locs.append(torch.stack(ix).cpu().numpy())
            f.write(json.dumps(dict(id=row["id"],role=row["role"],product=p,k=0))+"\n")
            if i%20==0:
                f.flush()
                print(p,i,len(queries))
    np.savez(OUT/"arrays.npz",x=np.stack(values),old=np.stack(prior),statistics=np.stack(meta),ix=np.stack(locs))
    save("summary.json",dict(product=p,n=len(queries),shape=list(np.stack(values).shape),
                              peak_mib=torch.cuda.max_memory_allocated()/2**20,checks=len(maps)*6))


if __name__=="__main__":
    main()
