"""H04. Locate the layer-18 norm transition and intervene before continuation.

No weighting by anomaly labels. Same intervention rule on the eight memory images
and all fit, development, and visibility queries. Control positions are selected
by a fixed seed from the remaining region. No query IDs influence this choice.
"""
from dataclasses import replace
import json
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT, expired, save
from evidence.verify import load_map,groups
from evidence.memory import representation,reference_distance
from engine import Engine,tensor_hash
from roles.data import load_rgb
from scorecard import parents
from vision import prefix
from vision.grid import neighbors

ARMS=("original","scale","prototype","bypass","shuffle","scale_other","prototype_other","bypass_other","shuffle_other")
TAPS=(20,24)
GRID=14


def take(x,sd):
    return x.reshape(-1,4,x.shape[-1]).index_select(0,sd.inverse).flatten(0,1)


def encode(e,row,perm):
    rgb=load_rgb(row)
    sd=prefix.advance(e,prefix.start(e,rgb,392),17)
    b=e.vi.blocks[17]
    assert 17 not in e.vi.fullatt_block_indexes
    x=sd.x
    mid=x+b.attn(b.norm1(x),cu_seqlens=sd.window,rotary_pos_emb=None,position_embeddings=sd.rotary)
    final=mid+b.mlp(b.norm2(mid))
    assert torch.equal(final,prefix.advance(e,sd,18).x)
    a,m,z=[take(u,sd).float() for u in (x,mid,final)]
    lengths=torch.stack([u.norm(dim=-1) for u in [a,m,z,m-a,z-m]])
    norms=lengths[2]
    large=norms>10*norms.median()
    ix=large.nonzero().flatten()
    assert 0<=len(ix)<len(a)//2
    other=perm[~large[perm]][:len(ix)]
    # Permute only directions, preserving row-wise norm. A fixed roll is independent of the image.
    assert not large[other].any() and len(other)==len(ix)
    return sd,(m,z),ix,other,lengths


def ablate(pair,ix,arm,prototype):
    mid,x=pair
    z=x.clone()
    if arm=="original" or len(ix)==0:
        return x
    mode=arm.split("_")[0]
    norms=x[ix].norm(dim=-1,keepdim=True)
    if mode=="scale":
        z[ix]=x[ix]/32
    elif mode=="bypass":
        z[ix]=mid[ix]
    elif mode=="prototype":
        z[ix]=norms*prototype
    elif mode=="shuffle":
        z[ix]=norms*F.normalize(x[ix].roll(1,0),dim=-1)
    else:
        raise ValueError(mode)
    return z


def forward(e,entry,arm,proto,language):
    sd,pair,large,other,_=entry
    u=ablate(pair,other if arm.endswith("other") else large,arm,proto)
    win=u.half().reshape(-1,4,1280).index_select(0,sd.inverse.argsort()).reshape(-1,1280)
    if arm=="original":
        assert torch.equal(win,sd.x)
    st=replace(sd,x=win)
    taps=torch.stack([representation(prefix.advance(e,st,k).raster(),"raw",GRID) for k in TAPS])
    if not language:
        return taps,None
    return taps,prefix.merger(e,prefix.advance(e,st,32))


@torch.inference_mode()
def main():
    base=parents()[0]
    p,side,rows,h,g,names,maps=load_map(base)
    assert side==392
    ref=groups(p)[3]
    e=Engine()
    perm=torch.tensor(np.random.default_rng(4404).permutation(784),device=e.device)
    entries=[encode(e,r,perm) for r in ref]
    # One invariant direction, fit once from normal reference tokens only.
    high=torch.cat([v[1][1][v[2]] for v in entries])
    assert len(high)>0
    proto=F.normalize(F.normalize(high,dim=-1).mean(0),dim=-1)
    far=neighbors(side,e.device)
    bank={a:torch.stack([forward(e,t,a,proto,False)[0] for t in entries],1).contiguous() for a in ARMS}
    p0=e.prepare(load_rgb(ref[0]),side)
    p0.pop("blocks")
    assert torch.equal(forward(e,entries[0],"original",proto,True)[1],p0["visual"])
    save("design.json",dict(product=p,parent=base,side=side,arms=ARMS,taps=TAPS,threshold=10,divisor=32,
                            references=[r["id"] for r in ref],reference_high=[len(t[2]) for t in entries],
                            prototype=tensor_hash(proto),position_seed=4404,
                            stages=["after17","after18attn","after18mlp","attn_update","mlp_update"]))
    del entries
    fields=[];normdata=[]
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,row in enumerate(rows+h):
            expired()
            entry=encode(e,row,perm)
            st,pair,large,other,lengths=entry
            norms=lengths.cpu().numpy()
            similarity=(F.normalize(pair[1][large],dim=-1)@proto).cpu().tolist()
            scores={}
            layers=[]
            for arm in ARMS:
                expired()
                taps,vis=forward(e,entry,arm,proto,True)
                scores[arm]=e.read(p0,vis)["score"]
                m=torch.stack([reference_distance(x,b,far).amin(0).amax(-1)
                               for x,b in zip(taps,bank[arm],strict=True)])
                layers.append(m)
            response=torch.stack(layers).cpu().numpy()
            for k,depth in enumerate(TAPS):
                assert np.array_equal(response[0,k],maps[i,names.index(f"{depth}.raw.eight")])
            assert np.isfinite(norms).all() and np.isfinite(response).all()
            fields.append(response)
            normdata.append(norms)
            out=dict(id=row["id"],role=row["role"],product=p,indices=large.tolist(),other=other.tolist(),
                     similarity=similarity,scores=scores)
            f.write(json.dumps(out,allow_nan=False)+"\n")
            f.flush()
            if i%10==0:
                print(p,i,len(rows+h),len(large),torch.cuda.max_memory_allocated()/2**20)
    np.savez(OUT/"arrays.npz",maps=np.stack(fields),norms=np.stack(normdata))
    save("summary.json",dict(product=p,queries=len(fields),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                              verified=len(fields)*2,full=196,lm=True))


if __name__=="__main__":
    main()
