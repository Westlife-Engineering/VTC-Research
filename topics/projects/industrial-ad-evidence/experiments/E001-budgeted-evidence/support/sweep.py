"""J01. Resolve support, candidate coherence and aggregation with one shared encoder pass."""
import itertools
import json
import numpy as np
import torch
from torch.nn.functional import normalize
from common import OUT, expired, paired, parent_file, read_jsonl, save
from engine import Engine, tensor_hash
from evidence.memory import data, representation
from roles.data import load_rgb
from vision import prefix
from vision.grid import neighbors


def candidates(side,device):
    n=(side//28)**2
    far=neighbors(side,device)
    # Select all available cells in the square neighbourhood. No wrap or padding matches.
    take=(~far).float().topk(9).indices
    okay=(~far).gather(1,take)
    assert torch.equal(okay.sum(1),(~far).sum(1))
    perms=torch.tensor(list(itertools.permutations(range(4))),device=device)
    return take,okay,perms


def matrix(x,refs,region):
    take,okay,_=region
    b,n,k,c=refs.shape
    assert x.shape[0]==n and x.shape[-1]==c
    q=x.shape[1]
    blocks=[]
    # At 672 do not form a complete N*4 by 8*N*4 allocation.
    size=n if n<=196 else 144
    for i in range(0,n,size):
        z=x[i:i+size]
        sim=z.flatten(0,1) @ refs.view(-1,c).T
        sims=sim.view(len(z),q,b,n,k).permute(0,2,3,1,4)
        local=sims[torch.arange(len(z),device=x.device)[:,None],:,take[i:i+size]]
        # Advanced indexing brings N and neighbour axes to front.
        d=(1-local.permute(0,2,1,3,4)).masked_fill(~okay[i:i+size,None,:,None,None],torch.inf)
        blocks.append(d)
    return torch.cat(blocks)


def reductions(d,perms):
    # d: cells x references x 9 neighbours x 4 query phases x 4 reference phases
    near=d.amin(-1)
    patch=near.amin((1,2))
    controls={"independent":patch.amax(-1),"post_mean":patch.mean(-1),
              "same_object":near.amin(2).amax(-1).amin(1),
              "same_cell":near.amax(-1).amin((1,2)),
              "phase_cell":d.diagonal(dim1=-2,dim2=-1).amax(-1).amin((1,2)),
              "phase_independent":d.diagonal(dim1=-2,dim2=-1).amin((1,2)).amax(-1)}
    # Minimax bijection, all 24 exact solutions. The identity is one of these.
    values=d[...,torch.arange(4,device=d.device),perms].amax(-1)
    controls["bijection"]=values.amin((1,2,3))
    order=("independent","same_object","same_cell","bijection","phase_cell")
    stack=torch.stack([controls[k] for k in order])
    assert (stack[:-1]<=stack[1:]).all()
    return controls


def versions(x):
    raw=representation(x,"raw",int(len(x)**.5))
    pooled=representation(x,"cell",int(len(x)**.5))
    unit=normalize(raw.mean(1,keepdim=True),dim=-1)
    return raw,pooled,unit


def sweep(x,bank,region):
    q=versions(x)
    z=reductions(matrix(q[0],bank[0],region),region[-1])
    for i,name in ((1,"mean"),(2,"unit")):
        z["query_"+name]=matrix(q[i],bank[0],region).amin((1,2,3,4))
        z["both_"+name]=matrix(q[i],bank[i],region).amin((1,2,3,4))
        r=matrix(q[0],bank[i],region).amin((1,2,4))
        z["bank_"+name]=r.amax(-1)
        z["bank_"+name+"_post"]=r.mean(-1)
    return z


@torch.inference_mode()
def main(evaluate=sweep,prepare=None):
    sources=json.loads((OUT/"config.json").read_text())["parent_run_ids"]
    source=sources[0]
    assert len(sources)==1+(prepare is not None)
    h=json.loads(parent_file(source,"protocol.json").read_text())
    p,side=h["product"],h["side"]
    assert side in {392,672}
    refs,queries=data(p)
    assert h["ids"]==[r["id"] for r in queries] and h["references"]==[r["id"] for r in refs]
    paired(read_jsonl(parent_file(source,"predictions.jsonl")),queries)
    indexes=[h["channels"].index("20."+r+".eight") for r in ("raw","cell")]
    baseline=np.load(parent_file(source,"maps.npy"),allow_pickle=False)[:,indexes]
    e=Engine()
    region=candidates(side,e.device)
    def enc(r):
        st=prefix.advance(e,prefix.start(e,load_rgb(r),side),20)
        return st.raster()
    bank=[torch.stack(r) for r in zip(*(versions(enc(r)) for r in refs))]
    hashes=[tensor_hash(a) for a in bank]
    assert hashes[:2]==[h["bank_sha"]["20."+r] for r in ("raw","cell")]
    args=() if prepare is None else (prepare(side,e.device,region),)
    checks={}
    if prepare is not None:
        cfg=json.loads(parent_file(sources[1],"protocol.json").read_text())
        assert cfg["parent"]==source and cfg["ids"]==h["ids"] and cfg["hashes"]==hashes
        ctrl=np.load(parent_file(sources[1],"maps.npy"),allow_pickle=False)
        for a,b in (("even_joint","phase_cell"),("even_free","phase_independent")):
            checks[a]=ctrl[:,cfg["channels"].index(b)]
    maps=[]
    with (OUT/"predictions.jsonl").open("x") as stream:
        for i,row in enumerate(queries):
            expired()
            d=evaluate(enc(row),bank,region,*args)
            if i==0:
                names=list(d)
                save("protocol.json",dict(parent=source,channels=names,ids=h["ids"],product=p,side=side,
                                          references=h["references"],hashes=hashes,depth=20,n=(side//28)**2,k=0))
            assert list(d)==names
            x=torch.stack(list(d.values()))
            vec=x.cpu().numpy()
            for name,control in checks.items():
                assert np.array_equal(control[i],vec[names.index(name)])
            delta=np.abs(vec[[names.index("independent"),names.index("both_mean")]]-baseline[i])
            assert np.isfinite(vec).all()
            record=dict(id=row["id"],product=p,role=row["role"],sha=tensor_hash(x),max_abs=delta.max(1).tolist())
            stream.write(json.dumps(record)+"\n")
            stream.flush()
            maps.append(vec)
            if i%20==0:
                print(p,i,record["max_abs"])
    v=np.stack(maps)
    np.save(OUT/"maps.npy",v,allow_pickle=False)
    diff=np.abs(v[:,[names.index("independent"),names.index("both_mean")]]-baseline)
    save("summary.json",dict(product=p,side=side,objects=len(queries),shape=list(v.shape),
                           checks=list(checks),max_abs=diff.max((0,2)).tolist(),objects_diff=(diff.max(2)>0).sum(0).tolist(),
                           peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
