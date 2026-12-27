"""L11. Fixed routing budget. Context and selection controls are factored."""
import json
import numpy as np
import torch
from common import OUT,PRODUCTS,EXPAND,expired,save,parent_file,read_jsonl,paired
from engine import Engine,tensor_hash
from evidence.memory import data
from kernels import packed
from roles.data import load_rgb
from scorecard import read,parents
from windows.early import prepare,context,advance,rotary,take,sparse_map
from windows.halo import ranked,mixed,unpack
from windows.policies import routes


@torch.inference_mode()
def main():
    source,match=parents()
    c=read(source,"protocol.json")
    p=c["product"]
    products=PRODUCTS+EXPAND
    other=products[(products.index(p)+1)%len(products)]
    own,rows=data(p)
    foreign,_=data(other)
    assert c["references"]==[r["id"] for r in own]
    assert len(foreign)==8 and all(r["role"]=="extra" and r["official_pool"]=="train" for r in foreign)
    early=read_jsonl(parent_file(source,"predictions.jsonl"))
    paired(early,rows)
    base=np.load(parent_file(source,"maps.npy"),allow_pickle=False)
    old=read(match,p+".json")
    assert read(match)["index"][p]==source and old["ids"]==[r["id"] for r in rows]
    fit=old["scales"]
    e=Engine()
    _,_,wrong,_=prepare(e,foreign,layers=())
    banks,normal,delta,hashes=prepare(e,own,layers=(8,23))
    assert tensor_hash(delta)==c["delta"] and all(c["bank_sha"][str(k)]==v for k,v in hashes.items())
    shift=delta.view(6,6,64,1280).roll(shifts=3,dims=1).view_as(delta)
    bias=delta.mean(0,keepdim=True)
    swaps=routes(rows,np.array([r["ids"]+sorted(set(range(36))-set(r["ids"])) for r in early]),1)
    alt={k:torch.tensor(np.sort(swaps[k][:,:9],axis=1),device=e.device) for k in ("middle","swap0")}
    variants=dict(own=delta,bias=bias,shift=shift,foreign=wrong,middle=delta,swap0=delta)
    save("protocol.json",dict(product=p,source=source,match=match,foreign=other,ids=old["ids"],
                               references=c["references"],foreign_refs=[r["id"] for r in foreign],fit=fit,
                               channels=list(variants),hashes={k:tensor_hash(v) for k,v in variants.items()}))
    maps=[]
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            expired()
            st=packed.start(e,load_rgb(r),672,check=i==0)
            packed.advance(e,st,8)
            z=banks[8].lookup(st.x)
            ids=ranked(z,9)
            assert ids.tolist()==early[i]["ids"]
            vec=[]; err={}
            for key,d in variants.items():
                keep=alt[key][i] if key in alt else ids
                rot=rotary(st,keep)
                x=advance(e,take(st.x,keep),rot,8,15)
                out=context(e,"delta",st.x,None,x,keep,st.rotary,rot,normal,d)
                y=advance(e,out,rot,16,23)
                late=banks[23].lookup(y,keep)
                sparse=sparse_map(late,keep,st).cpu().numpy()
                pos=sparse>-10
                if key=="own":
                    assert np.array_equal(sparse,base[i,c["channels"].index("delta.23")])
                gap=np.abs(sparse[pos]-base[i,c["channels"].index("23")][pos])
                err[key]=dict(mean=float(gap.mean()),peak=float(gap.max()))
                vec.append(unpack(mixed(z,late,fit["8"],fit["23"],keep),st))
            x=torch.stack(vec)
            assert torch.isfinite(x).all()
            maps.append(x.cpu().numpy())
            row=dict(id=r["id"],role=r["role"],product=p,error=err,sha=tensor_hash(x))
            f.write(json.dumps(row,allow_nan=False)+"\n")
            f.flush()
            if i%40==0:
                print(p,i,len(rows),err["own"],err["foreign"])
    np.save(OUT/"maps.npy",np.stack(maps),allow_pickle=False)
    save("summary.json",dict(n=len(rows),product=p,foreign=other,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
