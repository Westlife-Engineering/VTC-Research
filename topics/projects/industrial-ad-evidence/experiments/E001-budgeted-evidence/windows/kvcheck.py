"""L12. Q always comes from the 9 selected windows. Only background K/V vary."""
import argparse
import json
import torch
import numpy as np
from common import OUT,save,paired,parent_file,read_jsonl,expired
from engine import Engine,tensor_hash
from evidence.memory import data
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read
from windows.early import prepare,advance,rotary,take,sparse_map,put
from windows.halo import ranked,mixed,unpack
from windows.kv import variant,background,project,cached,attention_mask

NAMES=("own","real","real_key","real_value","pooled","per_window","repeat","compress","cache")


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pilot",action="store_true")
    args=ap.parse_args()
    choice,match,*prior=parents()
    c=read(choice,"protocol.json")
    p=c["product"]
    refs,rows=data(p)
    early=read_jsonl(parent_file(choice,"predictions.jsonl"))
    paired(early,rows)
    base=np.load(parent_file(choice,"maps.npy"),allow_pickle=False)
    assert c["references"]==[r["id"] for r in refs]
    fit=read(match,p+".json")["scales"]
    if args.pilot:
        ix=[0,1,16,17]
        base=base[ix]
        rows=[rows[i] for i in ix]
        early=[early[i] for i in ix]
    e=Engine()
    banks,norm,delta,_=prepare(e,refs,layers=(8,23))
    assert tensor_hash(norm)==c["normal"] and tensor_hash(delta)==c["delta"]
    block=e.vi.blocks[15]
    with torch.inference_mode():
        st=packed.start(e,load_rgb(refs[0]),672)
        _,kc,vc=project(block,norm,st.rotary)
        memory=kc.contiguous(),vc.contiguous()
        mask=attention_mask(576,27,e.device,torch.float16)
    save("protocol.json",dict(product=p,source=choice,match=match,ids=[r["id"] for r in rows],
                              references=c["references"],fit=fit,pilot=args.pilot,channels=NAMES,
                              cached_bytes=sum(t.numel()*t.element_size() for t in memory)))
    maps=[]
    errors=[]
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            expired()
            st=packed.start(e,load_rgb(r),672)
            packed.advance(e,st,8)
            first=banks[8].lookup(st.x)
            ids=ranked(first,9)
            assert ids.tolist()==early[i]["ids"]
            rest=background(ids)
            rot=rotary(st,ids)
            subset=advance(e,take(st.x,ids),rot,8,15)
            whole=put((st.x.float()+delta).half(),ids,subset)
            q,k,v=project(block,whole,st.rotary)
            truth=packed.advance(e,st,15).x
            qr,kr,vr=project(block,truth,st.rotary)
            q=take(q,ids)
            assert torch.equal(subset,take(truth,ids)) and torch.equal(q,take(qr,ids))
            vec=[]; err={}
            for m in NAMES:
                if m=="cache":
                    out=cached(block,subset,rot,ids,memory)
                else:
                    out=variant(m,block,subset,q,(k,v),(kr,vr),ids,rest,whole,st.rotary,mask)
                late=banks[23].lookup(advance(e,out,rot,16,23),ids)
                sparse=sparse_map(late,ids,st).cpu().numpy()
                pick=sparse>-10
                if m in ("own","real"):
                    check="delta.23" if m=="own" else "exact.23"
                    assert np.array_equal(sparse,base[i,c["channels"].index(check)])
                if m=="repeat":
                    repeated=sparse
                d=abs(sparse[pick]-base[i,c["channels"].index("23")][pick])
                err[m]=dict(mean=float(d.mean()),peak=float(d.max()))
                if m in ("cache","compress"):
                    control=base[i,c["channels"].index("normal.23")] if m=="cache" else repeated
                    err[m]["pair_max"]=float(abs(sparse-control).max())
                vec.append(unpack(mixed(first,late,fit["8"],fit["23"],ids),st))
            mat=torch.stack(vec)
            assert torch.isfinite(mat).all()
            maps.append(mat.cpu().numpy())
            errors.append(err)
            rec=dict(id=r["id"],role=r["role"],product=p,error=err,sha=tensor_hash(mat))
            f.write(json.dumps(rec,allow_nan=False)+"\n")
            f.flush()
            if i%40==0:
                print(p,i,len(rows),err["cache"],err["compress"])
    np.save(OUT/"maps.npy",np.stack(maps),allow_pickle=False)
    save("summary.json",dict(product=p,n=len(rows),pilot=args.pilot,
                              max_abs={m:max(d[m]["pair_max"] for d in errors) for m in ("cache","compress")},
                              peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
