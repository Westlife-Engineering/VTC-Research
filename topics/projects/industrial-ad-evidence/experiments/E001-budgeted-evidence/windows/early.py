"""L08. First global block routing and interventions on the second global block.

Cost of the full counterfactual graph is never treated as that of one policy.
"""
import argparse
import json
import numpy as np
import torch
from common import OUT,save,paired,parent_file,read_jsonl,expired
from engine import Engine,tensor_hash
from evidence.memory import data,representation
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read
from windows.local import verify,lattice,take,schedule
from windows.halo import ranked,unpack
from windows.runtime import block_bank

CONTEXTS=("exact","crop","stale","normal","delta")
LAYERS=(8,15,16,23)


def put(x,ids,values):
    """Preserve each window's original position. x is [2304,D]."""
    return x.view(36,64,-1).index_copy(0,ids,values.view(len(ids),64,-1)).view_as(x)


def rotary(st,ids):
    return tuple(take(x,ids) for x in st.rotary)


def advance(e,x,rot,begin,end):
    assert (begin,end) in [(8,15),(16,23)]
    assert not set(range(begin,end)).intersection(e.vi.fullatt_block_indexes)
    cfg=schedule(len(x)//64)
    for i in range(begin,end):
        x=packed._step(e.vi.blocks[i],x,rot,cfg)
    return x


def global_query(block,whole,rot,ids):
    """Exact block algebra for selected query rows, K,V projected from the full state."""
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
    op=block.attn
    q,k,v=op.qkv(block.norm1(whole)).reshape(len(whole),3,op.num_heads,-1).unbind(1)
    q,k=apply_rotary_pos_emb_vision(q,k,*rot)
    current=take(whole,ids)
    out=packed.batch(take(q,ids)[None],k[None],v[None])
    y=current+op.proj(out.reshape(len(current),-1))
    return y+block.mlp(block.norm2(y))


def context(e,mode,base,true15,subset,ids,rot,local_rot,normal,delta):
    block=e.vi.blocks[15]
    if mode=="crop":
        return packed._step(block,subset,local_rot,None)
    if mode=="exact":
        assert true15 is not None
        source=true15
    elif mode=="normal":
        source=normal
    elif mode=="stale":
        source=base
    elif mode=="delta":
        source=(base.float()+delta).half()
    else:
        raise ValueError(mode)
    return global_query(block,put(source,ids,subset),rot,ids)


def prepare(e,refs,layers=LAYERS):
    vals={k:[] for k in layers}
    mid=[]
    diff=[]
    for row in refs:
        st=packed.start(e,load_rgb(row),672)
        for k in LAYERS:
            packed.advance(e,st,k)
            if k in vals:
                vals[k].append(representation(st.raster(),"raw",24))
            if k==8:
                old=st.x
            if k==15:
                mid.append(st.x.float())
                diff.append(st.x.float()-old.float())
    raw={k:torch.stack(v) for k,v in vals.items()}
    hashes={k:tensor_hash(z) for k,z in raw.items()}
    return (dict((k,block_bank(z)) for k,z in raw.items()),torch.stack(mid).mean(0).half(),
            torch.stack(diff).mean(0),hashes)


def sparse_map(v,ids,st):
    x=v.new_full((36,16),-10.)
    return unpack(x.index_copy_(0,ids,v),st)


def compare(y,true):
    d=y.float()-true.float()
    return dict(max_abs=float(d.abs().max()),relative=float(d.norm()/true.float().norm()),same=bool(torch.equal(y,true)))


def sample(e,r,banks,normal,delta,check):
    st=packed.start(e,load_rgb(r),672,check=check)
    if check:
        verify(e,st,lattice(e.device))
    packed.advance(e,st,8)
    x8=st.x
    early=banks[8].lookup(x8)
    ids=ranked(early,9)
    rot=rotary(st,ids)
    sparse=advance(e,take(x8,ids),rot,8,15)
    z={"8":unpack(early,st)}
    truth={}
    for k in (15,16,23):
        packed.advance(e,st,k)
        truth[k]=st.x
        z[str(k)]=unpack(banks[k].lookup(st.x),st)
    errs={"15":compare(sparse,take(truth[15],ids))}
    for m in CONTEXTS:
        selected=context(e,m,x8,truth[15],sparse,ids,st.rotary,rot,normal,delta)
        for k in (16,23):
            if k==23:
                selected=advance(e,selected,rot,16,23)
            est=banks[k].lookup(selected,ids)
            label=f"{m}.{k}"
            z[label]=sparse_map(est,ids,st)
            err=compare(selected,take(truth[k],ids))
            positions=z[label]>-10.
            err["map_max"]=float((z[label]-z[str(k)])[positions].abs().max())
            errs[label]=err
    return torch.stack(list(z.values())).cpu().numpy(),list(z),ids.tolist(),errs


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pilot",action="store_true")
    args=ap.parse_args()
    source=parents()[0]
    cfg=read(source,"protocol.json")
    p=cfg["product"]
    refs,rows=data(p)
    assert cfg["ids"]==[r["id"] for r in rows] and cfg["references"]==[r["id"] for r in refs]
    pred=read_jsonl(parent_file(source,"predictions.jsonl"))
    paired(pred,rows)
    base=np.load(parent_file(source,"maps.npy"),allow_pickle=False)
    if args.pilot:
        ix=[0,1,16,17]
        rows=[rows[i] for i in ix]
        base=base[ix]
    e=Engine()
    banks,norm,diff,hashes=prepare(e,refs)
    for k in (16,23):
        assert hashes[k]==cfg["bank_sha"][str(k)]
    all_maps=[]
    records=[]
    with (OUT/"predictions.jsonl").open("x") as stream:
        for i,r in enumerate(rows):
            expired()
            x,keys,ids,errors=sample(e,r,banks,norm,diff,i==0)
            assert np.isfinite(x).all()
            for k in (16,23):
                assert np.array_equal(x[keys.index(str(k))],base[i,cfg["blocks"].index(k)])
            if i==0:
                names=keys
                save("protocol.json",dict(product=p,source=source,pilot=args.pilot,bank_sha=hashes,
                      ids=[r["id"] for r in rows],references=cfg["references"],channels=names,context=CONTEXTS,
                      normal=tensor_hash(norm),delta=tensor_hash(diff)))
            assert keys==names
            record=dict(id=r["id"],product=p,role=r["role"],sha=tensor_hash(torch.from_numpy(x)),ids=ids,errors=errors)
            stream.write(json.dumps(record,allow_nan=False)+"\n")
            stream.flush()
            all_maps.append(x)
            records.append(record)
            if i%20==0:
                print(p,i,len(rows),[(k,round(d["relative"],5)) for k,d in errors.items()])
    np.save(OUT/"maps.npy",np.stack(all_maps),allow_pickle=False)
    stats={}
    for k in records[0]["errors"]:
        same=sum(r["errors"][k]["same"] for r in records)
        stats[k]={v:max(r["errors"][k][v] for r in records) for v in records[0]["errors"][k] if v!="same"}
        stats[k]["same"]=same
    save("summary.json",dict(product=p,n=len(rows),pilot=args.pilot,stats=stats,
                              peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
