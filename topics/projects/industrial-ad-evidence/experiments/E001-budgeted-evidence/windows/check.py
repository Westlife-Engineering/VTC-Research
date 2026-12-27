"""L01. Independent exactness audit. Store the dense maps and real selected scores."""
import argparse
import json
import numpy as np
import torch
from common import OUT,expired,paired,parent_file,read_jsonl,save
from engine import Engine,tensor_hash
from evidence.memory import data,representation
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read
from vision.grid import neighbors
from windows.local import distance,lattice,local,rank,verify

TAPS=(16,20,23,24)
COUNTS=(1,4,9,18,36)


def bank_for(e,rows,side=672,layers=TAPS):
    banks={k:[] for k in layers}
    for row in rows:
        st=packed.start(e,load_rgb(row),side,check=True)
        for k in layers:
            x=packed.advance(e,st,k,tile=0 if side==392 else None)
            banks[k].append(representation(x.raster(),"raw",side//28))
    return {k:torch.stack(v) for k,v in banks.items()}


def audit(e,st,banks,far,cells,hook):
    verify(e,st,cells)
    output={16:distance(st.raster(),banks[16],far)}
    order=rank(output[16],cells)
    assert torch.equal(order.sort().values,torch.arange(36,device=e.device))
    recorded=[]
    handles=[]
    if hook:
        for i in range(16,24):
            handles.append(e.vi.blocks[i].attn.qkv.register_forward_pre_hook(
                lambda mod,x,i=i:recorded.append([i+1,*x[0].shape])))
    tests={}
    for n in COUNTS:
        ids=order[:n].sort().values
        tests[n]=local(e,st,ids,taps=(20,23),counterexample=True)
    for h in handles:
        h.remove()
    if hook:
        assert recorded==[[i,64*n,1280] for n in COUNTS for i in range(17,25)]
    scores={}
    for k in TAPS[1:]:
        y=packed.advance(e,st,k).raster()
        output[k]=distance(y,banks[k],far)
        for n in COUNTS:
            idx=cells[order[:n].sort().values].flatten()
            x=tests[n][k]
            err=(x.float()-y.index_select(0,idx).float())
            actual=distance(x,banks[k],far,idx)
            expected=output[k].index_select(0,idx)
            scores[f"{k}@{n}"]=dict(max_abs=float(err.abs().max()),rel=float(err.norm()/x.float().norm()),
                                     map_abs=float((actual-expected).abs().max()),
                                     same=bool(torch.equal(x,y.index_select(0,idx))),
                                     top2=float(actual.topk(2).values.double().mean()),
                                     top2_dense=float(expected.topk(2).values.double().mean()),
                                     actual=tensor_hash(actual),dense=tensor_hash(expected))
    return torch.stack(list(output.values())).cpu().numpy(),order.tolist(),scores,recorded


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--pilot",action="store_true")
    a=ap.parse_args()
    h=parents()[0]
    source=read(h,"protocol.json")
    p=source["product"]
    assert source["side"]==672
    refs,rows=data(p)
    assert source["ids"]==[r["id"] for r in rows] and source["references"]==[r["id"] for r in refs]
    paired(read_jsonl(parent_file(h,"predictions.jsonl")),rows)
    base=np.load(parent_file(h,"maps.npy"),allow_pickle=False)
    overlap=[k for k in TAPS if k!=23]
    base=base[:,[source["channels"].index(f"{k}.raw.eight") for k in overlap]]
    e=Engine()
    cells=lattice(e.device)
    far=neighbors(672,e.device)
    banks=bank_for(e,refs)
    hashes={str(k):tensor_hash(v) for k,v in banks.items()}
    for k in overlap:
        assert hashes[str(k)]==source["bank_sha"][f"{k}.raw"]
    if a.pilot:
        ids=[0,1,16,17]
        rows=[rows[i] for i in ids]
        base=base[ids]
    maps=[]
    records=[]
    save("protocol.json",dict(product=p,side=672,source=h,references=source["references"],
                               ids=[r["id"] for r in rows],bank_sha=hashes,blocks=TAPS,budgets=COUNTS,pilot=a.pilot,
                               image_cells=cells.tolist(),model=e.lock))
    with (OUT/"predictions.jsonl").open("x") as writer:
        for j,row in enumerate(rows):
            expired()
            st=packed.start(e,load_rgb(row),672,check=j==0)
            packed.advance(e,st,16)
            vec,order,tests,recorded=audit(e,st,banks,far,cells,j==0)
            assert np.isfinite(vec).all()
            if j==0:
                save("hooks.json",recorded)
            rec=dict(id=row["id"],product=p,role=row["role"],order=order,checks=tests,
                     sha=tensor_hash(torch.from_numpy(vec)),baseline=float(np.abs(vec[[0,1,3]]-base[j]).max()))
            maps.append(vec)
            records.append(rec)
            writer.write(json.dumps(rec,allow_nan=False)+"\n")
            writer.flush()
            if j%20==0:
                print(p,j,len(rows),rec["baseline"],[(k,s["same"],s["map_abs"]) for k,s in tests.items()])
    paired(records,rows)
    np.save(OUT/"maps.npy",np.stack(maps),allow_pickle=False)
    stats={}
    for key in records[0]["checks"]:
        rows_k=[r["checks"][key] for r in records]
        stats[key]=dict(same=sum(r["same"] for r in rows_k),same_map=sum(r["actual"]==r["dense"] for r in rows_k),
                        same_score=sum(r["top2"]==r["top2_dense"] for r in rows_k),
                        **{k:max(r[k] for r in rows_k) for k in ("max_abs","rel","map_abs")})
    save("summary.json",dict(product=p,n=len(rows),pilot=a.pilot,stats=stats,
                              baseline_max=max(r["baseline"] for r in records),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
