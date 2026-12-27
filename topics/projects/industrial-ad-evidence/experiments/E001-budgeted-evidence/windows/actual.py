"""L03. Replay real window routing with tiled retrieval on every L01 object."""
import json
import numpy as np
import torch

from common import OUT,expired,paired,parent_file,read_jsonl,save
from engine import Engine,tensor_hash
from evidence.memory import data
from kernels import packed
from roles.data import load_rgb
from scorecard import parents,read
from windows.check import bank_for
from windows.halo import pack,ranked,mixed,unpack
from windows.local import local
from windows.policies import routes


@torch.inference_mode()
def main():
    a,b=parents()
    cfg=read(a,"protocol.json")
    p=cfg["product"]
    assert read(b)["index"][p]==a
    fit=read(b)["scales"][p]
    refs,rows=data(p)
    pred=read_jsonl(parent_file(a,"predictions.jsonl"))
    paired(pred,rows)
    assert cfg["ids"]==[r["id"] for r in rows] and cfg["references"]==[r["id"] for r in refs]
    base=np.load(parent_file(a,"maps.npy"),allow_pickle=False)
    order=np.array([r["order"] for r in pred])
    controls=routes(rows,order,seeds=1)
    e=Engine()
    layers=(16,20,23)
    raw=bank_for(e,refs,layers=layers)
    assert all(tensor_hash(raw[k])==cfg["bank_sha"][str(k)] for k in layers)
    bank={k:pack(raw[k]) for k in layers}
    del raw
    ranks={k:torch.tensor(v.copy(),device=e.device) for k,v in controls.items() if k in ("middle","random0")}
    maps=[]; checks=[]
    with (OUT/"predictions.jsonl").open("x") as writer:
        for i,row in enumerate(rows):
            expired()
            st=packed.start(e,load_rgb(row),672)
            packed.advance(e,st,16)
            z=bank[16].lookup(st.x)
            current={"fixed.16":unpack(z,st)}
            decisions={}
            for key,n in (("heat",4),("heat",9),("middle",9),("random0",9)):
                ids=ranked(z,n) if key=="heat" else ranks[key][i,:n].sort().values
                decisions[f"{key}.{n}"]=ids.tolist()
                feat=local(e,st,ids,taps=(23,))[23]
                after=bank[23].lookup(feat,ids)
                base_map=mixed(z,after,fit["16"],fit["23"],ids)
                current[f"{key}.{n}.23.mix"]=unpack(base_map,st)
            for k in (20,23):
                packed.advance(e,st,k)
                current[f"fixed.{k}"]=unpack(bank[k].lookup(st.x),st)
            if i==0:
                names=list(current)
                save("protocol.json",dict(product=p,side=672,ids=cfg["ids"],references=cfg["references"],
                                           channels=names,fit=fit,source=a,sim=b,bank_bytes={k:v.bank.numel()*4+v.mask.numel() for k,v in bank.items()}))
            assert names==list(current)
            v=torch.stack([x.double() for x in current.values()]).cpu().numpy()
            assert np.isfinite(v).all()
            maps.append(v)
            delta=[float(abs(v[names.index(f"fixed.{k}")]-base[i,cfg["blocks"].index(k)]).max()) for k in layers]
            record=dict(id=row["id"],role=row["role"],product=p,sha=tensor_hash(torch.from_numpy(v)),
                        error=delta,picked=decisions,changed=sum(decisions[f"heat.{n}"]!=sorted(order[i,:n]) for n in (4,9)))
            checks.append(record)
            writer.write(json.dumps(record,allow_nan=False)+"\n")
            writer.flush()
            if i%20==0:
                print(p,i,len(rows),delta,record["changed"])
    np.save(OUT/"maps.npy",np.stack(maps),allow_pickle=False)
    save("summary.json",dict(product=p,n=len(maps),changed=sum(x["changed"] for x in checks),
                             max_abs=np.max([x["error"] for x in checks],axis=0).tolist(),
                             peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
