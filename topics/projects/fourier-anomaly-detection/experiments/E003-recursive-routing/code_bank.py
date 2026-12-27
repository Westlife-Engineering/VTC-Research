"""D79. Only encode normal supports. No disk copy of a reference matrix or its quantized form."""
import csv
import os
from pathlib import Path
import sys

import torch
from safetensors import safe_open

from control import E,R,get,put,digest,sha
import merger_codes as mc
from runio import grouped,rows,sha_tensor


def config():
    return dict(name="D79",parents=["R00a1","D71"],kind="analysis",program="code_bank.py",
                code=["merger_codes.py","test_merger_codes.py","MERGER_CODES.md","test_code_bank.py"],
                decision="records/R79.md",samples=["support"],pred=[],threads=4,
                modes=list(mc.MODES),width=mc.WIDTH,chunk=mc.CHUNK,
                reserve_bytes=100_000_000,outputs=["orders.json","products.csv","summary.json","audit.json"])


def material(raw,mode,source):
    assert raw.dtype==torch.bfloat16 and raw.is_contiguous() and raw.device.type=="cpu"
    n=len(raw)
    encoded=mc.encode(raw,mode)
    meta=mc.metadata(mode)
    assert raw.ndim==2 and raw.shape[1]==meta["width"]==3584
    assert tuple(encoded.shape)==(n,meta["row_bytes"]) and not encoded.is_cuda
    assert meta["scale_bytes_per_row"]==0 and str(encoded.dtype)=="torch."+meta["packed_dtype"]
    assert encoded.is_contiguous() and encoded.nbytes==encoded.untyped_storage().nbytes()==raw.nbytes*mc.bits(mode)//16
    desc=mc.audit(raw,encoded,mode)
    assert desc["mode"]==mode and desc["raw_sha"]==source
    assert desc["packed_sha"]==sha_tensor(encoded)
    assert desc["rows"]==desc["zero_rows"]+desc["cosine_rows"]==n
    assert desc["endpoint_codes"]>=desc["cosine_rows"]
    assert desc["raw_bytes"]==raw.nbytes and desc["bytes"]==encoded.nbytes and desc["decoded_bytes"]==4*raw.numel()
    assert desc["zero_codes"]+desc["endpoint_codes"]<=raw.numel()
    if desc["cosine_rows"]:
        assert -1<=desc["cosine_min"]<=desc["cosine_mean"]+1.e-14 and desc["cosine_mean"]<=1.
    return dict(**desc,meta=meta)


def analyze(key,group,prior,check_stop):
    product=R/"bank"/key
    ids=[r["id"] for r in group]
    n=len(ids)
    assert all(r["role"]=="support" and not r["label"] and r["official"]=="train" for r in group)
    assert n==len(set(ids))==len({r["group_id"] for r in group})==prior["n"]==(12 if key=="MVTec/toothbrush" else 32)
    assert prior["ordered_id_hash"]==digest(ids) and sha(product/"verified.json")==prior["stamp"]
    bank=get(product/"verified.json")
    assert [r["id"] for r in bank["refs"]]==ids and bank["product"]==key
    assert [r["image"] for r in bank["refs"]]==[r["sha256"] for r in group]
    ds,p=key.split("/")
    record={k:prior[k] for k in ("n","ordered_id_hash","stamp","merger_sha")}
    methods={}
    table=[]
    with safe_open(product/"bank.safetensors",framework="pt",device="cpu") as f:
        raw=f.get_tensor("merger")
        assert raw.shape==(n*576,3584)
        assert sha_tensor(raw)==bank["fields"]["merger"]["sha"]==record["merger_sha"]
        for mat,ref in zip(raw.split(576),bank["refs"],strict=True):
            assert sha_tensor(mat)==ref["visual_hash"]
        for m in mc.MODES:
            check_stop()
            t=methods[m]=material(raw,m,record["merger_sha"])
            assert t["zero_rows"]==0
            table.append(dict(dataset=ds,product=p,n=n,bits=mc.bits(m),mixed=int(mc.mixed(m)),
                              **{k:v for k,v in t.items() if k!="meta"}))
    return dict(**record,methods=methods),table


def main(path):
    from study import info,path_for,manifest,check_stop
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and not torch.cuda.is_initialized()
    st=get(path)
    assert st["name"]=="D79" and st["config"]==config()
    assert st["samples"]=={"support":sha(manifest("support"))}
    for j,tag in enumerate(st["config"]["parents"]):
        root,f,s,_=info(tag)
        assert root.name==st["parents"][j] and s["receipt"]==st["receipts"][tag]
        assert f["samples"]==st["samples"]
    prior=get(path_for("D71","out/orders.json"))
    support=grouped(rows(["support"]))
    assert set(support)==set(prior) and len(support)==27 and sum(map(len,support.values()))==844
    torch.set_num_threads(4)
    book,table={},[]
    with torch.no_grad(),torch.autocast(device_type="cpu",enabled=False):
        for key,group in support.items():
            check_stop()
            book[key],data=analyze(key,group,prior[key],check_stop)
            table.extend(data)
            print(key,[r["cosine_mean"] for r in data],flush=True)
    assert not torch.cuda.is_initialized() and len(table)==108
    out=path.parent/"out"
    out.mkdir()
    put(out/"orders.json",book,new=True)
    assert get(out/"orders.json")==book
    with (out/"products.csv").open("x",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=list(table[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    put(out/"summary.json",dict(modes=mc.MODES,rows=844*576,images=844,products=27,threads=torch.get_num_threads(),
                                original_bytes=844*576*3584*2,orders_sha=sha(out/"orders.json"),
                                metadata={m:mc.metadata(m) for m in mc.MODES}),new=True)
    put(out/"audit.json",dict(parents=st["receipts"],samples=st["samples"],inputs=st["code"],
                              outputs={p.name:sha(p) for p in out.iterdir()}),new=True)


if __name__=="__main__":main(Path(sys.argv[1]))
