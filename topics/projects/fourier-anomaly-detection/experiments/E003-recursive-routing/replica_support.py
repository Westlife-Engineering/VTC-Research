"""R13 preflight. Check two actual support-bank permutations before GPU registration."""
from pathlib import Path
import numpy as np
import hashlib,json,csv,sys
from control import put,get,sha,digest
from runio import grouped,rows
from study import path_for
import reduced
import replica_bank as rb


def check(name,group,reference):
    ids=[x["id"] for x in group]
    n=len(ids)
    source=reduced._Builder.open(name,False)
    assert ids==source.ids
    obj=rb._Builder(source)
    for seed in (rb.CHECK_SEED,rb.SEED):
        payload=json.dumps([seed,ids],separators=(",",":"),ensure_ascii=False).encode()
        state=int(hashlib.sha256(payload).hexdigest(),16)
        expected=np.random.Generator(np.random.PCG64(state)).permutation(n)
        assert obj.orders[seed]==expected.tolist() and sorted(obj.orders[seed])==list(range(n))
    overlaps=[]; material={}
    for cap in (8,16):
        left=set(obj.orders[rb.CHECK_SEED][:cap])
        right=set(obj.orders[rb.SEED][:cap])
        overlaps.append(dict(product=name,original=n,cap=cap,actual=min(n,cap),
                             shared=len(left&right),changed=len(left-right),union=len(left|right)))
        assert len(left)==len(right)==min(n,cap)
    for arm,(seed,base) in rb.SPECS.items():
        spec=reduced.SPECS[base]
        assert spec.search==spec.risk and spec.method=="random"
        idx=sorted(obj.orders[seed][:spec.search])
        h=obj.host(arm)
        meta=h.metadata
        assert meta["indices"]==meta["distribution_indices"]==idx
        assert meta["selected_ids_sha"]==meta["distribution_ids_sha"]==digest([ids[j] for j in idx])
        assert meta["product"]==name and meta["original_n"]==n and not meta["pinned"]
        assert meta["tensor_bytes"]==len(idx)*576*3584*2+int(meta["base"]==reduced.MERGER)*4608
        assert meta["resident_bytes"]==meta["tensor_bytes"]+meta["statistic_bytes"]
        # Exclude the entire query reference by construction, independently of the diagonal sentinel.
        loo=np.stack([source.pairs[j,[k for k in idx if k!=j]].min(0) for j in idx])
        assert reduced.row_signature(loo)==meta["loo_sha"]
        if seed==rb.CHECK_SEED:
            assert meta==reference[base]
        if len(idx)==n:
            assert meta["merger_sha"]==source.record["fields"]["merger"]["sha"]
        material[arm]=dict(metadata=meta,seed=seed,order_sha=obj.hashes[seed])
    for seed in (rb.CHECK_SEED,rb.SEED):
        for cap in (8,16):
            ag,mer=[material[f"{s}_random_{cap}_s{seed}"]["metadata"] for s in ("ag","merger")]
            for key in ("indices","distribution_indices","merger_sha","loo_sha"):
                assert ag[key]==mer[key]
    return overlaps,material


def main(file):
    cfg=get(file)["config"]
    assert cfg["samples"]==["support"] and cfg["parents"]==["R00a1","D01","D03"]
    assert cfg["seeds"]==[rb.CHECK_SEED,rb.SEED]==[42,314159]
    out=file.parent/"out";out.mkdir()
    reference=get(path_for("D03","out/material.json"))
    material={};overlap=[]
    for name,group in grouped(rows(["support"])).items():
        matched,material[name]=check(name,group,reference[name])
        overlap.extend(matched)
    assert len(material)==len(reference)==27 and len(overlap)==54
    put(out/"material.json",material)
    with (out/"overlap.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(overlap[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(overlap)
    caps={}
    for cap in (8,16):
        parts=[v for v in overlap if v["cap"]==cap]
        caps[cap]={k:sum(x[k] for x in parts) for k in ("original","actual","shared","union","changed")}
        caps[cap]["unchanged"]=sum(x["changed"]==0 for x in parts)
    put(out/"summary.json",dict(caps=caps,checks=sum(len(v) for v in material.values()),
                                  products=len(material),hash=sha(out/"material.json")))


if __name__=="__main__":
    main(Path(sys.argv[1]))
