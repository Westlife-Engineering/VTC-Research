"""Rebuild only the missing tensors required by E003. No previous run is modified."""
from __future__ import annotations
import importlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from bank.assets import legacy_indexes, legacy_constants, MODEL_REVISION
from bank.router import _patches
from bank.policy import fit
from e007.features import unit_rows, loo_distances, local_stats, leave_image_out, normalize
from ivt.spec import PROMPT
from ivt.model import Host
from runio import Shard, sha_tensor, grouped, rgb, rows
from control import R,E,sha,digest,get,put,now,append


def keyset(refs):
    keys=("source","split","id","category","group_id","sha256","pixel_sha","revision")
    return digest([[s[k] for k in keys] for s in refs])


def check_refs():
    banks = legacy_indexes()[0]["banks"]
    refs=grouped(rows(["support"]))
    assert len(refs)==27 and sum(map(len,refs.values()))==844
    for name, images in refs.items():
        spec=banks[name]
        assert spec["keyset"]==keyset(images) and spec["n"]==len(images)
        assert len(set(t["group_id"] for t in images))==len(images)
        assert all(t["role"]=="support" and t["official"]=="train" and not t["label"] for t in images)
        assert name in legacy_constants()
    return refs


def compare(tensors, record):
    for key, t in tensors.items():
        spec=record["fields"][key]
        observed=dict(sha=sha_tensor(t),shape=list(t.shape),bytes=t.nbytes,dtype=str(t.dtype))
        assert spec==observed,(key,spec,observed)


@torch.inference_mode()
def pairwise(normal, n):
    # Exactly the 2048-row GEMMs used by the original library. Store per-reference
    # maxima as well as the global best, to support the registered nested-bank test.
    out = normal.new_empty((n,n,576))
    for i,x in enumerate(normal.split(576)):
        sims = torch.cat([x @ b.T for b in normal.split(2048)],1)
        out[i] = (1.-sims.view(576,n,576).amax(2).clamp(-1,1)).T
        out[i,i].fill_(2)
    return out


def receipt(name):
    return R/"bank"/name/"verified.json"


def validate(name, *, tensors=True):
    path=receipt(name)
    v=get(path); folder=path.parent
    record=legacy_indexes()[0]["banks"][name]
    assert v["product"]==name and v["keyset"]==record["keyset"] and v["revision"]==MODEL_REVISION
    assert v["fields"]==record["fields"]
    for file, data in v["files"].items():
        assert (folder/file).stat().st_size==data["size"] and sha(folder/file)==data["sha"]
    if tensors:
        with safe_open(folder/"bank.safetensors",framework="pt",device="cpu") as bank:
            assert set(bank.keys())==set(record["fields"])
            compare({key:bank.get_tensor(key) for key in bank.keys()},record)
    return v


@torch.inference_mode()
def build(host, name, images, execution):
    folder=receipt(name).parent
    if receipt(name).exists():
        existing=validate(name)
        execution.progress(reuse=name,receipt=sha(receipt(name)))
        return existing
    folder.mkdir(parents=True,exist_ok=True)
    record=legacy_indexes()[0]["banks"][name]
    parts={k:[] for k in ("merger","layer8","layer16","layer24")}
    from ivt.route import Arm
    arm=Arm("P61-160510",3)
    refs=[]
    for i,r in enumerate(images):
        with rgb(r) as image:
            last={}
            def capture(_block,_args,out):
                last[32]=out
            hook=host.vi.blocks[31].register_forward_hook(capture)
            try:
                p=host.prepare(image,PROMPT,arm,check=True)
            finally:
                hook.remove()
        assert p.shape==(24,24) and p.inputs.shape==(1,613) and tuple(p.blocks)==(8,16,24)
        assert torch.equal(host.vi.merger(last[32]).index_select(0,p.inverse),p.query)
        assert host.options(p,["Yes","No"])==[9454,2753] and p.grid==[[1,48,48]]
        if i==0:
            # Real full prefill, then the identity compaction at K=N.
            full=host.answer(p,None,"all",limit=1,check=True)
            identity=host.answer(p,torch.arange(576,device=host.device),"all",limit=1,check=True)
            assert torch.equal(full[1],identity[1]) and torch.equal(full[2],identity[2])
            execution.progress(product=name,first_id=r["id"],visual_sha=sha_tensor(p.query),
                               identity_first_sha=sha_tensor(full[1]),n=576,length=613)
        refs.append(dict(id=r["id"],image=r["sha256"],visual_hash=sha_tensor(p.query),
                         position_hash=sha_tensor(p.pos),input_ids_hash=sha_tensor(p.inputs)))
        parts["merger"].append(p.query.cpu())
        for layer in (8,16,24):
            parts[f"layer{layer}"].append(_patches(p.blocks[layer],576,host.device,p.inverse).cpu())
    tensors={k:torch.cat(v) for k,v in parts.items()}
    del parts
    normal=unit_rows(tensors["merger"].to(host.device))
    loo=loo_distances(normal,576)
    distances=pairwise(normal,len(images))
    assert torch.equal(loo,distances.amin(1)) and torch.isfinite(distances).all()
    tensors["window3"]=local_stats(loo,3,(24,24))
    compare(tensors,record)
    # Never publish an unverified bank. Temporary names are private to the run.
    name1=folder/"bank.safetensors"; name2=folder/"loo_pairs.npy"
    tmp=folder/(execution.f["run_id"]+".tmp")
    save_file(tensors,str(tmp))
    with safe_open(tmp,framework="pt",device="cpu") as archive:
        compare({key:archive.get_tensor(key) for key in archive.keys()},record)
    tmp.replace(name1)
    with tmp.open("xb") as out:
        np.save(out,distances.cpu().numpy(),allow_pickle=False)
    assert np.array_equal(np.load(tmp,allow_pickle=False).min(1),loo.cpu().numpy())
    tmp.replace(name2)
    meta=dict(product=name,keyset=keyset(images),revision=MODEL_REVISION,refs=refs,fields=record["fields"],
              files={p.name:dict(sha=sha(p),size=p.stat().st_size) for p in (name1,name2)},
              run=execution.f["run_id"],done=now(),loo_hash=sha_tensor(loo))
    put(receipt(name),meta,new=True)
    execution.progress(product=name,images=len(refs),verified_tensors=len(tensors),receipt=sha(receipt(name)))
    return meta


@torch.inference_mode()
def normal_maps(name):
    # E006 normal_support.py ran these three symmetric off-diagonal products on CPU.
    assert not torch.cuda.is_initialized() and os.environ.get("CUDA_VISIBLE_DEVICES")==""
    folder=receipt(name).parent
    v=validate(name,tensors=False)
    n=len(v["refs"])
    rows=[np.load(folder/"loo_pairs.npy",allow_pickle=False).min(1)]
    with safe_open(folder/"bank.safetensors",framework="pt",device="cpu") as bank:
        for layer in (8,16,24):
            ref=bank.get_tensor(f"layer{layer}")
            rows.append(leave_image_out(normalize(ref).view(n,2304,1280)))
    data=np.stack(rows,axis=1)
    want=legacy_constants()[name]
    import io
    buf=io.BytesIO()
    np.save(buf,data,allow_pickle=False)
    import hashlib
    actual=hashlib.sha256(buf.getvalue()).hexdigest()
    assert actual==want["normal_sha"],(name,actual,want["normal_sha"])
    for k,v in fit(data).items():
        for a,b in zip(v,want["stats"][k]):
            np.testing.assert_array_equal(a,np.array(b))
    out=folder/"normal.npy"
    if out.exists():
        assert sha(out)==actual
    else:
        with out.open("xb") as f:
            f.write(buf.getvalue())
    return dict(product=name,sha256=actual,filesize=out.stat().st_size)


def main():
    execution=Shard()
    refs=check_refs()
    names=list(refs)[execution.i::execution.n]
    assert names
    host=Host()
    for name in names:
        build(host,name,refs[name],execution)
    execution.finish([receipt(name) for name in names],products=names,
                     references=sum(len(refs[name]) for name in names))


if __name__=="__main__":
    main()
