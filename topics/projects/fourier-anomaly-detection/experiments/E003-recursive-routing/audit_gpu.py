"""Q09: instrument label-free distances in a fresh tower pass, without LM runs."""
from __future__ import annotations
import torch
from safetensors import safe_open
from control import R,append,sha,get,digest
from runio import Shard,sha_tensor,rgb,product
from worker import get_cache
from frontend import (Product,Host,prepare,prompt_signature,cache_path,MODEL_REVISION,TAP,
                      _patches,_similarities,_upload,unit_rows,normalize,patch_scores)
import patch_minima as minima
import patch_shortlist as shortlist
import patch_signals as signals
from map_store import FEATURES,WIDTH,FILES,choose,part,save_block

FIELDS=("merger","layer8","layer16","layer24")


def verify_cache(r,index,product,sig,prompt):
    source=cache_path(r["id"])
    assert index["image"]==r["sha256"] and index["id"]==r["id"]
    assert sha(source)==index["file"] and index["signature"]==sig
    with safe_open(source,framework="pt",device="cpu") as f:
        assert f.metadata()==dict(id=r["id"],bank=product.source_sha,model=MODEL_REVISION)
        saved={k:f.get_tensor(k) for k in ("a","nn","layer8","layer16","layer24","similarity")}
        assert sha_tensor(f.get_tensor("query"))==sig["visual_hash"]
        assert sha_tensor(f.get_tensor("pos"))==sig["position_hash_full"]
        assert sha_tensor(f.get_tensor("inputs"))==sig["ids_hash"]
        assert sha_tensor(f.get_tensor("mask"))==sig["mask_hash"]
        assert torch.equal(f.get_tensor("qpos"),prompt.qpos.cpu())
    return saved


def physically_shrink(sim,q,refs,selected,*,diagnostic_merger=False):
    rows=len(q)
    index=torch.as_tensor(selected,dtype=torch.long,device=q.device)
    direct=refs.view(-1,rows,refs.size(1)).index_select(0,index).reshape(-1,refs.size(1))
    if rows==576:
        result=_similarities(normalize(q),unit_rows(direct))[0]
    else:
        result=patch_scores(q,normalize(direct),576)[0]
    expected=minima.pool(sim,selected)
    if diagnostic_merger:
        # Only the physical R03 merger is a valid parent. It is separately
        # authenticated on the host, never returned to any R09 gate.
        assert rows==576
        return result
    if not torch.equal(expected,result):
        raise ValueError(("physical bank mismatch",rows,selected,int((result!=expected).sum()),
                          float((result-expected).abs().max())))
    return result


def arm_probe(q,device,bank,idx,masked,*,audit):
    """Label-free fields on normal references with any self-image removed."""
    aux=dict(adjacent=signals.adjacent(q[0]));checked=0
    decoys=signals.decoys(idx,bank.n,masked)
    for mode,ids in decoys.items():
        assert torch.equal(ids//576==idx//576,torch.full_like(ids,mode=="grid_shift",dtype=torch.bool))
        assert torch.equal(ids%576==idx%576,torch.full_like(ids,mode=="image_shift",dtype=torch.bool))
        assert masked is None or not bool((ids//576==masked).any())
    for j,tap in enumerate(TAP,1):
        for mode in shortlist.MODES:
            within=mode=="within"
            signal=shortlist.distances(q[j],None if within else device[j],None if within else idx,mode)
            if audit:
                direct,ledger=shortlist.shortlist(q[j],None if within else bank.raw[FIELDS[j]],
                                                  None if within else idx,mode)
                assert torch.equal(signal,direct)
                assert ledger["upload_bytes"]==(0 if within else 576*4*1280*2)
                assert ledger["download_bytes"]==(0 if within else 576*8)
                checked+=1
            aux[f"{mode}_{tap}"]=signal
        for mode,ids in decoys.items():
            signal=shortlist.distances(q[j],device[j],ids,"near")
            if audit:
                direct,ledger=shortlist.shortlist(q[j],bank.raw[FIELDS[j]],ids,"near")
                assert torch.equal(signal,direct) and ledger["upload_bytes"]==576*4*1280*2
                assert ledger["download_bytes"]==576*8
                checked+=1
            aux[f"{mode}_{tap}"]=signal
        aux[f"self_{tap}"]=signals.self_patch(q[j])
    return aux,checked


def query_fields(q,device,saved,a,orders,*,audit):
    raw=[];n=len(device[0])//576
    physical={};merger_check={}
    assert torch.equal(a.cpu(),saved["a"])
    for j,(query,ref) in enumerate(zip(q,device,strict=True)):
        sim=(minima.merger if j==0 else minima.patches)(query,ref)
        expected=saved["a" if j==0 else FIELDS[j]]
        assert sim.shape==(n,len(query))
        projected=minima.pool(sim)
        if not torch.equal(projected.cpu(),expected):
            raise ValueError(("whole bank mismatch",j,int((projected.cpu()!=expected).sum()),
                              float((projected.cpu()-expected).abs().max())))
        if j==2:
            assert torch.equal(minima.template(sim).cpu(),saved["similarity"])
        if audit:
            for kind in ("random","cover"):
                order=orders["methods"][kind]["order"]
                assert sorted(order)==list(range(n))
                for m in (4,8,16):
                    result=physically_shrink(sim,query,ref,sorted(order[:m]),diagnostic_merger=(j==0))
                    name=f"{kind}_{m}"
                    if j==0:
                        merger_check[name]=result.cpu().tolist()
                    physical.setdefault(name,[]).append(a if j==0 else result)
        raw.append(sim)
    maxima=torch.cat(raw,dim=1).cpu()
    assert maxima.shape==(n,WIDTH) and torch.isfinite(maxima).all()
    return maxima,{k:sha_tensor(torch.stack(v)) for k,v in physical.items()},merger_check


def extract(host,r,index,bank,devices,orders,*,audit):
    sid=r["id"]; support=r["role"]=="support"
    masked=None; cache=None;sig=None
    with rgb(r) as image:
        grad=signals.gradient(image)
        if support:
            masked=bank.ids.index(sid)
            original=bank.receipt["refs"][masked]
            assert original["id"]==sid and r["sha256"]==original["image"]
            q=[ref.view(bank.n,-1,ref.size(1))[masked] for ref in devices]
            assert sha_tensor(q[0])==original["visual_hash"]
            visual=original["visual_hash"]
        else:
            prompt=prepare(host,image,TAP,check=audit)
            sig=prompt_signature(prompt)
            saved=verify_cache(r,index[sid],bank,sig,prompt)
            cache=index[sid]["file"]
            q=[prompt.query,*[_patches(prompt.blocks[j],576,host.device,prompt.inverse) for j in TAP]]
            visual=sig["visual_hash"]
    a,nn=shortlist.nearest(q[0],devices[0],exclude_image=masked)
    maxima=None;physical={};merger_check={};maps=None;template=None
    if support:
        assert not bool((nn//576==masked).any())
        assert torch.equal(a.cpu(),torch.from_numpy(bank.normal[masked,0]))
    else:
        assert torch.equal(nn.cpu(),saved["nn"][:,0])
        maxima,physical,merger_check=query_fields(q,devices,saved,a,orders,audit=audit)
        maps=sha_tensor(torch.stack([saved[k] for k in ("a",*FIELDS[1:])]))
        template=sha_tensor(saved["similarity"])
    aux,short_checks=arm_probe(q,devices,bank,nn,masked,audit=audit)
    aux["gradient"]=grad
    local=signals.stack(aux)
    assert tuple(signals.KEYS)==FEATURES and local.shape==(len(FEATURES),576)
    row=dict(id=sid,image=r["sha256"],key=product(r),role=r["role"],n=bank.n,
             support_index=masked,visual=visual,signature=digest(sig) if sig else None,
             cached=cache,maps=maps,template=template,nearest=sha_tensor(nn),
             roll_changed=int((nn!=nn.roll(288)).sum()),physical=4*len(physical),
             subsets=physical,merger_check=merger_check,short_checks=short_checks)
    return row,local.numpy(),None if maxima is None else maxima.numpy()


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    data=part(choose(cfg),ex.i,ex.n)
    assert data and cfg["cache_run"] is None and "R01" in cfg["requires"]
    assert cfg["map_pool"] in ("small","validation","full")
    assert cfg["audit"]==(cfg["map_pool"]!="full")
    index=get_cache(cfg["prompt_source"]);orders=get(R/cfg["orders"])
    host=Host();paths=[ex.w/x for x in FILES]
    library=None;devices=None
    with paths[0].open("xb") as raw,paths[1].open("xb") as short:
        for i,r in enumerate(data):
            key=product(r)
            if library is None or key!=library.name:
                library=None;devices=None
                library=Product(key,FIELDS)
                assert library.n==orders[key]["n"]
                assert digest(library.ids)==orders[key]["ordered_id_hash"]
                devices=[_upload(library.raw[name],host.device) for name in FIELDS]
            row,aux,full=extract(host,r,index,library,devices,orders[key],audit=cfg["audit"])
            row.update(shard=ex.i,aux=save_block(short,aux),
                       maxima=None if full is None else save_block(raw,full))
            append(paths[2],row)
            if i==0 or (i+1)%20==0 or i+1==len(data):
                ex.progress(id=r["id"],rows=i+1,total=len(data),bytes=short.tell()+raw.tell(),
                            peak=torch.cuda.max_memory_allocated())
    ex.finish(paths,images=len(data),rows=len(data),id_hash=digest([r["id"] for r in data]),
              map_pool=cfg["map_pool"])


if __name__=="__main__":
    main()
