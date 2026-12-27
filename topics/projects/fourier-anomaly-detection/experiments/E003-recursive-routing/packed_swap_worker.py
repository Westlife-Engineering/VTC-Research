"""R144. Same-image packed/reference features x recorded layouts. A only, no timing claim."""
from hashlib import sha256
from types import SimpleNamespace
import torch

from control import R, append, get, digest
from frontend import Host, audit_preparation, prepare, read_cache, prompt_signature
from packed_window import packed_mode, preflight, check_receipt
import packed_swap as p
from packed_swap_verify import validate
from phase_worker import read, same
from runio import Shard, product, rgb, rows, sha_tensor
from worker import balanced, get_cache, mask_evidence


def features(host,s,bank,rec,audit):
    old, fields = read_cache(host, bank, s["id"], rec["file"])
    del fields
    assert rec["image"] == s["sha256"] and prompt_signature(old)==rec["signature"]
    with rgb(s) as image:
        image.load()
        with packed_mode(host) as receipt:
            new=prepare(host,image)
        check_receipt(receipt)
        if audit:
            original=prepare(host,image,check=True)
            audit_preparation(host,original,image)
            for k in ("hidden","query","inputs","pos","mask","qpos"):
                same(getattr(original,k),getattr(old,k))
    for k in ("inputs","mask","pos","qpos"):
        same(getattr(old,k),getattr(new,k))
    start=int(old.qpos[0])
    assert 0<start<37 and old.qpos.shape==(576,) and (old.qpos.diff()==1).all()
    assert torch.equal(torch.where(old.inputs[0]==151655)[0],old.qpos)
    assert (old.mask==1).all()
    for prompt in (old,new):
        assert prompt.ref_n==0 and prompt.shape==(24,24)
        same(prompt.hidden[0,prompt.qpos],prompt.query)
    same(old.hidden[:,:start],new.hidden[:,:start])
    same(old.hidden[:,start+576:],new.hidden[:,start+576:])
    return {"O":old,"P":new},start,receipt


def execute(host,s,bank,rec,index,audit):
    sid=s["id"]
    assert index["sha256"]==s["sha256"]
    prompts,start,receipt=features(host,s,bank,rec,audit)
    signatures={key:prompt_signature(z) for key,z in prompts.items()}
    # Independently reindex CPU bytes for the packed cells as well as the device-side hook.
    q=prompts["P"].query.contiguous().view(torch.uint8).cpu().numpy()
    assert q.shape==(576,7168)
    values=[]
    for key,base in p.BASE.items():
        parent=index["arms"][base]
        for mode,signature in signatures.items():
            assert all(parent[mode][k]==signature[k] for k in (
                "visual_hash","ids_hash","mask_hash","position_hash_full"))
        m,sets=p.layouts(sid,parent["O"]["selected"],parent["P"]["selected"])
        for c in p.COND:
            arm=p.arm(key,c)
            ids=sets[c]
            val=read(host,prompts[c[0]],arm,ids,start,audit)
            # Rebuild the expected positions independently of Host.compact for all eight arms.
            use=list(range(start))+[start+i for i in ids]+list(range(start+576,613))
            assert len(use)==229
            actual=prompts[c[0]].pos[:,:,use]
            assert val["position_hash"]==sha_tensor(actual)
            if len(c)==2:
                assert val["position_hash"]==parent[c[1]]["position_hash"]
            if c[0]=="P":
                assert val["active_sha"]==sha256(q[ids]).hexdigest()
            if c in ("OO","PP"):
                assert all(val[k]==parent[c[0]][k] for k in ("yes","no","score","selected","position_hash"))
                if c=="PP":
                    assert val["active_sha"]==parent["P"]["active_sha"]
            values.append(dict(id=sid,role=s["role"],sha256=s["sha256"],base=base,condition=c,m=m,
                               cache_sha=rec["file"],**signatures[c[0]],**val,**mask_evidence(s,ids)))
    assert all(signatures[k]==prompt_signature(z) for k,z in prompts.items())
    return values,receipt


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    validate(cfg)
    data=balanced(rows(cfg["samples"]),ex.i,ex.n)
    index=get(R/cfg["assignment"])["rows"]
    cache=get_cache(cfg["reference_run"])
    host=Host()
    identity=preflight(host)
    path=ex.w/"predictions.jsonl"
    proof=ex.w/"packing.jsonl"
    banks={}
    for i,s in enumerate(data):
        sid,k=s["id"],product(s)
        if k not in banks:
            h=get(R/"bank"/k/"verified.json")["files"]["bank.safetensors"]["sha"]
            banks[k]=SimpleNamespace(source_sha=h)
        values,receipt=execute(host,s,banks[k],cache[sid],index[sid],cfg["audit"])
        for v in values:
            append(path,v)
        append(proof,dict(id=sid,packing=receipt,outputs=digest(values)))
        if i==0 or (i+1)%10==0 or i+1==len(data):
            assert preflight(host)==identity
            ex.progress(rows=i+1,total=len(data),id=sid,peak=torch.cuda.max_memory_allocated())
    n=len(data)*len(p.ARMS)
    ex.finish([path,proof],arms=p.ARMS,images=len(data),rows=n,primary_forwards=n,
              extra_forwards=n*int(cfg["audit"]),id_hash=digest([s["id"] for s in data]))


if __name__=="__main__":
    main()
