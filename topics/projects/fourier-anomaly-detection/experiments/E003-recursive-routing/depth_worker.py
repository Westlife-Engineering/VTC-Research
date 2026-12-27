"""R139. Paired quality only. No query reuse in a timing path."""
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import torch

from control import R, append, digest, get
import depth_plan as p
import depth_model
import depth_source
from depth_verify import validate
from frontend import Host, prepare, audit_preparation, prompt_signature, read_cache
from runio import Shard, product, rgb, rows, sha_tensor
from worker import balanced, get_cache


def expected_calls(layout,audit):
    """Actual order incl. the shared parent trajectory and independent audit reads."""
    n=613 if layout=="F" else 229
    def outline(start,end,width):
        return [(layer,width) for layer in range(start,end)]
    def read(prefix,output):
        result=[(28,output)]
        if audit:
            result+=outline(0,prefix,n)+outline(prefix,28,output)+[(28,output)]
        return result
    events=[]
    start=0
    for cut in (7,14,21):
        events+=outline(start,cut,n)+outline(cut,28,37)+read(cut,37)
        start=cut
    events+=outline(start,28,n)+read(28,n)
    if layout!="F":
        for size in (48,96,144):
            events+=outline(0,28,37+size)+read(0,37+size)
    return events


@contextmanager
def observed(host,layout,audit):
    """Shape observer for quality only. Does not access values or affect the timer."""
    seen=[]
    def witness(i):
        def layer(module,args):
            assert args[0].ndim==3 and args[0].size(0)==1
            assert args[0].size(2)==3584 and args[0].dtype==torch.bfloat16
            seen.append((i,args[0].size(1)))
        return layer
    def projection(module,args,out):
        assert out.ndim==3 and out.size(0)==1
        assert out.size(2)==152064 and out.dtype==torch.bfloat16
        seen.append((28,out.size(1)))
    with ExitStack() as scope:
        assert len(host.lm.layers)==28
        for i,layer in enumerate(host.lm.layers):
            scope.callback(layer.input_layernorm.register_forward_pre_hook(witness(i)).remove)
        scope.callback(host.model.lm_head.register_forward_hook(projection).remove)
        yield seen
    assert seen==expected_calls(layout,audit)


def expected_inputs(prompt):
    """Independent CPU reconstruction using token identities and literal indexing."""
    ids=prompt.inputs[0].cpu()
    text=torch.where(ids!=151655)[0].tolist()
    vision=torch.where(ids==151655)[0].tolist()
    assert len(text)==37 and len(vision)==576 and text[-1]==612
    assert vision==prompt.qpos.tolist()
    source=prompt.hidden.cpu()
    pos=prompt.pos.cpu()
    def compute(retained):
        ix=torch.tensor(sorted(text+[vision[j] for j in retained]),dtype=torch.long)
        return sha_tensor(pos[:,:,ix]),sha_tensor(source[:,ix])
    return compute


def execute(host,prompt,row,audit):
    sig=prompt_signature(prompt)
    assert all(row[k]==v for k,v in sig.items())
    cpu_check=expected_inputs(prompt)
    text_hash=cpu_check([])[0]
    parents={}
    outputs=[]
    for l,arm in p.LAYOUTS.items():
        base=row["layouts"][l]
        assert arm==base["arm"]
        order=base["order"]
        with observed(host,l,audit) as seen:
            run=depth_model.run(host,prompt,l,order,audit=audit)
        assert list(run)==["parent",*p.modes(l)]
        q=run["parent"]
        assert all(q[t]==base[t] for t in ("score","yes","no","position_hash"))
        full=sorted(order) if order else list(range(576))
        assert (q["initial_hash"],q["input_sha"])==cpu_check(full)
        assert q["initial_hash"]==q["position_hash"] and q["exit_text_sha"] is None
        parents[l]=dict(q,observed_sha=digest(seen))
        for m in p.modes(l):
            spec=p.schedule(l,m)
            a=p.arm(l,m)
            value=run[m]
            if m.startswith("stop"):
                keep=full
                assert value["exit_text_sha"] and value["position_hash"]==text_hash
                assert (value["initial_hash"],value["input_sha"])==(q["initial_hash"],q["input_sha"])
            else:
                keep=sorted(order[:spec["visual"]])
                assert value["exit_text_sha"] is None and value["position_hash"]==value["initial_hash"]
                assert (value["initial_hash"],value["input_sha"])==cpu_check(keep)
            assert len(keep)==spec["visual"]
            outputs.append(dict(id=row["id"],role=row["role"],sha256=row["sha256"],arm=a,
                        readout_arm=a,layout=l,mode=m,branch=base["branch"],action=base["action"],
                        selected=[],hit=None,defect=None,coverage=None,initial_cells=keep,
                        schedule=spec,**sig,**value))
    assert [a["arm"] for a in outputs]==p.ARMS
    assert prompt_signature(prompt)==sig
    return outputs,parents


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    audit=cfg["audit"]
    validate(cfg)
    data=balanced(rows(cfg["samples"]),ex.i,ex.n)
    ranks=depth_source.load(R/cfg["ranks"],{s["id"] for s in data})
    cached=get_cache(cfg["reference_run"])
    log,proof=(ex.w/k for k in ("predictions.jsonl","parents.jsonl"))
    host=Host()
    meta={}
    for i,s in enumerate(data):
        key=product(s)
        if key not in meta:
            h=get(R/"bank"/key/"verified.json")["files"]["bank.safetensors"]["sha"]
            meta[key]=SimpleNamespace(source_sha=h)
        sid=s["id"]
        row=ranks.pop(sid)
        rec=cached[sid]
        assert s["sha256"]==row["sha256"]==rec["image"] and row["role"]==s["role"]
        cached_prompt,_=read_cache(host,meta[key],sid,rec["file"])
        assert rec["signature"]==prompt_signature(cached_prompt)
        if audit:
            with rgb(s) as image:
                prompt=prepare(host,image,check=True)
                audit_preparation(host,prompt,image)
            for k in ("inputs","qpos","mask","pos","hidden","query"):
                assert torch.equal(getattr(cached_prompt,k),getattr(prompt,k))
        else:
            prompt=cached_prompt
        preds,parents=execute(host,prompt,row,audit)
        traces={l:r.pop("observed_sha") for l,r in parents.items()}
        append(proof,dict(id=sid,parents=parents,cache_sha=rec["file"],source=digest(row),observed=traces))
        for r in preds:
            append(log,r)
        if i==0 or (i+1)%10==0 or i+1==len(data):
            ex.progress(id=sid,rows=i+1,total=len(data),predictions=(i+1)*len(p.ARMS),
                        primary_forwards=(i+1)*18,peak=torch.cuda.max_memory_allocated())
    assert not ranks
    n=len(data)
    ex.finish([log,proof],images=n,rows=n*len(p.ARMS),arms=p.ARMS,audit=audit,primary_forwards=n*18,
              parent_matches=n*3,extra_forwards=n*18*int(audit),lm_blocks=(378+504*int(audit))*n,id_hash=digest([s["id"] for s in data]))


if __name__=="__main__":
    main()
