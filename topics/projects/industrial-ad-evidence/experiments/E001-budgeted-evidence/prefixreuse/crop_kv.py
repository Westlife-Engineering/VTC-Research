"""MMAD pilot. No answer tokens or previous question enter prefill."""
import json
import sys
import time
import torch
from common import OUT,expired,parent_file,read_jsonl,save
from engine import Engine,tensor_hash
from multitask.panel import panel
from multitask.read import prepare
from multitask.vqa import Answer,template
from prefixreuse.measure import short,delta
from prefixreuse.kvcore import fingerprint,footprint,confirm,timed
from prefixreuse.boundaries import tail_count,create,take,hybrid,run_one,bind
from scorecard import parents,read

SHORT=("local","global")


def validate(e,stub,t,v,ix,l):
    old=e.assemble(t,v,ix)
    part=bind(stub,v,ix,l)
    end=t["prefix"]+len(ix)+l
    assert end<old["attention_mask"].shape[1]
    assert torch.equal(part["inputs_embeds"],old["inputs_embeds"][:,:end])
    assert torch.equal(part["position_ids"],old["position_ids"][:,:,:end])
    assert torch.equal(part["attention_mask"],old["attention_mask"][:,:end])
    assert torch.equal(stub["ids"][:,:stub["prefix"]+196+l],t["ids"][:,:t["prefix"]+196+l])
    assert torch.equal(old["position_ids"][:,:,end:],t["pos"][:,:,t["prefix"]+196+l:])


def drift(pre,crop,n,l):
    def vec(tensors,b,e):
        return torch.cat([t[:,:,b:e].flatten() for kv in tensors for t in kv]).float()
    def pair(b,e):
        x=vec(pre,b,e)
        y=vec(crop,b,e)
        diff=(x-y).abs()
        k=2*pre[0][0][:,:,b:e].numel()
        return dict(equal=int((diff==0).sum()),n=x.numel(),peak=diff.max().item(),
             rel=(diff.norm()/x.norm()).item(),peak1=diff[:k].max().item(),
             rel1=(diff[:k].norm()/x[:k].norm()).item())
    r=dict(before=pair(0,n),visual=pair(n,n+49))
    if l:
        r.update(tail=pair(n+49,n+49+l))
    return r


def run_block(reader,all_ts,base,armdata,old,indices,kind,slot):
    ts=[all_ts[i] for i in indices]
    l=tail_count(base,kind)
    if kind=="C":
        assert len(indices)==1 and base is ts[0]
    e=reader.e
    fv,fi=armdata["full"]
    for t in ts:
        validate(e,base,t,fv,fi,l)
    ref={}
    clocks={}
    peak0=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    whole,clocks["full_ms"]=timed(create,e,base,fv,fi,l)
    full=fingerprint(whole)
    if kind=="A":
        assert full==old["full"]["reuse"]["kv"]["digest"]
    common=dict(kind=kind,after=l,indices=list(indices),full_sha=full,
           full=footprint(whole),arms={},events={},clocks=clocks,full_extra=torch.cuda.max_memory_allocated()-peak0)
    for i,t in zip(indices,ts,strict=True):
        ans,z,c=run_one(reader,t,fi,l,whole)
        if kind=="A":
            expected=old["full"]["reuse"]["requests"][i]
            assert expected["digest"]==tensor_hash(z) and expected["answer"]==ans
        ref[i]=z
        common["events"][i]=dict(answer=ans,digest=tensor_hash(z),clock=c)
    for a in SHORT[::1-2*(slot%2)]:
        v,ix=armdata[a]
        for t in ts:
            validate(e,base,t,v,ix,l)
        control,pre_ms=timed(create,e,base,v,ix,l)
        crop,cut_ms=timed(take,whole,base["prefix"],ix,l)
        assert footprint(control)==footprint(crop)
        assert torch.equal(fv.index_select(0,ix),v) and torch.equal(fi.index_select(0,ix),ix)
        delta_kv=drift(control,crop,base["prefix"],l)
        assert max(d["rel1"] for d in delta_kv.values())<.003,delta_kv
        locked=hybrid(control,crop,49+l)
        memo=dict(pre=control,post=crop,null=hybrid(crop,control,49+l),locked=locked)
        if l:
            memo.update(text=hybrid(control,locked,l),vision=hybrid(locked,control,l))
        digests={m:fingerprint(kv) for m,kv in memo.items()}
        if kind=="A":
            assert digests["pre"]==old[a]["reuse"]["kv"]["digest"]
        block=dict(drift=delta_kv,storage=footprint(control),pre_ms=pre_ms,cut_ms=cut_ms,digests=digests,events={})
        common["arms"][a]=block
        for i,t in zip(indices,ts,strict=True):
            results={}
            latents={}
            for m in list(memo)[::1-2*((slot+i)%2)]:
                out,z,c=run_one(reader,t,ix,l,memo[m])
                digest=tensor_hash(z)
                if kind=="A" and m=="pre":
                    expected=old[a]["reuse"]["requests"][i]
                    assert expected["digest"]==digest and expected["answer"]==out
                latents[m]=z
                results[m]=dict(answer=out,digest=digest,clock=c,full=delta(ref[i],z,reader.ids))
            for m,z in latents.items():
                results[m].update(pre=delta(latents["pre"],z,reader.ids),post=delta(latents["post"],z,reader.ids))
            block["events"][i]=results
        for m,kv in memo.items():
            assert fingerprint(kv)==digests[m]
        del memo,kv,control,crop,locked
    assert full==fingerprint(whole)
    return common


@torch.inference_mode()
def main():
    initial,prior,baseline=parents()[:3]
    baseline_cfg=read(baseline)
    assert baseline_cfg["base"]==prior and not baseline_cfg["probe"]
    old=read_jsonl(parent_file(baseline,"events.jsonl"))[:24]
    cohort=panel(initial,"pilot")
    probe="probe" in sys.argv
    if probe:
        cohort=cohort[:1]
    e=Engine()
    reader=Answer(e)
    start=time.monotonic()
    count=0
    with (OUT/"events.jsonl").open("x") as f:
        for i,row in enumerate(cohort):
            expired()
            im,p,n,val=prepare(e,row)
            armdata=short(p,n,val)
            base=template(e,p,im,"")
            ts=[template(e,p,im,q["prompt"]) for q in row["questions"]]
            prev=old[i]
            assert prev["id"]==row["id"] and prev["qids"]==[q["id"] for q in row["questions"]]
            for a,(v,ix) in armdata.items():
                assert [confirm(e,base,t,v,ix) for t in ts]==prev["arm"][a]["info"]
            blocks=[]
            for kind in ("A","B","C")[::1-2*(i%2)]:
                indices=list(range(len(ts)))
                for group in ([[j] for j in indices] if kind=="C" else [indices]):
                    expired()
                    t=ts[group[0]] if kind=="C" else base
                    blocks.append(run_block(reader,ts,t,armdata,prev["arm"],group,kind,i+len(blocks)))
            count+=len(ts)
            print(json.dumps(dict(id=row["id"],qids=prev["qids"],blocks=blocks),allow_nan=False),file=f,flush=True)
            print(i,count,round(time.monotonic()-start,2),flush=True)
    save("summary.json",dict(inputs=parents(),items=len(cohort),questions=count,probe=probe,model="3B",
        tokens=reader.ids,cap=8,arms=SHORT,setup_before_timing=True))
if __name__=="__main__":
    main()
