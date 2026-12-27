"""PJ01 and PJ02. The visual keys remain present. Restrict reading by query time only."""
from contextlib import contextmanager
import json
import sys
import time

import torch
from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,parent_file,read_jsonl,save
from engine import tensor_hash
from fruitqa.read import setup
from multitask.read import prepare
from reporttime.design import CONDITIONS,STEM,WORDS,FREE_CAP,CAP,bounds,prompt
from scorecard import parents,read
from unprompted.continue_read import extend
from unprompted.lock import jobs

def mask_for(pad,pre,k,start,ranges,q):
    # All text beyond user/system and assistant role delimiters starts at start.
    b,n=pad.shape
    t=torch.arange(n,device=pad.device)
    query=t[-q:]
    keep=(query[:,None]>=t[None,:])[None]&pad.bool()[:,None,:]
    u=query-start
    active=(u[None,:]<0)|((u[None,:]>=ranges[:,0,None])&(u[None,:]<ranges[:,1,None]))
    keep &= active[:,:,None] | ((t<pre)|(t>=pre+k))[None,None,:]
    assert keep.shape==(b,q,n)
    out=torch.zeros((b,1,q,((n+7)//8)*8),dtype=torch.float16,device=pad.device)[:,:,:,:n]
    return out.masked_fill_(~keep[:,None],torch.finfo(out.dtype).min)

@contextmanager
def read_windows(e,pre,k,start,windows):
    spans=torch.tensor(windows,device=e.device)
    calls=[]
    def apply(module,args,kw):
        pad=kw["attention_mask"]
        assert pad.ndim==2 and kw["use_cache"] and not args
        n=pad.shape[1]
        if calls:
            assert n==calls[-1]+1 and kw["past_key_values"].get_seq_length()==n-1
            q=1
        else:
            assert start<=n and kw.get("past_key_values") is None
            q=n
        kw["attention_mask"]=mask_for(pad,pre,k,start,spans,q)
        calls.append(n)
        return args,kw
    handle=e.lm.register_forward_pre_hook(apply,with_kwargs=True)
    try:
        yield calls
    finally:
        handle.remove()

def plans(e,p,c,free):
    out={}
    if free:
        for order in ("last","first"):
            t=make(e,p,prompt(c,order=="first"),True)
            for m in ("all","off"):
                out[order+"_"+m]=t,0,bounds(m,0)
    else:
        for name,(prev,jump,mode) in CONDITIONS.items():
            t,n=extend(e,p,prompt(c),prev+STEM,True)
            if jump:
                t["pos"][:,:,-n:]+=jump
            out[name]=t,n,bounds(mode,n)
        for name in ("early","review","late","off","prefix","stem"):
            assert torch.equal(out[name][0]["ids"],out["long"][0]["ids"])
        assert torch.equal(out["gap"][0]["pos"][:,:,-7:],out["long"][0]["pos"][:,:,-7:])
    return out

def evaluate(e,rd,p,plan,visual,ix,arm,free,check):
    ts=[u[0] for u in plan.values()]
    pre,={t["prefix"] for t in ts}
    start,={t["text"]-n+len(ix) for t,n,_ in plan.values()}
    assert start>pre+len(ix)
    windows=[w for _,_,w in plan.values()]
    cap=FREE_CAP if free else CAP
    with read_windows(e,pre,len(ix),start,windows) as calls:
        ans=rd.run(p,ts,visual,ix,arm,cap=cap)
    assert max(len(z["tokens"]) for z in ans)==len(calls)
    if free:
        for a,b in ((0,1),(2,3)):
            assert ans[a]["scores"]==ans[b]["scores"] and ans[a]["tokens"][0]==ans[b]["tokens"][0]
    if check:
        tag=arm if not p["repair"] else "recovered"
        ref=rd.run(p,ts,visual,ix,tag,(0,2),cap=2)
        for j in (0,2):
            a=ans[j]
            delta=max(abs(x-y) for x,y in zip(a["scores"],ref[j]["scores"]))
            assert delta<.125
            rd.checks.append(dict(arm=arm,index=j,mask_diff=delta,matched=a["tokens"][:2]==ref[j]["tokens"]))
    return dict(answers=dict(zip(plan,ans,strict=True)),start=start,k=len(ix),
                size=calls[0],templates=[t["template"] for t in ts],ranges=windows)

@torch.inference_mode()
def main():
    mode,=sys.argv[1:]
    assert mode in ("control","free")
    free=mode=="free"
    ids=parents()
    rows=jobs(ids[0])
    assert read(ids[3])["lengths"]==[21,54,7] and read(ids[3])["inputs"]==ids[:3]
    assert read(ids[2])["inputs"][0]==ids[0]
    prev=read(ids[2])["inputs"][2:4]
    prior={r["ticket"]:r for par in prev for r in read_jsonl(parent_file(par,"edits.jsonl"))}
    e,rd=setup("7B",ids,WORDS)
    expected={r["ticket"]:r for r in read_jsonl(parent_file(ids[2],"open.jsonl"))}
    assert [r["ticket"] for r in rows]==list(expected) and len(rows)==24
    start=time.monotonic()
    with (OUT/"outputs.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            expired()
            ticket=r["ticket"]
            assert expected[ticket]["digest"]==r["sha256"]==prior[ticket]["image"]
            c=r["category"]
            im,p,_,_=prepare(e,r)
            if not i:
                make(e,p,prompt(c),True,im)
            plan=plans(e,p,c,free)
            rec=dict(ticket=ticket,sha256=r["sha256"],category=c,repair=p["repair"],arms={})
            for arm in ("full","mean"):
                v,ix=representation(p["visual"],arm)
                old=prior[ticket]["arms"][arm]
                assert tensor_hash(v)==old["content"] and ix.tolist()==old["ids"]
                rec["arms"][arm]=evaluate(e,rd,p,plan,v,ix,arm,free,not i)
            print(json.dumps(rec,separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(rows),round(time.monotonic()-start,2))
    save("summary.json",dict(inputs=ids,model="7B",mode=mode,words=WORDS,tokens=rd.ids,n=len(rows),
         checks=rd.checks,calls=rd.calls,cap=FREE_CAP if free else CAP,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))

if __name__=="__main__":
    main()
