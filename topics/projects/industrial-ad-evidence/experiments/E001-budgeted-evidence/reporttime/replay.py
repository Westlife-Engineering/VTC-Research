"""PJ03. Hold one real report prefix fixed on two different photographs."""
import json
import re
import time
from collections import Counter
import torch
from amend.panel import SETS
from attentionqa.mass import representation
from common import OUT,expired,parent_file,read_jsonl,save
from contrast.language import Sharded
from engine import tensor_hash
from multitask.read import prepare
from reporttime.design import prompt
from reporttime.read import read_windows
from scorecard import parents,read
from unprompted.continue_read import extend
from unprompted.lock import jobs
from unprompted.rubric import SIDE,match

TOKENS=(("left","right"),("upper","lower"),("top","bottom"),("above","below"))
ACCESS=("all","off","first","previous","target")

def find(tok,axis,z):
    if z["stop"]!="eos":
        return None
    m=re.search(r"(?mi)^Position:\s*(.*)$",z["raw"])
    if not m:
        return None
    pattern=r"\b(?:"+("|".join(SIDE[axis]))+r")\b"
    q=re.search(pattern,m[1],re.I)
    if not q:
        return None
    selected=[t for t in TOKENS if q[0] in t]
    if len(selected)!=1:
        return None
    target=m.start(1)+q.start()
    prefix=z["raw"][:target-1]
    if z["raw"][target-1]!=" ":
        return None
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    ids=enc(prefix)
    cand=[enc(" "+w) for w in selected[0]]
    if any(len(u)!=1 for u in cand) or ids!=z["tokens"][:len(ids)]:
        return None
    words=[u[0] for u in cand]
    assert len(ids)>=3 and z["tokens"][len(ids)]==words[selected[0].index(q[0])]
    assert all(enc(prefix+" "+w)==ids+[v] for w,v in zip(selected[0],words))
    return dict(prefix=prefix,n=len(ids),words=words,actual=z["tokens"][len(ids)],
                leak=match(pattern,prefix),pair=selected[0])

def replay(e,t,n,vectors,ix,words):
    b=10
    k=len(ix)
    data=e.assemble(t,vectors[0],ix)
    x=data["inputs_embeds"].expand(b,-1,-1).clone()
    s=x.shape[1]-n
    pre=t["prefix"]
    x[5:,pre:pre+k]=vectors[1]
    pos=data["position_ids"].expand(-1,b,-1).contiguous()
    pad=data["attention_mask"].expand(b,-1).contiguous()
    windows=[(0,n),(0,0),(0,1),(n-2,n-1),(n-1,n)]*2
    with read_windows(e,pre,k,s,windows) as calls:
        y=e.lm(inputs_embeds=x,position_ids=pos,attention_mask=pad,use_cache=True).last_hidden_state
    assert len(calls)==1
    z=e.model.lm_head(y[:,-1].to(e.model.lm_head.weight.device)).float()
    assert z.isfinite().all()
    return dict(pair=z[:,words].tolist(),best=z.argmax(-1).tolist())

@torch.inference_mode()
def main():
    ids=parents()
    free=read(ids[0])
    base,model,orig=free["inputs"][:3]
    assert free["mode"]=="free" and read(ids[1])["inputs"][0]==ids[0]
    e=Sharded(read(model)["source"])
    q={r["ticket"]:r for r in jobs(base)}
    labels=read_jsonl(parent_file(read(base)["inputs"][0],"labels.jsonl"))
    pair={(r["category"],r["defect"],r["where"]):r["ticket"] for r in labels if not r["order"]}
    data={r["ticket"]:r for r in read_jsonl(parent_file(ids[0],"outputs.jsonl"))}
    prior={r["ticket"]:r for par in read(orig)["inputs"][2:4] for r in read_jsonl(parent_file(par,"edits.jsonl"))}
    assert set(q)==set(pair.values())==set(data) and len(q)==24
    count=Counter()
    start=time.monotonic()
    with (OUT/"prefixes.jsonl").open("x") as f:
        for c in SETS:
            for d in (0,1):
                expired()
                tickets=[pair[c,d,j] for j in range(2)]
                ps=[prepare(e,q[u])[1] for u in tickets]
                variants={}
                for arm in ("full","mean"):
                    v=[]
                    for ticket,p in zip(tickets,ps):
                        a,ix=representation(p["visual"],arm)
                        assert tensor_hash(a)==prior[ticket]["arms"][arm]["content"]
                        v.append(a)
                    variants[arm]=v,ix
                for j,ticket in enumerate(tickets):
                    for origin in ("full","mean"):
                        z=data[ticket]["arms"][origin]["answers"]["last_all"]
                        note=find(e.tokenizer,SETS[c][0],z)
                        rec=dict(items=tickets,index=j,origin=origin,note=note,results={})
                        if note is not None:
                            t,n=extend(e,ps[j],prompt(c),note["prefix"],True)
                            assert n==note["n"]
                            for arm,(v,ix) in variants.items():
                                rec["results"][arm]=replay(e,t,n,v,ix,note["words"])
                            count[origin]+=1
                        print(json.dumps(rec,separators=(",",":"),allow_nan=False),file=f,flush=True)
                print(c,d,count,round(time.monotonic()-start,2))
    save("summary.json",dict(inputs=ids,access=ACCESS,matched=count,n=48,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))
if __name__=="__main__":
    main()
