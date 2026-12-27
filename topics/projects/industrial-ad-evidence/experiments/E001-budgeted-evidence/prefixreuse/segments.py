"""MI03. Four operational boundaries, plus same-question KV row interventions."""
import json
import sys
import time
import torch
from common import OUT,parent_file,read_jsonl,save,expired
from engine import Engine,tensor_hash
from multitask.panel import panel
from multitask.read import prepare
from multitask.vqa import Answer,template,QUESTION
from prefixreuse.measure import short
from prefixreuse.kvcore import fingerprint,confirm,timed
from prefixreuse.boundaries import create,take,hybrid,run_one
from prefixreuse.crop_kv import validate
from scorecard import parents,read

KINDS="USOT"


def partition(tokenizer,t,q):
    # Exact original token spans, including the literal space and line ending.
    first=t["prefix"]+196
    ids=t["ids"][0,first:].tolist()
    opts="".join(chr(65+i)+". "+v+"\n" for i,v in enumerate(q["options"]))
    body=q["prompt"]
    assert body.startswith("Question: ") and body.endswith(opts)
    left="<|vision_end|>"+QUESTION
    ends={}
    for k,value in zip("USO",("Question:",body[:-len(opts)],body),strict=True):
        tokens=tokenizer.encode(left+value,add_special_tokens=False)
        assert ids[:len(tokens)]==tokens,(k,len(tokens),len(ids))
        ends[k]=len(tokens)
    assert ids[ends["O"]]==151645
    ends["T"]=len(ids)-1
    assert 1<ends["U"]<ends["S"]<ends["O"]<ends["T"]
    return ends


def patch(original,replacement,start,end):
    assert 0<=start<end<=original[0][0].shape[2]
    return tuple(tuple(torch.cat((a[:,:,:start],b[:,:,start:end],a[:,:,end:]),dim=-2)
                 for a,b in zip(u,v,strict=True)) for u,v in zip(original,replacement,strict=True))


def solve(reader,ts,base,qids,ends,selected,prev,kind,reverse):
    e=reader.e
    fv,fi=selected["full"]
    sv,si=selected["local"]
    n=ends[qids[0]][kind]
    assert kind=="U" or len(qids)==1 and base is ts[qids[0]]
    for j in qids:
        assert n==ends[j][kind]
        for x,ix in ((fv,fi),(sv,si)):
            validate(e,base,ts[j],x,ix,n)
    costs={}
    inputs={"full":(fv,fi),"pre":(sv,si)}
    caches={}
    for name in ("full","pre")[::1-2*reverse]:
        caches[name],costs[name]=timed(create,e,base,*inputs[name],n)
    full,pre=caches["full"],caches["pre"]
    post,costs["cut"]=timed(take,full,76,si,n)
    caches["post"]=post
    if kind=="T":
        text=hybrid(pre,post,n)
        pointer=125
        caches["text"]=text
        for k in KINDS:
            edge=125+ends[qids[0]][k]
            caches["add"+k]=patch(pre,text,pointer,edge)
            caches["drop"+k]=patch(text,pre,pointer,edge)
            pointer=edge
        assert pointer==pre[0][0].shape[2]
        caches["copy"]=patch(pre,pre,125,pointer)
    before={k:fingerprint(x) for k,x in caches.items()}
    out={}
    for j in qids:
        row={}
        for m in list(caches)[::1-2*(reverse^(j%2 if kind=="U" else 0))]:
            ans,z,c=run_one(reader,ts[j],fi if m=="full" else si,n,caches[m])
            row[m]=dict(answer=ans,digest=tensor_hash(z),clock=c)
        if kind=="T":
            old,=[b for b in prev["blocks"] if b["kind"]=="C" and b["indices"]==[j]]
            assert before["full"]==old["full_sha"] and before["copy"]==before["pre"]
            for m in ("pre","full","text","post","copy"):
                key="pre" if m=="copy" else m
                if m=="full":
                    expected=old["events"][str(j)]
                else:
                    b=old["arms"]["local"]
                    expected=b["events"][str(j)][key]
                    assert before[m]==b["digests"][key]
                for field in ("answer","digest"):
                    assert row[m][field]==expected[field]
        out[j]=row
    assert all(fingerprint(cache)==before[m] for m,cache in caches.items())
    return dict(kind=kind,after=n,reverse=reverse,clocks=costs,events=out,digests=before)


@torch.inference_mode()
def main():
    initial,_,first,prior=parents()[:4]
    assert read(prior)["inputs"][:3]==parents()[:3] and read(prior)["items"]==24
    panel_rows=panel(initial,"pilot")
    probe="probe" in sys.argv
    if probe:
        panel_rows=panel_rows[:1]
    original=read_jsonl(parent_file(first,"events.jsonl"))
    recent=read_jsonl(parent_file(prior,"events.jsonl"))
    e=Engine()
    reader=Answer(e)
    timer=time.monotonic()
    count=0
    with (OUT/"events.jsonl").open("x") as f:
        for i,row in enumerate(panel_rows):
            expired()
            assert original[i]["id"]==recent[i]["id"]==row["id"]
            qs=row["questions"]
            assert recent[i]["qids"]==[q["id"] for q in qs]
            im,p,n,val=prepare(e,row)
            selected=short(p,n,val)
            stub=template(e,p,im,"Question:")
            ts=[template(e,p,im,q["prompt"]) for q in qs]
            ends=[partition(e.tokenizer,t,q) for t,q in zip(ts,qs,strict=True)]
            assert all(t["prefix"]==76 for t in ts)
            for m in ("full","local"):
                assert [confirm(e,stub,t,*selected[m]) for t in ts]==original[i]["arm"][m]["info"]
            blocks=[]
            rev=i%2
            indices=list(range(len(ts)))
            for k in KINDS[::1-2*rev]:
                groups=[indices] if k=="U" else [[j] for j in indices[::1-2*rev]]
                for ids in groups:
                    expired()
                    base=stub if k=="U" else ts[ids[0]]
                    blocks.append(solve(reader,ts,base,ids,ends,selected,recent[i],k,rev))
            count+=len(ts)
            print(json.dumps(dict(id=row["id"],qids=recent[i]["qids"],ends=ends,blocks=blocks),
                                     allow_nan=False),file=f,flush=True)
            print(i,count,round(time.monotonic()-timer,2),flush=True)
    save("summary.json",dict(probe=probe,inputs=parents(),items=len(panel_rows),questions=count,
           model="3B",arm="local",tokens=reader.ids,cap=8,kinds=KINDS))


if __name__=="__main__":
    main()
