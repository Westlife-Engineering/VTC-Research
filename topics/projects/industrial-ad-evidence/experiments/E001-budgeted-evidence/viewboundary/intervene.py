"""OR01. Change only inter-view embeddings or second visual coordinates, after NM compression."""
import json
import sys
import time

import torch

from common import OUT, expired, parent_file, read_jsonl, save
from contrast.language import Sharded
from engine import IMAGE_TOKEN, tensor_hash
from multitask.vqa import Answer
from pairingqa.run_pair import check, compress, decode, render
from scorecard import parents, read
from viewchoice.read import ORDERS, image, panel
from viewchoice.reverse import QUESTIONS, ask

# Keep all nonvisual coordinates even when the inner separator is dropped.
ARMS=("native","t1","xy0","t1xy0","blank_marks","blank_label","blank_all","drop_marks","drop_all")


def plan(ids,pos,blank):
    v=torch.where(ids==IMAGE_TOKEN)[0].view(2,49)
    assert torch.all(v.diff()==1)
    m=torch.arange(int(v[0,-1])+1,int(v[1,0]),device=ids.device)
    assert len(m)>2 and ids[m[0]]==151653 and ids[m[-1]]==151652
    assert ids[v[0,0]-1]==151652 and ids[v[1,-1]+1]==151653
    half=torch.arange(49,device=ids.device)
    xy=torch.stack((half*0,half//7*2,half%7*2))
    d=len(m)+14
    origin=pos[0,0,v[0,0]]
    assert torch.equal(pos[:,0,v[0]],origin+xy)
    assert torch.equal(pos[:,0,v[1]],origin+d+xy)
    assert torch.all(pos[:,0,m]==origin+14+torch.arange(len(m),device=ids.device))
    stop=int(v[1,-1])+1
    assert torch.all(pos[:,0,stop:]==origin+d+14+torch.arange(len(ids)-stop,device=ids.device))
    space=(ids[m[1:-1]]==blank).sum()
    return v,m,d,int(space)


def modify(b,arm,regions,blank_vector):
    assert arm in ARMS
    if arm=="native":
        return b
    v,m,d,_=regions
    x,loc=b["bare"],b["pos"]
    keep,mask=b["keep"],b["mask"]
    if arm in ("t1","t1xy0","xy0"):
        loc=loc.clone()
        if arm!="xy0":
            loc[0,0,v[1]]-=d-1
        if arm!="t1":
            loc[1:,0,v[1]]-=d
    else:
        mode,part=arm.split("_")
        ix={"marks":m[[0,-1]],"label":m[1:-1],"all":m}[part]
        if mode=="drop":
            ok=torch.ones_like(keep,dtype=torch.bool)
            ok[ix]=False
            x,loc,keep,mask=x[:,ok],loc[:,:,ok],keep[ok],mask[:,ok]
        else:
            x=x.clone()
            x[0,ix]=blank_vector
    return dict(bare=x,pos=loc,keep=keep,mask=mask,text=len(keep))


def geometry(e,t,b,space):
    ids=t["ids"][0,b["keep"]]
    v,m,d,prior=plan(ids,b["pos"],space)
    label=ids[m[1:-1]].tolist()
    assert e.tokenizer.decode(label)=="Second image: "
    return (v,m,d,prior),dict(d=d,label=label,marks=ids[m[[0,-1]]].tolist(),space=space,
                            already_spaces=prior,offset=int(v[0,0]),n=b["text"],suffix=int(v[1,-1])+1)


def check_arm(u,b,parts,arm,blank_vector):
    v,m,d,_=parts
    k=u["keep"]
    take=torch.searchsorted(b["keep"],k)
    assert torch.equal(b["keep"][take],k)
    entries=torch.searchsorted(k,b["keep"][v.flatten()]).reshape(2,49)
    assert torch.equal(k[entries],b["keep"][v])
    assert torch.equal(u["bare"][0,entries],b["bare"][0,v])
    assert torch.equal(k[:m[0]],b["keep"][:m[0]])
    end=int(v[1,-1])+1
    suffix=(len(k)-len(b["keep"]))+end
    assert torch.equal(k[suffix:],b["keep"][end:])
    assert torch.equal(u["bare"][:,suffix:],b["bare"][:,end:])
    expect=b["pos"][:,:,take].clone()
    if arm in ("t1","t1xy0"):
        expect[0,0,entries[1]]+=1-d
    if arm in ("xy0","t1xy0"):
        expect[1:,0,entries[1]]-=d
    assert torch.equal(expect,u["pos"])
    if arm.startswith("blank"):
        area={"blank_all":m,"blank_marks":m[[0,-1]],"blank_label":m[1:-1]}[arm]
        assert torch.all(u["bare"][0,area]==blank_vector)
        live=torch.ones_like(k,dtype=torch.bool)
        live[area]=False
        assert torch.equal(u["bare"][:,live],b["bare"][:,live])
    else:
        assert torch.equal(u["bare"],b["bare"][:,take])
    assert len(k)==len(b["keep"])-{"drop_all":len(m),"drop_marks":2}.get(arm,0)
    assert u["mask"].all() and len(k)==u["text"]


def one(e,rd,rs,prior,rev,space,emb,verify,arms,registry):
    views,info=zip(*(image(e,r) for r in rs),strict=True)
    assert list(info)==prior["info"]
    for v in views:
        v["use"]=v["choices"]["mean"]
    scenes=[list(views)[::-1 if i else 1] for i,j in ORDERS]
    checks=[]
    answers={}
    for q in QUESTIONS:
        ts=[render(e,scene,q,bool(order),make_turns=ask)
            for scene,(_,order) in zip(scenes,ORDERS,strict=True)]
        old=rev["conditions"]["real"][q]
        assert [t["text_hash"] for t in ts]==old["templates"]
        assert all(torch.equal(ts[i]["ids"],ts[i+2]["ids"]) for i in range(2))
        canonical=[compress(t,im,"use") for t,im in zip(ts,scenes,strict=True)]
        parts,sig=geometry(e,ts[0],canonical[0],space)
        assert all(torch.equal(b["keep"],canonical[0]["keep"]) and torch.equal(b["pos"],canonical[0]["pos"])
                   for b in canonical)
        assert all(torch.equal(t["ids"][0,b["keep"][parts[1]]],ts[0]["ids"][0,canonical[0]["keep"][parts[1]]])
                   for t,b in zip(ts,canonical,strict=True))
        if q=="defect":
            assert [tensor_hash(b["pos"]) for b in canonical]==prior["arms"]["mean"]["positions"]
            assert prior["arms"]["mean"]["answers"]==old["arms"]["mean"]
        sig["templates"]=old["templates"]
        sig["layouts"]={}
        answers[q]={}
        for arm in arms:
            batch=[modify(b,arm,parts,emb) for b in canonical]
            if verify:
                for u,b in zip(batch,canonical,strict=True):
                    check_arm(u,b,parts,arm,emb)
            sig["layouts"][arm]=dict(length=batch[0]["text"],positions=tensor_hash(batch[0]["pos"]))
            y=decode(rd,batch)
            if arm=="native":
                assert y==old["arms"]["mean"]
            if verify:
                j=1 if q=="clean" else 2
                replay=check(e,rd,ts[j],batch[j],y[j],False)
                assert replay["err"]<.2
                checks.append(dict(arm=arm,q=q,index=j,**replay))
            answers[q][arm]=y
        assert sig==registry.setdefault(q,sig)
    return dict(answers=answers,checks=checks)


@torch.inference_mode()
def main():
    ids=parents()
    part,=sys.argv[1:]
    arms=ARMS if part=="pilot" else ("native","t1","xy0","blank_marks","blank_label","blank_all")
    assert part in {"pilot","rest"}
    rows=panel(ids[0],part)
    a,r=read(ids[1]),read(ids[2])
    assert r["inputs"][:3]==[ids[0],ids[1],ids[3]]
    assert a["part"]==r["part"]==part and a["model"]==r["model"]=="7B"
    prev=read_jsonl(parent_file(ids[1],"choices.jsonl"))
    reverse=read_jsonl(parent_file(ids[2],"reverse.jsonl"))
    e=Sharded(read(ids[3])["source"])
    rd=Answer(e)
    assert rd.ids==a["tokens"]==r["tokens"]
    space,=e.tokenizer.encode(" ",add_special_tokens=False)
    assert e.tokenizer.decode([space])==" "
    emb=e.model.get_input_embeddings()(torch.tensor([space],device=e.device))[0]
    registry={}
    start=time.monotonic()
    with (OUT/"answers.jsonl").open("x") as f:
        for j,(d,o,v) in enumerate(zip(rows,prev,reverse,strict=True)):
            expired()
            assert d["uid"]==o["uid"]==v["uid"]
            cases=[one(e,rd,rs,old,rev,space,emb,not i and not j,arms,registry)
                   for i,(rs,old,rev) in enumerate(zip(d["views"],o["cases"],v["cases"],strict=True))]
            if j==0:
                print(registry)
            print(json.dumps(dict(uid=d["uid"],cases=cases),allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(part,j+1,len(rows),rd.calls,round(time.monotonic()-start,1))
    save("summary.json",dict(inputs=ids,n=len(rows),part=part,arms=arms,registry=registry,
        orders=ORDERS,tokens=rd.ids,calls=rd.calls,replay=len(rows)*16,model="7B",
        peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
