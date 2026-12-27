"""NC01. Query-independent fixed words that read an image only once per arm."""
import json
import sys
import time
import torch
from common import save,OUT,expired,read_jsonl,parent_file
from engine import Engine,tensor_hash
from multitask.vqa import Answer,template
from multitask.read import prepare,variants
from prefixreuse.kvcore import fingerprint
from prequestion.fixed import pairset,exact,WORDS
from prequestion.state import build,preamble,strip,append,solve,describe,question,drift
from scorecard import parents,read


def produce(e,r,previous,tokens):
    im,p,normal,dist=prepare(e,r)
    stub=template(e,p,im,"")
    assert previous["id"]==r["id"] and previous["visual"]==tensor_hash(p["visual"])
    assert previous["refvis"]==tensor_hash(normal["visual"])
    states={}
    for fmt,(v,ix) in views(p,normal,dist,previous).items():
        for cue,z in tokens.items():
            whole=build(e,stub,v,ix,z)
            assert whole[0][0].shape[2]==93+len(ix)
            states[cue+"."+fmt]=whole
    return im,p,normal,stub,states


def views(p,n,val,previous):
    out={}
    for origin,u in (("own",p),("ref",n)):
        for k,v,ix in variants(u["visual"],n["visual"],val):
            if k in ("full","mean"):
                if origin=="own":
                    assert previous["arms"][k]["content"]==tensor_hash(v)
                    assert previous["arms"][k]["selected"]==ix.tolist()
                out[k+"."+origin]=(v,ix)
    out["none.blank"]=(v[:0],ix[:0])
    return out


def cross(a,b,pre):
    states=dict(a)
    for k,v in b.items():
        if k.endswith(".own"):
            states[k[:-3]+"wrong"]=v
        elif k.endswith(".blank"):
            assert fingerprint(v)==fingerprint(a[k])
    assert len(states)==14
    words={k:strip(v) for k,v in states.items()}
    anchored={k:append(pre,v) for k,v in words.items()}
    groups={"word":words,"anchored":anchored}
    for label in ("full","mean","none"):
        groups["live_"+label]={k:v for k,v in states.items() if k.split(".")[1]==label}
    meta={}
    for tag,data in groups.items():
        meta[tag]={}
        for k,x in data.items():
            label,fmt,orig=k.split(".")
            n=int({"full":196,"mean":49,"none":0}[fmt])
            record=describe(x)
            assert record["shape"][2]==dict(word=16,anchored=92).get(tag,93+n)
            assert all(torch.equal(z[:,:,-16:],w)
                       for kv,text in zip(x,words[k],strict=True) for z,w in zip(kv,text,strict=True))
            meta[tag][k]=dict(meta=record,pre=93+n,visual=n)
    shifts={}
    for k,x in words.items():
        if k.endswith(".own"):
            cue,fmt,_=k.split(".")
            shifts[k]={source:drift(x,words[cue+"."+fmt+"."+source]) for source in ("ref","wrong")}
            shifts[k]["blank"]=drift(x,words[cue+".none.blank"])
    return groups,meta,shifts


def record(reader,index,pair,rows,pre,tokens):
    side=index%2
    im,p,_,stub,own=pair[side]
    other=pair[1-side][-1]
    groups,meta,shifts=cross(own,other,pre)
    r=rows[index]
    queries=[]
    for j,q in enumerate(r["questions"]):
        expired()
        body=question(reader.e,p,im,q,WORDS,tokens)
        inputs=dict(ids=tensor_hash(body["ids"]),pos=tensor_hash(body["pos"]),n=body["ids"].numel())
        answers={}
        for tag,members in groups.items():
            names=list(members)[::1-2*((index+j)%2)]
            out=solve(reader,body,[members[k] for k in names])
            if j==0 and index<2:
                rev=solve(reader,body,[members[k] for k in names[::-1]])
                assert out==rev[::-1],tag
            for k,v in zip(names,out,strict=True):
                answers[tag.split("_")[0]+"."+k]=v
        assert len(answers)==42
        queries.append(dict(id=q["id"],inputs=inputs,answers=answers))
    for tag,members in groups.items():
        for k,x in members.items():
            assert fingerprint(x)==meta[tag][k]["meta"]["digest"]
    return dict(i=index,id=r["id"],swapped=index^1,source=r["source"],status=r["status"],
        common=fingerprint(pre),states=meta,drift=shifts,requests=queries,
        repair=[p["repair"],pair[side][2]["repair"]])


@torch.inference_mode()
def main():
    first,prev,words=parents()[:3]
    rows=pairset(first)
    records=read_jsonl(parent_file(prev,"answers.jsonl"))
    probe="probe" in sys.argv
    if probe:
        rows=rows[:2]
    e=Engine()
    reader=Answer(e)
    cfg=read(words)
    tokens=exact(e.tokenizer)
    assert cfg["words"]==WORDS and cfg["tokens"]==tokens and reader.ids==read(prev)["tokens"]
    clock=time.monotonic()
    count=0
    pre=None
    with (OUT/"events.jsonl").open("x") as f:
        for i in range(0,len(rows),2):
            expired()
            pair=[produce(e,rows[j],records[j],tokens) for j in (i,i+1)]
            for j in (i,i+1):
                one=preamble(e,pair[j%2][3])
                if pre is None:
                    pre=one
                assert fingerprint(pre)==fingerprint(one)
                z=record(reader,j,pair,rows,pre,tokens)
                count+=len(z["requests"])
                print(json.dumps(z,allow_nan=False),file=f,flush=True)
                print(j,count,round(time.monotonic()-clock,2),flush=True)
            del pair
    save("summary.json",dict(inputs=parents(),items=len(rows),questions=count,probe=probe,model="3B",
          tokens=reader.ids,fixed=tokens,cap=8,methods=42,peak=torch.cuda.max_memory_allocated(),
          preamble=describe(pre),elapsed=time.monotonic()-clock))


if __name__=="__main__":
    main()
