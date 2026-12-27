"""MT01. Transplant the same number of text K/V rows from image-aware contexts."""
import sys
import json
import time
import torch
from common import OUT,parent_file,read_jsonl,expired,save
from engine import Engine,tensor_hash
from multitask.panel import panel
from multitask.read import prepare
from multitask.vqa import Answer,template
from prefixreuse.measure import short
from prefixreuse.kvcore import confirm,fingerprint
from prefixreuse.boundaries import create,run_one,take,hybrid
from prefixreuse.segments import partition,patch
from textaccess.role import locate
from scorecard import parents,read

SINGLE=("label","dot","begin","end","newline")


def slots(rec):
    p=rec["positions"]
    yield from p.items()
    for i,tag in enumerate(("first.","last.")):
        for role in SINGLE:
            yield tag+role,[p[role][i]]


def swap(base,source,ids):
    new=[]
    index=torch.tensor(ids,device=base[0][0].device)+125
    assert len(ids)==len(set(ids)) and int(index.max())<base[0][0].shape[2]
    for kv,bv in zip(base,source,strict=True):
        out=[]
        for x,y in zip(kv,bv,strict=True):
            selected=y.index_select(-2,index)
            z=x.index_copy(-2,index,selected)
            assert torch.equal(z.index_select(-2,index),selected)
            out.append(z)
        new.append(tuple(out))
    return tuple(new)


def solve(reader,t,chosen,rec,prev,j,rev):
    e=reader.e
    fv,fi=chosen["full"]
    sv,si=chosen["local"]
    ends=rec["ends"]
    n=ends["T"]
    full=create(e,t,fv,fi,n)
    pre=create(e,t,sv,si,n)
    post=take(full,76,si,n)
    text=hybrid(pre,post,n)
    opts=patch(pre,text,125+ends["S"],125+ends["O"])
    sources=dict(pre=pre,full=full,text=text,addO=opts)
    old=prev["events"][str(j)]
    for k,source in sources.items():
        assert fingerprint(source)==prev["digests"][k]
    ids=dict(slots(rec))
    assert len(ids)==19
    results={}
    for k in list([*sources,*ids])[::1-2*rev]:
        cache=sources[k] if k in sources else swap(pre,text,ids[k])
        ans,z,_=run_one(reader,t,fi if k=="full" else si,n,cache)
        digest=tensor_hash(z)
        if k in sources:
            assert ans==old[k]["answer"] and digest==old[k]["digest"]
        results[k]=dict(answer=ans,digest=digest)
        del cache
    for k,source in sources.items():
        assert fingerprint(source)==prev["digests"][k]
    return results


@torch.inference_mode()
def main():
    pilot,_,bank,prior=parents()[:4]
    assert read(bank)["questions"]==read(prior)["questions"]==119
    layout=read_jsonl(parent_file(bank,"roles.jsonl"))
    parent=read_jsonl(parent_file(prior,"events.jsonl"))
    cohort=panel(pilot,"pilot")
    probe="probe" in sys.argv
    if probe:
        cohort=cohort[:1]
    e=Engine()
    reader=Answer(e)
    clock=time.monotonic()
    count=0
    with (OUT/"events.jsonl").open("x") as handle:
        for i,r in enumerate(cohort):
            expired()
            old=parent[i]
            assert old["id"]==r["id"] and old["qids"]==[q["id"] for q in r["questions"]]
            roles=layout[i]["roles"]
            im,p,n,val=prepare(e,r)
            chosen=short(p,n,val)
            base=template(e,p,im,"")
            events=[]
            for j,(q,rec) in enumerate(zip(r["questions"],roles,strict=True)):
                expired()
                t=template(e,p,im,q["prompt"])
                assert locate(e.tokenizer,q["prompt"],q["options"])==rec
                assert partition(e.tokenizer,t,q)==rec["ends"]==old["ends"][j]
                for a in ("full","local"):
                    assert confirm(e,base,t,*chosen[a])["pre"]==76
                prev,=[b for b in old["blocks"] if b["kind"]=="T" and list(b["events"])==[str(j)]]
                events.append(solve(reader,t,chosen,rec,prev,j,(i+j)%2))
                count+=1
            print(json.dumps(dict(id=r["id"],qids=old["qids"],events=events),allow_nan=False),file=handle,flush=True)
            print(i,count,round(time.monotonic()-clock,2),flush=True)
    save("summary.json",dict(inputs=parents(),probe=probe,items=len(cohort),questions=count,
                       model="3B",positions=bank,tokens=reader.ids,checks=4,variants=19,cap=8))


if __name__=="__main__":
    main()
