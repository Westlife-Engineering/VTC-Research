"""NR01. Prefix prefill and independent late questions, no question context in stored states."""
import json,sys,time
import torch

from attentionqa.mass import representation
from common import OUT,expired,parent_file,read_jsonl,save
from engine import tensor_hash
from fruitqa.design import KEYS,WORDS,qa,images
from fruitqa.read import setup,templates,LIMIT
from kvreduce.core import answer,compact,expand,storage,discrepancy
from locofields.data import load_rgb
from multitask.precision import recover
from prefixreuse.kvcore import prefill,fingerprint
from scorecard import parents,read

METHODS = ("mean","post","repeat","rep.mean","rep.weight","rep.last",
           "full","full.mean","full.weight","full.first","full.last")


def run(e,rd,p,ts,cap,audit):
    pre, = {t["prefix"] for t in ts}
    # p comes from the visual processor. Only the actual question templates
    # define the language prefix (the generic image-only stub can be shorter).
    assert all(t["n"]==p["n"]==196 and torch.equal(t["before"],ts[0]["before"]) for t in ts)
    for t in ts:
        assert torch.equal(t["ids"][:,:pre+196],ts[0]["ids"][:,:pre+196])
        assert torch.equal(t["pos"][:,:,:pre+196],ts[0]["pos"][:,:,:pre+196])
        assert torch.equal(t["before"],e.model.get_input_embeddings()(t["ids"][:,:pre]))
    responses,details,tests = {},{},{}

    def examine(k,c,w=False):
        details[k] = dict(**storage(c,pre),weighted=w)
        responses[k] = answer(rd,ts,c,w,cap)
        if audit and k in ("mean","repeat","full"):
            tests["2d."+k] = discrepancy(responses[k],answer(rd,ts,c,False,cap,plain=True))

    for source in ("mean","repeat","full"):
        v,ix = representation(p["visual"],source)
        states = prefill(e,ts[0],v,ix)
        checksum = fingerprint(states)
        examine(source,states)
        if source=="mean":
            examine("post",states,True)
            if audit:
                tests["expanded"] = discrepancy(answer(rd,ts,expand(states,pre),False,cap),responses["post"])
        else:
            repeat = source=="repeat"
            key = "rep." if repeat else "full."
            average = compact(states,pre,repeat)
            examine(key+"mean",average)
            examine(key+"weight",average,True)
            if audit:
                tests[key+"expanded"] = discrepancy(answer(rd,ts,expand(average,pre),False,cap),responses[key+"weight"])
            if not repeat:
                examine("full.first",compact(states,pre,False,"first"),True)
            examine(key+"last",compact(states,pre,repeat,"last"),True)
        assert checksum==fingerprint(states)
        details[source].update(prefix_hash=checksum)
    assert list(responses)==list(METHODS)
    return dict(answers=responses,details=details,checks=tests)


@torch.inference_mode()
def main():
    model, = sys.argv[1:]
    ids = parents()
    raw,mass = ids[:2]
    h,extra = read(raw),read(mass)
    assert h["model"]==model==extra["model"] and extra["inputs"][0]==raw
    cases = images(h["panel"])
    base = read_jsonl(parent_file(raw,"read.jsonl"))
    new = read_jsonl(parent_file(mass,"mass.jsonl"))
    e,rd = setup(model,ids,WORDS,index=2)
    assert rd.ids==h["tokens"]==extra["tokens"]
    t0 = time.monotonic()
    qs = list(qa().values())
    with (OUT/"answers.jsonl").open("x") as f:
        for i,(r,z,u) in enumerate(zip(cases,base,new,strict=True)):
            expired()
            assert z["ticket"]==u["ticket"]==r["ticket"]
            im = load_rgb(r)
            p = e.prepare(im,392,taps=(16,),prompt=qs[0])
            repair = recover(e,p)
            assert p["n"]==196 and repair==z["meta"]["392"]["repair"]
            assert tensor_hash(p["visual"])==z["meta"]["392"]["native"]
            ts = templates(e,p,im,qs,True,WORDS,not i)
            assert [t["template"] for t in ts]==z["arms"]["full"]["templates"]
            obs = run(e,rd,p,ts,LIMIT,not i)
            for arm in ("full","mean","repeat","post"):
                old = (z if arm=="full" else u)["arms"][arm]["answers"]
                check = discrepancy(old,obs["answers"][arm])
                assert check["max_error"]<.5,check
                obs["checks"]["parent."+arm] = check
            print(json.dumps(dict(ticket=r["ticket"],**obs),allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(cases),round(time.monotonic()-t0,2),obs["checks"]["parent.full"])
    save("summary.json",dict(inputs=ids,panel=h["panel"],n=len(cases),model=model,methods=METHODS,
                             keys=KEYS,words=WORDS,tokens=rd.ids,cap=LIMIT,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
