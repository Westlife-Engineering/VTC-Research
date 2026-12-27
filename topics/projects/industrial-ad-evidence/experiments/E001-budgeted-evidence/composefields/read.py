"""PV01. Decode three synthetic prefixes. Neither the prompt nor the mixing function takes the target."""
from queryfields.read import Model,digest,inputs,decode,query_rows,KEYS,CAP,options,LETTERS
import json
import time
import torch

from common import OUT,save,expired,parent_file,read_jsonl
from composefields.design import ARMS,WIDTHS,SOURCES,mixtures
from multitask.panel import rgb
from queryfields.design import six
from scorecard import parents,read


def answer(e,templates,v):
    return {k:decode(e,inputs(e,templates[k],v)[1])[0] for k in KEYS}


@torch.inference_mode()
def main():
    ids = parents()
    scope = read(ids[6])
    assert scope["inputs"]==ids[:6] and scope["widths"]==list(WIDTHS) and scope["arms"]==list(ARMS)
    jobs = scope["jobs"]
    items = {r["ticket"]:r for r in query_rows(ids[0])}
    prior = {r["ticket"]:r for r in read_jsonl(parent_file(ids[4],"read.jsonl"))}
    prompts = read(ids[4],"templates.json")
    ok = read(ids[4])
    e = Model(ids[1])
    e.letters = ok["vocab"]
    assert e.audit==ok["audit"] and CAP==ok["cap"]
    for c,p in prompts.items():
        for k in KEYS:
            assert p[k]==options(e.tok,dict(prompt=six(c)[k],answers=LETTERS))
    start = time.monotonic()
    checks = []
    count = 0
    with (OUT/"read.jsonl").open("x") as f:
        for offset in range(0,len(jobs),4):
            block = jobs[offset:offset+4]
            z = {}
            seen = {}
            for job in block:
                expired()
                t,c = job["target"],job["category"]
                p = prior[t]
                assert c==items[t]["category"]==p["category"]
                pix,clip,q = e.image(rgb(items[t]))
                assert items[t]["sha256"]==p["image"] and p["pix"]==digest(pix) and p["clip"]==digest(clip)
                for w in WIDTHS:
                    ref = p["arms"]["q"+str(w)]
                    assert digest(q[w])==ref["rep"]
                    if offset==job["code"]==0:
                        replica = answer(e,prompts[c],q[w])
                        assert replica==ref["answers"]
                        checks.append(dict(ticket=t,width=w,keys=list(replica)))
                    z[t,w] = q[w]
            for job in block:
                for w in WIDTHS:
                    expired()
                    v = mixtures(*(z[job[r],w] for r in SOURCES[1:]))
                    assert tuple(v)==ARMS
                    err = float((v["flip"].float().norm(dim=1)/v["add"].float().norm(dim=1)-1).abs().max())
                    assert err < .001
                    arms = {}
                    for name,x in v.items():
                        assert x.shape==(w,4096) and torch.isfinite(x).all()
                        rep = digest(x)
                        if rep not in seen:
                            seen[rep] = answer(e,prompts[job["category"]],x)
                            count += len(KEYS)
                        else:
                            assert name=="mean" and job["code"]>=2
                        arms[name] = dict(rep=rep,answers=seen[rep],norm=float(x.float().norm(dim=1).mean()))
                    print(json.dumps(dict(**job,width=w,arms=arms,norm_err=err),allow_nan=False,
                                     separators=(",",":")),file=f,flush=True)
                print(offset+job["code"]+1,count,round(time.monotonic()-start,2),flush=True)
            assert len(seen)==20
    assert count==2160 and len(checks)==2
    save("summary.json",dict(inputs=ids,checks=checks,qa=count,cap=CAP,arms=ARMS,widths=WIDTHS,
          exact_images=len(jobs),audit=e.audit,peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
