"""RL01. Read the same question twice from a common compacted visual cache."""
import sys
import json
import time
import math
from claimkey.native import source,build
import torch
from common import OUT,expired,save,sha
from headphase.core import account
from latejoin.core import mask,distance
from localresponse.core import ARMS,prepare,rebuild,replicate
from scorecard import parents,read


def inspect(run,front,tail,pos,banks,parts,w,audit,ref,counts):
    depth=len(banks["F"])
    heads=banks["F"][0][0].shape[1]
    assert (depth,heads,w) in ((28,4,196),(32,32,576))
    answers,checks={},{}
    def query(cache,factor):
        n=tail.shape[1]
        width=cache[0][0].shape[2]-front
        state=tuple(tuple(t.expand(2,-1,-1,-1) for t in kv) for kv in cache)
        m=mask(tail,front,width,front+width,n,list(range(n)))
        if factor!=1:
            m[:,:,:,front:front+width]=math.log(factor)
        return run(tail,pos,state,m.expand(2,-1,-1,-1),False)[0]
    for arm in ARMS:
        expired()
        if arm in ("full","mean"):
            cache=banks["F" if arm=="full" else "M"]
            factor=1
        else:
            cache=rebuild(banks["F"],parts,front,arm)
            factor=4 if arm=="pool" else 2
        size=w//4 if arm=="mean" else w//factor
        sz=account(cache,front,depth,heads,size)
        assert counts.setdefault(arm,sz)==sz
        answer=query(cache,factor)
        answers[arm]=answer
        if arm in ("full","mean"):
            checks[arm]=distance(answer,ref["arms"][arm])
            assert checks[arm]["max_error"]<.2
        elif audit and arm in ("pool","pair","slope","wide"):
            checks["repeat."+arm]=distance(answer,query(replicate(cache,front,factor),1))
            assert checks["repeat."+arm]["max_error"]<.3
        del cache
    return answers,checks


@torch.inference_mode()
def main():
    model,part=sys.argv[1:3]
    ids=parents()
    assert read(ids[6])["passed"]==5
    file=OUT/"local.jsonl"
    counts={}
    tic=time.monotonic()
    with file.open("x") as f:
        for i,(e,rd,run,d,rs,raw,slots,baseline) in enumerate(source(ids,part)):
            items=[]
            for j,(r,o,ref) in enumerate(zip(rs,raw["cases"],baseline["cases"],strict=True)):
                assert r["sha256"]==ref["image"]
                audit=i<2 and not j
                pre,w,tail,pos,banks,_=build(e,rd,d,r,o,slots,audit)
                parts,quality=prepare(banks["F"],pre,math.isqrt(w))
                answers,checks=inspect(run,pre,tail,pos,banks,parts,w,audit,ref,counts)
                items.append(dict(image=o["image"],arms=answers,checks=checks,errors=quality))
                del parts,banks
            print(json.dumps(dict(uid=d["uid"],cases=items),separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,d["task"],round(time.monotonic()-tic,2),flush=True)
    save("summary.json",dict(inputs=ids,model=model,n=i+1,part=part,tokens=read(ids[1])["tokens"],counts=counts,
         arms=ARMS,digest=sha(file.read_bytes()),peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
