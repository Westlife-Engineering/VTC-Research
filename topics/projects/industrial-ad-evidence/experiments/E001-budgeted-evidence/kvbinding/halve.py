"""Validate real compressed caches against the original NR replay and explicit duplication."""
import sys
import torch
from attentionqa.mass import representation
from common import expired
from kvbinding.decode import answer as paired_answer
from kvbinding.pairs import MODES,setup,halve,histogram,twice
from kvreduce.core import compact,answer,storage,discrepancy
from prefixreuse.kvcore import prefill,fingerprint

ARMS=("full","full.weight",*MODES,"product.raw")


def evaluate(e,rd,p,ts,prior,cap=10):
    pre,={t["prefix"] for t in ts}
    for t in ts:
        assert t["n"]==p["n"]==196 and torch.equal(t["before"],ts[0]["before"])
        assert torch.equal(t["ids"][:,:pre+196],ts[0]["ids"][:,:pre+196])
        assert torch.equal(t["pos"][:,:,:pre+196],ts[0]["pos"][:,:,:pre+196])
    state=prefill(e,ts[0],*representation(p["visual"],"full"))
    initial=fingerprint(state)
    assert initial==prior["details"]["full"]["prefix_hash"]
    plan=setup(state,pre)
    counts=histogram(plan)
    out,checks,details={},{},{}
    for name in ARMS:
        expired()
        if name in ("full","full.weight"):
            cache=state if name=="full" else compact(state,pre,False)
            out[name]=answer(rd,ts,cache,name=="full.weight",cap)
            checks[name]=discrepancy(prior["answers"][name],out[name])
        else:
            cache=halve(state,pre,plan,name.split(".")[0])
            out[name]=paired_answer(rd,ts,cache,name!="product.raw",cap)
            if name=="product":
                checks["twice"]=discrepancy(answer(rd,ts,twice(cache,pre),False,cap),out[name])
        details[name]=storage(cache,pre)
    assert initial==fingerprint(state)
    return dict(answers=out,checks=checks,hashes={"full":initial},groups=counts,details=details)


if __name__=="__main__":
    task,=sys.argv[1:]
    if task=="NO":
        from kvbinding.read import main
    else:
        assert task=="MF"
        from kvbinding.multi import main
    main(evaluate,("full",),ARMS)
