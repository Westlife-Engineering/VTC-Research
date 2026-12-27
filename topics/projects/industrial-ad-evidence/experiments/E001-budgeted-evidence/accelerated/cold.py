"""T4g. One locked 7B process per deployment fixture, independently rebuilt from the training pool."""
import time
BEGIN=time.perf_counter_ns()

import argparse
import torch
from common import PRODUCTS,product_rows,save
from contrast.standalone import VisualOnly
from accelerated.deploy import POLICIES,Layout,bank,fit
from accelerated.verify import dev
from roles.data import load_rgb
from scorecard import read
from timing import observe,stat


def elapsed(t):
    return (time.perf_counter_ns()-t)*1e-9


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("policy",choices=POLICIES)
    ap.add_argument("ctrl")
    ap.add_argument("archive")
    ap.add_argument("started",type=int)
    a=ap.parse_args()
    p=PRODUCTS[0]
    setup=dict(interpreter_s=(BEGIN-a.started)*1e-9,imports_s=elapsed(BEGIN))
    t=time.perf_counter_ns()
    torch.cuda.init()
    torch.cuda.synchronize()
    setup["cuda_s"]=elapsed(t)
    arm=POLICIES[a.policy]
    with observe():
        def stage(name,fn):
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter_ns()
            obj=fn()
            torch.cuda.synchronize()
            setup[name+"_s"]=elapsed(t)
            setup[name+"_peak_mib"]=torch.cuda.max_memory_allocated()/2**20
            return obj
        e=stage("model",lambda:VisualOnly(read(a.ctrl)["source"],"7B"))
        layout=stage("layout",lambda:Layout(e,392))
        refs=product_rows(p,"extra",roles=("extra",))["extra"]
        train=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
        assert len({q["id"] for q in refs+train})==len({q["group"] for q in refs+train})==24
        assert all(not q["label"] and q["official_pool"]=="train" for q in refs+train)
        images=stage("normal_decode",lambda:[load_rgb(q) for q in refs+train])
        banks=stage("bank",lambda:bank(layout,arm,images[:8]))
        model,fitted=stage("fit",lambda:fit(layout,arm,banks,images[8:]))
        setup["ready_s"]=elapsed(a.started)
        setup["resident_mib"]=torch.cuda.memory_allocated()/2**20
        setup["bank_mib"]=sum(b.size_bytes for b in banks.values())/2**20
        setup["reserved_mib"]=torch.cuda.memory_reserved()/2**20
        rows=dev(p)
        assert not ({q["group"] for q in rows}&{q["group"] for q in refs+train})
        query=[load_rgb(q) for q in rows]
        events=[]
        torch.cuda.reset_peak_memory_stats()
        for phase in ("warm","forward","reverse"):
            order=list(range(len(query)))
            if phase=="warm":
                order=order[:10]
            if phase=="reverse":
                order.reverse()
            for i in order:
                torch.cuda.synchronize()
                t=time.perf_counter_ns()
                result=model.score(query[i])
                torch.cuda.synchronize()
                ms=elapsed(t)*1.e3
                events.append(dict(id=rows[i]["id"],phase=phase,ms=ms,**result))
        peak=torch.cuda.max_memory_allocated()/2**20
    save("scores.json",events)
    save("fit.json",dict(references=[q["id"] for q in refs],train=[q["id"] for q in train],fit=fitted))
    # The scoring table is only opened after all measured outputs have been saved.
    archived=read(a.archive,p+".json")
    z=archived["scores"][a.policy]
    ids=archived["ids"]
    go=archived["calls"][a.policy]
    assert ids[:16]==[q["id"] for q in train]
    assert fitted["scores"]==z[:16] and fitted["called"]==[i in go for i in range(16)]
    assert model.threshold==max(z[:16])
    errors=[]
    for event in events:
        j=ids.index(event["id"])
        errors.append(abs(event["score"]-z[j]))
        assert event["called"]==(j in go) and event["alert"]==(z[j]>model.threshold)
    assert max(errors)<1e-11
    summary=dict(policy=a.policy,product=p,setup=setup,first=events[0]["ms"],peak=peak,max_error=max(errors),
                 calls=len(events),warmup=stat([e["ms"] for e in events[:10]]),stats=stat([e["ms"] for e in events[10:]]))
    print(summary)
    save("summary.json",summary)


if __name__=="__main__":
    main()
