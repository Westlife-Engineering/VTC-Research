"""L06. One product and one exclusively locked GPU per atomic run. See T01 timing.py."""
import argparse
import json
from functools import partial
import numpy as np
import torch
from common import OUT,PRODUCTS,EXPAND,save,expired,paired,read_jsonl
from engine import Engine
from evidence.memory import data
from roles.data import load_rgb
from scorecard import parents,read
from windows.check import bank_for
from windows.runtime import block_bank,dispatch
from windows.small import Compare,Edge
import timing

ARMS=["fixed.23@588","fixed.23@616","fixed.23@672","heat.9.23.mix@672","dense.9.23.mix@672"]


class Product(Compare):
    def __init__(self,e,product):
        super().__init__(e)
        self.product=product

    def prepare(self,arms):
        p=self.product
        refs,_=data(p)
        for s in (588,616):
            z=bank_for(self.e,refs,s,(23,))[23]
            self.bank[p,s,23]=Edge(z,s)
            del z
        for k,b in bank_for(self.e,refs,672,(16,23)).items():
            self.bank[p,672,k]=block_bank(b)


@torch.inference_mode()
def measure(p,rows,fit,expected,factory=Product,arms=ARMS):
    # All products use the original deterministic dev ordering. Never order on scores or masks.
    ids=[r["id"] for r in rows]
    assert len(set(ids))==len(ids)>=10
    im=[load_rgb(r) for r in rows]
    runner=factory(Engine(),p)
    if hasattr(runner,"bind"):
        runner.bind(im,ids)
    runner.prepare(arms)
    torch.cuda.synchronize()
    save("plan.json",dict(product=p,query_ids=ids,batch=1,warmup=10,arms=arms,cuts=fit,
                          input="memory RGB full native resolution",output="synchronized first host score"))
    records={a:[] for a in arms}
    peaks={a:0 for a in arms}
    seen={}
    err=[]
    with timing.observe(), (OUT/"latency.jsonl").open("x") as stream:
        for phase in ("warmup","forward","reverse"):
            for arm in arms[::-1] if phase=="reverse" else arms:
                expired()
                torch.cuda.reset_peak_memory_stats()
                order=list(range(len(rows)))
                if phase=="warmup":
                    order=order[:10]
                if phase=="reverse":
                    order.reverse()
                for j in order:
                    image=im[j]
                    torch.cuda.synchronize()
                    start=timing.clock()
                    item=runner(arm,p,image,fit)
                    torch.cuda.synchronize()
                    end=timing.clock()
                    key=(arm,ids[j])
                    assert seen.setdefault(key,item)==item
                    diff=abs(item["score"]-expected[key])
                    assert diff<1e-10,(key,diff)
                    err.append(diff)
                    elapsed=(end-start)*1e-6
                    record=dict(phase=phase,arm=arm,id=ids[j],product=p,ms=elapsed,**item)
                    stream.write(json.dumps(record,allow_nan=False)+"\n")
                    if phase!="warmup":
                        records[arm].append(elapsed)
                stream.flush()
                if phase!="warmup":
                    peaks[arm]=max(peaks[arm],torch.cuda.max_memory_allocated()/2**20)
                    print(phase,p,arm,timing.stat(records[arm][-len(rows):]))
    result={}
    for arm,x in records.items():
        assert len(x)==2*len(rows)
        result[arm]=dict(**timing.stat(x),peak_mib=peaks[arm],
                         pass_mean_ms=[float(np.mean(z)) for z in np.split(np.asarray(x),2)],k_max=0,k_min=0,k_mean=0)
    save("checked.json",dict(rows=len(err),same=sum(x==0 for x in err),max_abs=max(err)))
    save("summary.json",dict(product=p,arms=result,objects=len(rows),passes=2,offset="all-dev",exclusive=True))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("product",choices=PRODUCTS+EXPAND)
    ap.add_argument("--profile",action="store_true")
    args=ap.parse_args()
    first,*small=parents()
    p=args.product
    cuts={p:read(read(first)["sim"])["scales"][p]}
    if args.profile:
        assert p==PRODUCTS[0]
        return dispatch(cuts,partial(Product,product=p),ARMS)
    truth={}
    refs,allrows=data(p)
    for run,size in zip(small[:2],(588,616),strict=True):
        cfg=read(run)
        assert not cfg["precheck"] and cfg["product"]==p and cfg["references"]==[r["id"] for r in refs]
        pred=read(run,f"predictions-{size}.json")
        paired(pred,allrows)
        for r in pred:
            truth[f"fixed.23@{size}",r["id"]]=r["score"]
    old=read(first,p+".json")
    assert old["ids"]==[r["id"] for r in allrows]
    for a in ARMS[2:]:
        k=a.split("@")[0].replace("dense.","heat.")
        for i,z in zip(old["ids"],old["values"][k],strict=True):
            truth[a,i]=z
    rows=[r for r in allrows if r["role"]=="dev"]
    measure(p,rows,cuts,truth)


if __name__=="__main__":
    main()
