"""PF02. A frozen reader with each product assigned only to its omitted fold."""
import json
import sys
import time

import torch

from amend.design import LETTERS
from amend.read import CAP
from attributelearn.design import KEYS_FIT,LOSSES,SEED,partition,schedule
from attributelearn.fit import content
from attributelearn.geometry import KEYS,SPLITS
from common import OUT,expired,save,parent_file,sha
from engine import tensor_hash
from fruitqa.read import setup
from learnmerge.pooling import from_state
from scorecard import parents,read


def weights(ids,model,fold,held):
    prior = 4+(model=="7B")
    fits = ids[prior:prior+len(LOSSES)]
    origin = read(ids[0])["inputs"][:3]
    hashes = []
    for name,key in zip(LOSSES,fits,strict=True):
        r = read(key)
        assert r["inputs"][:4]==[ids[0],*origin]
        assert (r["model"],r["fold"],r["loss"],r["mode"])==("3B",fold,name,"fit")
        assert (r["seed"],r["steps"],r["parameters"])==(SEED,96,170)
        assert r["initial_mean"] and r["reloaded"] and r["fit"]==list(KEYS_FIT)
        assert r["omitted"]==list(SPLITS[fold]) and set(r["templates"])==set(r["train"])
        assert r["sequence"]==json.loads(json.dumps(schedule(fold)))
        assert all(set(z)==set(KEYS_FIT) for z in r["templates"].values())
        hashes.append(sha(parent_file(key,"inputs.json").read_bytes()))
        assert hashes[-1]==r["input_sha"]
        assert sha(parent_file(key,"weights.json").read_bytes())==r["weight_sha"]
        rows = read(key,"inputs.json")
        assert {z["category"] for z in rows}==set(r["train"])
        seen = {z["digest"] for z in rows}
        assert len(seen)==len(rows)==48 and not seen&held and len(held)==24
        assert all(z["fold"]!=fold and z["category"] not in SPLITS[fold] for z in rows)
    assert len(set(hashes))==1
    return dict(zip(LOSSES,fits,strict=True))


@torch.inference_mode()
def main():
    model,f = sys.argv[1:]
    fold = int(f)
    ids = parents()
    cats,data,by,checks = partition(ids,model,fold,False)
    fits = weights(ids,model,fold,{q["sha256"] for q in data})
    e,rd = setup(model,ids,LETTERS)
    ops = {k:from_state(read(uid,"weights.json"),e.device) for k,uid in fits.items()}
    start = time.monotonic()
    seen = set()
    with (OUT/"answers.jsonl").open("x") as fd:
        for i,q in enumerate(data):
            expired()
            tk,c = q["ticket"],q["category"]
            p,ts,base,ix = content(e,q,checks[tk],KEYS,c not in seen)
            seen.add(c)
            x = p["visual"]
            item = dict(ticket=tk,digest=q["sha256"],repair=p["repair"],arms={},
                        templates={k:t["template"] for k,t in ts.items()})
            arms = {"full":(x,torch.arange(196,device=x.device)),"mean":(base,ix)}
            for k,op in ops.items():
                y,kx = op(x)
                assert y.shape==base.shape and torch.isfinite(y).all() and torch.equal(kx,ix)
                arms[k] = y,kx
            for k,(v,kx) in arms.items():
                label = "recovered" if k=="full" and p["repair"] else k
                ans = rd.run(p,list(ts.values()),v,kx,label,(0,5) if not i else (),CAP)
                item["arms"][k] = dict(content=tensor_hash(v),ids=kx.tolist(),
                    answers=dict(zip(KEYS,ans,strict=True)),delta=float((v.float()-base.float()).square().mean().sqrt())
                    if k!="full" else None)
            print(json.dumps(item,allow_nan=False,separators=(",",":")),file=fd,flush=True)
            print(i+1,len(data),rd.calls,round(time.monotonic()-start,2),flush=True)
    assert len(seen)==2 and rd.calls==len(data)*(2+len(LOSSES))
    save("summary.json",dict(inputs=ids,model=model,fit_ids=fits,fold=fold,n=len(data),categories=cats,
         calls=rd.calls,keys=KEYS,tokens=rd.ids,checks=rd.checks,cap=CAP,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
