"""Short native continuation to check response format on the two main 3B paths."""
from collections import defaultdict,Counter
import json
import torch
from binding.complete import complete
from binding.words import categorize
from binding.panel import CS,base,rows
from binding.reader import Reader
from rowlink.marks import layouts,questions,draw,label
from common import parent_file,read_jsonl,sha,save,expired,OUT
from engine import Engine,tensor_hash
from scorecard import parents,read,table


@torch.inference_mode()
def main():
    run=parents()[0]
    s=read(run)
    assert s["questions"]==questions() and s["model"]=="3" and s["stage"]=="compress"
    rec=iter(read_jsonl(parent_file(run,"events.jsonl")))
    e=Engine()
    rd=Reader(e,questions())
    selected=["full","both"]
    checks={}
    stats=defaultdict(Counter)
    count=0
    with (OUT/"generated.jsonl").open("x") as f:
        for row in rows(range(6),s["start"],s["end"]):
            rgb=base(row)
            for u,v in CS:
                expired()
                d=next(rec)
                im=draw(rgb,u,v)
                assert d["id"]==row["id"] and d["rgb"]==sha(im.tobytes())
                p=rd.prepare(im)
                for arm in selected:
                    ix=torch.as_tensor(layouts()[arm],device=e.device)
                    z=p["visual"][ix]
                    prior=d['arms'][arm]
                    assert tensor_hash(z)==prior["content"] and tensor_hash(ix)==prior["coords"]
                    ans,audit=complete(rd,z,ix,prior,arm not in checks)
                    if arm not in checks:
                        checks[arm]=audit
                    for i,(q,a) in enumerate(zip(questions(),ans,strict=True)):
                        y=int(label(q,u,v)<0)
                        gold,other=q["answers"][y],q["answers"][1-y]
                        cat=categorize(a["answer"],gold,other)
                        pair=prior['pair'][i]
                        strict=pair[y]>pair[1-y]
                        first=prior['top'][i]==s['tokens'][i][y]
                        present=prior['top'][i] in s['tokens'][i]
                        stats[arm,q["task"]].update({"n":1,"first":int(first),"strict":int(strict),
                            cat:1,"exact":int(a["answer"].strip()==gold),"eos":int(a["eos"]),
                            "out":int(not present),"out_hit":int(not present and cat=="hit"),
                            "loss":int(strict and cat!="hit"),"gain":int(not strict and cat=="hit")})
                    print(json.dumps(dict(id=d["id"],u=u,v=v,arm=arm,outputs=ans)),file=f,flush=True)
                    count+=1
            print(row["product"],count,flush=True)
    assert next(rec,None) is None and count==96
    cols="n first strict hit miss both none exact eos out out_hit gain loss".split()
    table("3B-short.csv",[dict(arm=arm,task=q,**{k:x[k] for k in cols}) for (arm,q),x in stats.items()])
    save("summary.json",dict(source=run,calls=count,cap=16,checks=checks,peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
