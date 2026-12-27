"""PM02. Average an existing KV cache, or write with no image until the requested field."""
import sys
import json
import torch

from batchcode.recheck import make
from common import OUT,expired,parent_file,read_jsonl,save,sha
from fruitqa.read import setup
from kvreduce.core import compact,storage
from layerbudget.columns import select
from multitask.read import prepare
from phrasebox.generate import PROMPT,CAP
from prefixreuse.kvcore import prefill,confirm,fingerprint
from reportbank.bank import SINGLE,WIDTH,write,check_prefix
from scorecard import parents,read
from unprompted.lock import jobs


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    ids = parents()
    h = read(ids[2])
    assert model=="7B" and h["part"]==part and h["inputs"][:2]==ids[:2]
    assert h["prompt"]==PROMPT and h["cap"]==CAP
    examples = jobs(ids[0])
    first = read_jsonl(parent_file(ids[2],"reports.jsonl"))
    e,rd = setup(model,ids,("A","B"))
    result = OUT/"single.jsonl"
    entry = None
    with result.open("x") as f:
        for i,g in zip(h["seen"],first,strict=True):
            expired()
            r = examples[i]
            assert g["ticket"]==r["ticket"] and g["image"]==r["sha256"]
            im,p,_,_ = prepare(e,r)
            t = make(e,p,PROMPT,True,im)
            pre = t["prefix"]
            ix = torch.arange(196,device=e.device)
            v = p["visual"]
            assert g["meta"]["F"]["input"]==confirm(e,t,t,v,ix) and t["text"]==190
            full = prefill(e,t,v,ix)
            banks = dict(F=full,K=compact(full,pre,False),O=select(full,pre,(0,)*len(full)))
            metrics = {k:dict(footprint=storage(v,pre),digest=fingerprint(v)) for k,v in banks.items()}
            assert metrics["F"]["digest"]==g["meta"]["F"]["digest"]
            arms = {a:write(rd,t,banks,a,CAP,check=entry is None) for a in SINGLE}
            check_prefix(arms)
            assert arms["FFF"]==g["arms"]["FFF"]
            no_image = dict(before=metrics["O"]["digest"],control=arms["OOO"])
            if entry is None:
                entry = no_image
            assert no_image==entry
            assert all(metrics[k]["digest"]==fingerprint(b) for k,b in banks.items())
            print(json.dumps(dict(ticket=r["ticket"],image=r["sha256"],meta=metrics,arms=arms),
                             separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i,[a["trigger"] for a in arms.values()],[a["stop"] for a in arms.values()],flush=True)
    save("summary.json",dict(inputs=ids,seen=h["seen"],part=part,prompt=PROMPT,cap=CAP,model=model,
        arms=SINGLE,digest=sha(result.read_bytes()),control=entry,
        peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
