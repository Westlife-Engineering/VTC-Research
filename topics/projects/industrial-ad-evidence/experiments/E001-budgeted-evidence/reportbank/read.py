"""PM01. Write a report under three independent choices of visual memory width."""
import json
import sys
import torch

from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,parent_file,read_jsonl,save,sha
from engine import tensor_hash
from fruitqa.read import setup
from kvreduce.core import answer,storage
from multitask.read import prepare
from phrasebox.generate import CAP,PROMPT
from prefixreuse.kvcore import prefill,confirm,fingerprint
from reportbank.bank import POLICIES,WIDTH,check_prefix,write
from scorecard import parents,read
from unprompted.lock import jobs


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    index,count = map(int,part.split("/"))
    assert 0<=index<count and 1<=count<=24
    ids = parents()
    h = read(ids[2])
    assert model=="7B" and h["inputs"]==ids[:2] and h["prompt"]==PROMPT and h["cap"]==CAP
    examples = jobs(ids[0])
    earlier = read_jsonl(parent_file(ids[2],"phrases.jsonl"))
    assert len(earlier)==len(examples)==24
    e,rd = setup(model,ids,("A","B"))
    path = OUT/"reports.jsonl"
    seen = []
    controls = []
    with path.open("x") as fd:
        for i in range(index,len(examples),count):
            expired()
            r,old = examples[i],earlier[i]
            assert old["ticket"]==r["ticket"] and old["image"]==r["sha256"]
            im,p,_,_ = prepare(e,r)
            t = make(e,p,PROMPT,True,im)
            assert t["template"]==old["template"] and p["repair"]==old["repair"]
            banks = {}
            meta = {}
            pre = t["prefix"]
            for key,a in zip("FM",("full","mean"),strict=True):
                v,ix = representation(p["visual"],a)
                assert old["arms"][a]["content"]==tensor_hash(v) and len(ix)==WIDTH[key]
                check = confirm(e,t,t,v,ix)
                banks[key] = prefill(e,t,v,ix)
                meta[key] = dict(input=check,footprint=storage(banks[key],pre),digest=fingerprint(banks[key]))
            arms = {}
            for q in POLICIES:
                ans = write(rd,t,banks,q,CAP,check=not seen)
                arms[q] = ans
                if q in ("FFF","MMM"):
                    previous = old["arms"]["full" if q=="FFF" else "mean"]
                    ok = previous["tokens"]==ans["tokens"]
                    if not seen:
                        ref, = answer(rd,[t],banks[q[0]],False,cap=CAP,plain=True)
                        assert ans["tokens"]==ref["tokens"] and ref["raw"]==ans["raw"]
                    controls.append(dict(ticket=r["ticket"],arm=q,native=ok,cache=not seen))
            check_prefix(arms)
            for key in banks:
                assert meta[key]["digest"]==fingerprint(banks[key])
            record = dict(ticket=r["ticket"],image=r["sha256"],meta=meta,
                prefix=pre,tail=t["text"]-pre,repair=p["repair"],arms=arms)
            print(json.dumps(record,separators=(",",":"),allow_nan=False),file=fd,flush=True)
            seen.append(i)
            print(i,[a["trigger"] for a in arms.values()],[a["stop"] for a in arms.values()],flush=True)
    save("summary.json",dict(inputs=ids,model=model,part=part,seen=seen,prompt=PROMPT,cap=CAP,checks=controls,
        arms=POLICIES,digest=sha(path.read_bytes()),peak=[torch.cuda.max_memory_allocated(i)
        for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
