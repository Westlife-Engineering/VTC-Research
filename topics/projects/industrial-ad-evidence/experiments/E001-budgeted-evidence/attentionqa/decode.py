"""MQ02. Carry the same visual-key intervention into every generated position."""
from contextlib import contextmanager
import json
import sys
import time

import torch

from attentionqa.mass import bias, representation
from common import OUT,expired,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.panel import panel
from multitask.read import prepare
from multitask.vqa import Answer,template
from scorecard import parents,read

ARMS = ("full","mean","post","visual","both")


@contextmanager
def access(e,name,pre,k):
    calls = []
    def apply(module,args,kw):
        assert not args
        pad = kw["attention_mask"]
        assert pad.ndim==2 and kw.get("use_cache")
        length = pad.shape[-1]
        cache = kw.get("past_key_values")
        if calls:
            assert kw["input_ids"].shape==(pad.shape[0],1)
            assert length==calls[-1]+1 and cache.get_seq_length()==length-1
            q = 1
        else:
            assert kw["inputs_embeds"].shape[:2]==pad.shape and cache is None
            q = length
        calls.append(length)
        mask = bias(name,pre,k,pad,torch.half)
        kw["attention_mask"] = mask[:,:,-q:,:]
        return args,kw
    old = e.lm.register_forward_pre_hook(apply,with_kwargs=True)
    try:
        yield calls
    finally:
        old.remove()


@torch.inference_mode()
def main():
    model,part,src = sys.argv[1:]
    assert model in ("3B","7B")
    rows = panel(parents()[0],part,src)
    e = Engine() if model=="3B" else Sharded(read(parents()[1])["source"])
    rd = Answer(e)
    n = 0
    begin = time.monotonic()
    with (OUT/"answers.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            expired()
            im,p,ref,z = prepare(e,r)
            ts = [template(e,p,im,v["prompt"],not i) for v in r["questions"]]
            pre, = {t["prefix"] for t in ts}
            row = dict(id=r["id"],questions=[v["id"] for v in r["questions"]],
                       visual=tensor_hash(p["visual"]),image=r["sha256"],repair=p["repair"],
                       template=[t["template"] for t in ts],arms={},calls={})
            for name in ARMS:
                v,ix = representation(p["visual"],name)
                if name in ("full","mean"):
                    ans = rd.run(p,ts,v,ix,name,(0,) if not i else ())
                else:
                    with access(e,name,pre,len(ix)) as calls:
                        ans = rd.run(p,ts,v,ix,name)
                    assert len(calls)==max(len(a["tokens"]) for a in ans)
                    row["calls"][name] = calls
                row["arms"][name] = dict(content=tensor_hash(v),selected=ix.tolist(),answers=ans)
            if not i:
                # Removing the instance hook restores native outputs, including later tokens.
                v,ix = representation(p["visual"],"mean")
                assert rd.run(p,ts,v,ix,"mean")==row["arms"]["mean"]["answers"]
            print(json.dumps(row,separators=(",",":"),allow_nan=False),file=f,flush=True)
            n+=len(ts)
            if not i%8:
                print(i+1,len(rows),n,round(time.monotonic()-begin,2))
    save("summary.json",dict(inputs=parents(),panel=parents()[0],part=part,src=src,n=len(rows),side=392,
                             restored=True,model=model,questions=n,tokens=rd.ids,checks=rd.checks,cap=8,
                             arms=ARMS,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
