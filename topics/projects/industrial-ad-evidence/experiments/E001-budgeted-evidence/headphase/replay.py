"""PO01. Read two question orderings from one independently compacted visual prefix."""
import json
import math
import sys
import time

# PH switches to the native LLaVA environment before any torch import.
if __name__=="__main__" and sys.argv[1]=="LLaVA7":
    from llavadepth.replay import ABC,ENV,Native,PROMPT,digest,record
    from llavadepth.core import Prefix,mask
else:
    from contrast.language import Sharded
    from engine import tensor_hash
    from kvreduce.core import answer
    from multitask.precision import recover
    from multitask.vqa import template,Answer
    from prefixreuse.kvcore import prefill,fingerprint

import torch
from PIL import Image
from common import OUT,expired,parent_file,read_jsonl,save,sha
from headphase.core import ARMS,account,duplicate,select
from identical.freeze import restore
from multitask.panel import rgb
from scorecard import parents,read


def llava(e,im,old):
    pix,v = e.visual(im)
    x,pos,pad = e.feed(v,torch.arange(576,device=e.dev),False)
    pre = e.prefix
    cut = pre+576
    assert (pos==torch.arange(x.shape[1],device=e.dev)).all()
    assert torch.equal(x[0,:cut],x[1,:cut]) and pad[:,:cut].all()
    assert digest(pos)==old["position"] and digest(pix)==old["pixels"]
    assert digest(v)==old["visual"] and sha(im.tobytes())==old["rgb"]
    cache = e.lm(inputs_embeds=x[:1,:cut],position_ids=pos[:1,:cut],use_cache=True).past_key_values

    def query(state,weighted):
        h = x[:,cut:]
        w = 144 if weighted else 576
        m = mask(pre,h.shape[1],w,False,h)
        if weighted:
            m[:,:,:,pre:pre+w] = math.log(4)
        for i,(layer,kv) in enumerate(zip(e.lm.layers,state,strict=True)):
            dev = layer.input_layernorm.weight.device
            prefix = Prefix(i,tuple(t.to(dev) for t in kv),pre+w)
            assert type(layer.self_attn).__name__=="LlamaSdpaAttention"
            h = layer(h.to(dev),position_ids=pos[:,cut:].to(dev),attention_mask=m.to(dev),
                      past_key_value=prefix,use_cache=False)[0]
            assert prefix.used
        h = e.lm.norm(h.to(e.dev))
        z = e.model.lm_head(h[torch.arange(len(x),device=e.dev),pad.sum(1)-cut-1]).float()
        return record(e,z)
    return pre,cache,query


def qwen(rd,im,views,old,audit):
    e = rd.e
    p = e.prepare(im,392,taps=(16,))
    recover(e,p)
    ts = [template(e,p,im,v["prompt"],audit) for v in views]
    assert tensor_hash(p["visual"])==old["visual"]
    assert [t["template"] for t in ts]==old["template"]
    pre, = {t["prefix"] for t in ts}
    assert torch.equal(ts[0]["pos"][:,:,:pre+196],ts[1]["pos"][:,:,:pre+196])
    cache = prefill(e,ts[0],p["visual"],torch.arange(196,device=e.device))
    assert fingerprint(cache)==old["origin"]

    def query(state,weighted):
        masses = []
        def capture(module,args,z):
            masses.append(z.float().softmax(-1)[:,rd.letter[:4]].sum(-1).tolist())
        hook = e.model.lm_head.register_forward_hook(capture)
        try:
            y = answer(rd,ts,state,weighted,cap=1)
        finally:
            hook.remove()
        mass, = masses
        return dict(top=[t["tokens"][0] for t in y],scores=[t["scores"] for t in y],mass=mass)
    return pre,cache,query


def difference(a,b):
    err = max(abs(u-v) for x,y in zip(a["scores"],b["scores"],strict=True)
              for u,v in zip(x[:4],y[:4],strict=True))
    assert err<.5,err
    return dict(max_error=err,same=sum(i==j for i,j in zip(a["top"],b["top"],strict=True)))


@torch.inference_mode()
def main():
    model, = sys.argv[1:]
    assert model in ("7B","LLaVA7")
    ll = model=="LLaVA7"
    side,depth,heads,nq = (24,32,32,32) if ll else (14,28,4,28)
    frozen,base,assets,tests = parents()[:4]
    ref = read(base)
    assert ref["inputs"][:2]==[frozen,assets] and read(tests)["tests"]>=2
    jobs = restore(frozen,"pilot")
    archive = read_jsonl(parent_file(base,"depth.jsonl"))
    assert (ref["part"],ref["model"])==("pilot",model) and len(jobs)==len(archive)==ref["n"]==24
    meta = read(assets)
    if not ll:
        e = Sharded(meta["source"])
        rd = Answer(e)
        assert rd.ids==ref["tokens"]
    t = time.monotonic()
    counts = {}
    with (OUT/"phase.jsonl").open("x") as f:
        for i,((d,rs),old) in enumerate(zip(jobs,archive,strict=True)):
            assert old["uid"]==d["uid"] and d["digests"]==[r["sha256"] for r in rs]
            if ll:
                qs = [dict(prompt=PROMPT+v["prompt"],answers=list(ABC)) for v in d["views"]]
                if i==0:
                    e = Native(meta,qs)
                    assert e.mapping==ref["map"] and meta["freeze"]==ref["freeze"]
                else:
                    e.questions(qs)
                assert all(a==ref["tokens"] for a in e.tokens)
                assert [sha(q["text"].encode()) for q in e.opts]==old["templates"]
                assert (e.prefix,e.text)==(old["prefix"],old["text"])
            cfg = e.model.config
            assert (cfg.num_attention_heads,cfg.num_key_value_heads)==(nq,heads)
            cases=[]
            for j,(row,before) in enumerate(zip(rs,old["cases"],strict=True)):
                audit = i==0 and j==0
                assert row["sha256"]==before["image"]
                im = rgb(row).resize((392,392),Image.Resampling.BICUBIC)
                pre,cache,query = llava(e,im,before) if ll else qwen(rd,im,d["views"],before,audit)
                arms,checks = {},{}
                for a in ARMS:
                    expired()
                    state = select(cache,pre,side,a)
                    weighted = a!="full"
                    stats = account(state,pre,depth,heads,side**2//(4 if weighted else 1))
                    assert counts.setdefault(a,stats)==stats
                    y = arms[a] = query(state,weighted)
                    if a=="full":
                        assert y==before["arms"]["full"]
                    elif audit and a in ("mean","A0","B0","C0"):
                        checks[a] = difference(y,query(duplicate(state,pre),False))
                    del state
                cases.append(dict(image=row["sha256"],visual=before["visual"],arms=arms,checks=checks))
                del cache,query
            print(json.dumps(dict(uid=d["uid"],cases=cases),allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,d["task"],round(time.monotonic()-t,2),cases[0]["checks"],flush=True)
    save("summary.json",dict(inputs=parents(),model=model,tokens=ref["tokens"],part="pilot",n=len(jobs),
         env=ENV if ll else dict(transformers="4.51.3"),accounts=counts,nq=nq,map=e.mapping,
         weighted="compressed only: log(4)",peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
