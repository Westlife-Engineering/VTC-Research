"""PH03. Greedy decoding after ending all image rows at LLaMA block 16."""
import json
import time
from llavadepth.replay import ABC,ENV,Native,PROMPT,difference,digest,record
from llavadepth.core import readout
from common import OUT,expired,parent_file,read_jsonl,save,sha
from identical.freeze import restore
from multitask.panel import rgb
from scorecard import parents,read,table
from PIL import Image
import torch
from transformers.cache_utils import DynamicCache


def remove(v,pre):
    return torch.cat((v[:,:pre],v[:,pre+576:]),dim=1)


def step(e,h,pos,pad,cache,stop):
    # During decoding retain original position IDs, but form the mask for the actual cache length.
    prefill = len(cache)==0
    n = h.size(1)
    for i,layer in enumerate(e.lm.layers):
        dev = layer.input_layernorm.weight.device
        if i==stop:
            pad = remove(pad,e.prefix)
            if prefill:
                h,pos = remove(h,e.prefix),remove(pos,e.prefix)
                n -= 576
                assert (pos[:,e.prefix]==e.prefix+576).all()
        if i==0 or i==stop:
            start = pad.size(1)-n
            cp = torch.arange(start,start+n,device=e.dev)
            bias = e.lm._update_causal_mask(pad,h.to(e.dev),cp,start)
        assert cache.get_seq_length(i)==start
        h = layer(h.to(dev),position_ids=pos.to(dev),attention_mask=bias.to(dev) if bias is not None else None,
                  cache_position=cp.to(dev),past_key_value=cache,use_cache=True)[0]
        assert h.shape[:2]==pos.shape and h.size(1)==n
        assert cache[i][0].shape==cache[i][1].shape==(2,32,pad.size(1),128)
    h = e.lm.norm(h.to(e.dev))
    last = h[torch.arange(2,device=e.dev),pad.sum(1)-1] if prefill else h[:,0]
    return e.model.lm_head(last).float()


def generate(e,x,pos,pad,stop):
    seq = [[],[]]
    eos = e.tok.eos_token_id
    cache = DynamicCache()
    trace = []
    for i in range(8):
        z = step(e,x,pos,pad,cache,stop)
        assert torch.isfinite(z).all()
        if i==0:
            first = z
        trace.append([cache.get_seq_length(j) for j in range(32)])
        ids = z.argmax(-1)
        for s,token in zip(seq,ids.tolist(),strict=True):
            if not s or s[-1]!=eos:
                s.append(token)
        if all(s[-1]==eos for s in seq):
            break
        x = e.lm.embed_tokens(ids[:,None])
        pos = pad.sum(1,keepdim=True)
        pad = torch.cat((pad,pad.new_ones((2,1))),dim=1)
    return first,dict(first=record(e,first),trace=trace,seq=seq,
                      eos=[s[-1]==eos for s in seq],
                      raw=[e.tok.decode(s,skip_special_tokens=True).strip() for s in seq])


@torch.inference_mode()
def main():
    frozen,assets,mv,pilot = parents()[:4]
    h = read(pilot)
    assert h["inputs"][:3]==[frozen,assets,mv] and h["part"]=="pilot" and h["prompt"]==PROMPT
    old = read_jsonl(parent_file(pilot,"depth.jsonl"))
    jobs = restore(frozen,"pilot")
    assert len(jobs)==24
    rows = []
    checks = []
    t = time.monotonic()
    with (OUT/"generation.jsonl").open("x") as f:
        for i,((d,rs),r) in enumerate(zip(jobs,old,strict=True)):
            assert d["uid"]==r["uid"]
            qs = [dict(prompt=PROMPT+a["prompt"],answers=list(ABC)) for a in d["views"]]
            if i==0:
                e = Native(read(assets),qs)
                assert e.mapping==h["map"]
            else:
                e.questions(qs)
            assert [sha(t["text"].encode()) for t in e.opts]==r["templates"]
            assert all(tok==h["tokens"] for tok in e.tokens)
            for j,(row,case) in enumerate(zip(rs,r["cases"],strict=True)):
                expired()
                im = rgb(row).resize((392,392),Image.Resampling.BICUBIC)
                pix,v = e.visual(im)
                assert row["sha256"]==case["image"] and digest(v)==case["visual"]
                x,pos,pad = e.feed(v,torch.arange(576,device=e.dev),False)
                assert digest(pos)==case["position"]
                native,full = generate(e,x,pos,pad,32)
                assert full["first"]==case["arms"]["native"]
                z,cut = generate(e,x,pos,pad,16)
                pre = e.prefix+576
                cache = e.lm(inputs_embeds=x[:1,:pre],position_ids=pos[:1,:pre],use_cache=True).past_key_values
                y = readout(e,x,pos,pad,cache,"front")
                check = difference(e,z,y)
                checks.append(check)
                out = dict(uid=d["uid"],image=case["image"],full=full,cut=cut,cache=record(e,y),check=check)
                print(json.dumps(out,allow_nan=False,separators=(",",":")),file=f,flush=True)
                for k,view in enumerate(d["views"]):
                    goal = view["targets"][j]
                    a,b = full["raw"][k],cut["raw"][k]
                    rows.append(dict(full=int(a==goal),cut=int(b==goal),same=int(a==b),
                        first=int(full["first"]["top"][k]==cut["first"]["top"][k]),
                        seq=int(full["seq"][k]==cut["seq"][k]),saved=int(a!=goal==b),lost=int(a==goal!=b),
                        full_valid=int(a in list("ABCD")),cut_valid=int(b in list("ABCD")),
                        full_stop=int(full["eos"][k]),cut_stop=int(cut["eos"][k])))
            if i%4==0:
                print(i+1,round(time.monotonic()-t,2),check,flush=True)
    assert len(rows)==96
    metrics = {k:sum(r[k] for r in rows) for k in rows[0]}
    table("stop.csv",[dict(n=len(rows),**metrics,agree_cache=sum(c["same"] for c in checks),
                         max_choice=max(c["choice"] for c in checks),max_logit=max(c["max"] for c in checks))])
    save("summary.json",dict(inputs=parents(),model="LLaVA7",tokens=h["tokens"],prompt=PROMPT,
         stop=[32,16],cap=8,part="pilot",n=len(jobs),env=ENV,freeze=h["freeze"],
         map=e.mapping,side=336,peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
