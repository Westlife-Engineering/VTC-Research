"""MZ01. Keep a question before the image, vary only which earlier keys visual queries can access."""
from contextlib import contextmanager
import json
import sys
import time

from PIL import Image
import torch

from common import OUT,expired,save,sha
from contrast.language import Sharded
from engine import Engine,IMAGE_TOKEN,tensor_hash
from identical.freeze import restore
from identical.read import variants
from multitask.panel import rgb
from multitask.precision import recover
from multitask.vqa import ABC,Answer,template,turns
from scorecard import parents,read

MODES = ("after","open","body","stem","blocked")
BUDGETS = ("full","mean")


def boundary(tok,text,raw,index):
    # A cut must not leave a token on the visible side that contains hidden text.
    parts = tok.encode(text[:index],add_special_tokens=False)
    while raw[:len(parts)]!=parts:
        parts.pop()
    decoded = tok.decode(parts,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    assert text[:index].startswith(decoded) and index-len(decoded)<=3
    return len(parts),index-len(decoded)


def before(e,p,img,q,check):
    prompt = q["prompt"]
    msg = turns(img,prompt)
    content = msg[0]["content"]
    assert len(content)==6 and content[3]["type"]=="image" and content[-1]["text"]==prompt
    msg[0]["content"] = [content[i] for i in (0,1,4,5,2,3)]
    text = e.processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,add_vision_id=False)
    tok = e.tokenizer
    raw = tok.encode(text,add_special_tokens=False)
    pre = raw.index(IMAGE_TOKEN)
    assert raw.count(IMAGE_TOKEN)==1 and text.count(prompt)==1
    i = text.index(prompt)
    opts = "".join(a+". "+x+"\n" for a,x in zip(ABC,q["options"]))
    assert prompt.endswith(opts) and prompt.startswith("Question:")
    # Hide trailing bridge tokens up to the first visual code in all three controls.
    cut,errors = {},{}
    for m,k in (("body",i+len(prompt)),("stem",i+len(prompt)-len(opts)),("blocked",i+len("Question:"))):
        cut[m],errors[m] = boundary(tok,text,raw,k)
    assert 0<cut["blocked"]<cut["stem"]<cut["body"]<pre
    n = p["n"]
    ids = torch.tensor([raw[:pre]+[IMAGE_TOKEN]*n+raw[pre+1:]],device=e.device)
    mask = torch.ones_like(ids)
    if check:
        batch = e.processor(text=[text],images=[img],return_tensors="pt")
        assert batch["input_ids"][0].tolist()==ids[0].tolist() and batch["attention_mask"].all()
        assert torch.equal(batch["image_grid_thw"].to(e.device),p["grid"])
        assert torch.equal(batch["pixel_values"].to(e.device,torch.half),p["pixels"])
    for a in ABC:
        assert raw+tok.encode(a,add_special_tokens=False)==tok.encode(text+a,add_special_tokens=False)
    pos = e.model.get_rope_index(ids,p["grid"],attention_mask=mask)[0]
    emb = e.model.get_input_embeddings()(ids)
    return dict(ids=ids,mask=mask,pos=pos,text=len(raw)-1,n=n,prefix=pre,before=emb[:,:pre].clone(),
                after=emb[:,pre+n:].clone(),template=sha(text.encode()),cuts=cut,rounding=errors)


def visibility(starts,ends,k,pad,dtype,extra=None):
    b,n = pad.shape
    i = torch.arange(n,device=pad.device)
    blocked = ((i[None,:]>i[:,None])[None]|~pad.bool()[:,None,:])
    assert len(starts)==len(ends)==b
    for j,(s,p) in enumerate(zip(starts,ends)):
        assert 0<s<=p<n-k
        blocked[j,p:p+k,s:p] = True
        if extra is not None:
            assert len(extra)==b and len(set(extra[j]))==len(extra[j])
            assert all(s<=a<p for a in extra[j])
            blocked[j,p:p+k,extra[j]] = False
    storage = torch.empty((b,1,n,((n+7)//8)*8),device=pad.device,dtype=dtype)
    view = storage[:,:,:,:n].zero_()
    view.masked_fill_(blocked[:,None],torch.finfo(dtype).min)
    return view


@contextmanager
def alter(e,ts,k,mode,extra=None):
    handles = []
    states = []
    pre = [t["prefix"] for t in ts]
    cut = [t["cuts"][mode] if mode not in ("open","after") else p for t,p in zip(ts,pre)]
    def edit(mod,args,kw):
        # Only prefill creates visual queries. Decode visits past keys natively.
        if kw.get("inputs_embeds") is not None:
            pad = kw["attention_mask"]
            assert kw.get("past_key_values") is None and not states
            kw["attention_mask"] = visibility(cut,pre,k,pad,kw["inputs_embeds"].dtype,extra)
        return args,kw
    def capture(mod,args,result):
        h = result.last_hidden_state
        if h.shape[1]>1:
            assert not states and len(h)==len(pre)==2
            states.append(torch.stack([v[p:p+k] for v,p in zip(h,pre)]))
    handles.append(e.lm.register_forward_pre_hook(edit,with_kwargs=True))
    handles.append(e.lm.register_forward_hook(capture))
    try:
        yield states
    finally:
        for h in handles:
            h.remove()


def run_one(e,rd,r,views,check):
    im = rgb(r).resize((392,392),Image.Resampling.BICUBIC)
    p = e.prepare(im,392,taps=(16,))
    repair = recover(e,p)
    first = [before(e,p,im,v,check) for v in views]
    last = [template(e,p,im,v["prompt"],check) for v in views]
    output = dict(visual=tensor_hash(p["visual"]),image=r["sha256"],repair=repair,
                  layouts={},arms={},verify={})
    for which,ts in (("late",last),("early",first)):
        output["layouts"][which] = [dict(template=t["template"],prefix=t["prefix"],text=t["text"],
                                   cuts=t.get("cuts"),rounding=t.get("rounding"),
                                   positions=tensor_hash(t["pos"])) for t in ts]
    for name,v,ix in variants(p["visual"]):
        if name not in BUDGETS:
            continue
        for mode in MODES:
            ts = last if mode=="after" else first
            with alter(e,ts,len(ix),mode) as states:
                items = rd.run(p,ts,v,ix,name)
            h, = states
            a,b = h.float()
            delta = float((a-b).norm()/a.norm())
            key = name+"."+mode
            if check and mode in ("after","open"):
                orig = rd.run(p,ts,v,ix,name,(0,1) if not repair else ())
                err = (torch.tensor([u["scores"] for u in orig])-torch.tensor([u["scores"] for u in items])).abs()
                output["verify"][key] = dict(native=not repair,maximum=float(err.max()),equal=orig==items)
                assert err.max()<=.0625 and all(a["tokens"]==b["tokens"] for a,b in zip(orig,items))
            output["arms"][key] = dict(selected=ix.tolist(),content=tensor_hash(v),answers=items,
                                       distance=delta,states=[tensor_hash(g) for g in h])
    return output


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    assert model in ("3B","7B")
    ids = parents()
    frozen = ids[1 if model=="3B" else 2]
    jobs = restore(frozen,part)
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    start = time.monotonic()
    with (OUT/"causal.jsonl").open("x") as f:
        for i,(d,rows) in enumerate(jobs):
            expired()
            cases = [run_one(e,rd,r,d["views"],not i) for r in rows]
            assert cases[0]["layouts"]==cases[1]["layouts"]
            print(json.dumps(dict(uid=d["uid"],cases=cases),allow_nan=False,separators=(",",":")),file=f,flush=True)
            if not i%3:
                print(i+1,len(jobs),round(time.monotonic()-start,2))
    save("summary.json",dict(inputs=ids,model=model,frozen=frozen,n=len(jobs),part=part,tokens=rd.ids,cap=8,
                             modes=MODES,budgets=BUDGETS,calls=rd.calls,checks=rd.checks,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
