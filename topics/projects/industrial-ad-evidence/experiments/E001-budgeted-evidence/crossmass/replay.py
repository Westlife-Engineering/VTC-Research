"""MV01. LLaVA-1.5 MMAD development probe with additive causal masks."""
import json
import time

# ME enters its native environment before importing torch or transformers.
from otherfamily.replay import ENV,Native,digest
import torch
from PIL import Image

from common import OUT,expired,save,sha
from crossmass.weights import ARMS,audit_mask,bias
from multitask.panel import panel,rgb
from scorecard import parents,read

ABC="ABCDE"
PROMPT=("You are an industrial inspector who checks products by images. "
        "You should judge whether there is a defect in the query image and answer the questions about it.\n"
        "Answer with the option's letter from the given choices directly.\n")


def prompts(r):
    return [dict(prompt=PROMPT+q["prompt"],answers=list(ABC)) for q in r["questions"]]


def output(e,x,pos,pad):
    result=e.lm(inputs_embeds=x,position_ids=pos,attention_mask=pad,use_cache=False)
    h=result.last_hidden_state
    return e.model.lm_head(h[torch.arange(len(x),device=e.dev),pad.sum(1)-1]).float()


def replace_mask(e,x,pos,pad,mode,k,validate):
    # In 4.40.2, passing a 4D mask directly binarizes it. Replace only this instance
    # for one call. The original 2D path independently determines allowed keys.
    weights=bias(mode,e.prefix,k,pad,x.dtype)
    if validate:
        audit_mask(weights,mode,e.prefix,k,pad)
    old=e.lm._update_causal_mask
    assert "_update_causal_mask" not in e.lm.__dict__
    received=[]
    def make(*args,**kw):
        native=old(*args,**kw)
        if native is None:
            assert pad.all()
        else:
            assert torch.equal(native.eq(0),weights.ge(0))
            assert torch.equal(native.lt(0),weights.lt(0))
        return weights
    def hook(module,inputs,kwargs):
        actual=kwargs["attention_mask"]
        assert type(module).__name__=="LlamaSdpaAttention"
        assert torch.equal(actual,weights.to(actual.device))
        received.append(module.layer_idx)
    handles=[]
    try:
        if validate:
            for layer in e.lm.layers:
                handles.append(layer.self_attn.register_forward_pre_hook(hook,with_kwargs=True))
        e.lm._update_causal_mask=make
        z=output(e,x,pos,pad)
    finally:
        del e.lm._update_causal_mask
        for h in handles:
            h.remove()
    if validate:
        assert received==list(range(32))
    return z


def native(e,pix,x,pos,pad,z):
    # Single unpadded native and manual inputs must agree exactly. Batch precision
    # is separately measured, without mixing its answers with the single run.
    n=int(pad[0].sum())
    assert torch.equal(pos[0,:n],torch.arange(n,device=e.dev))
    m=e.model
    inp=m.prepare_inputs_labels_for_multimodal(e.ids[0],None,None,None,None,pix)[4]
    assert torch.equal(inp,x[:1,:n])
    v=m(input_ids=e.ids[0],images=pix,use_cache=False).logits[0,-1].float()
    w=m(inputs_embeds=inp,position_ids=pos[:1,:n],use_cache=False).logits[0,-1].float()
    assert torch.equal(v,w)
    return dict(n=n,single=digest(v),tokens=e.tokens[0],scores=v[e.tokix[0]].tolist(),
                batch_max=float((v-z[0]).abs().max()),
                batch_pair=float((v[e.tokix[0]]-z[0,e.tokix[0]]).abs().max()),
                batch_top=bool(v.argmax()==z[0].argmax()))


def examine(e,im,valid,validate):
    pix,v=e.visual(im)
    mean=v.float().reshape(12,2,12,2,-1).mean((1,3)).reshape(144,-1).half()
    dense=torch.arange(576,device=e.dev)
    anchors=dense.view(24,24)[::2,::2].reshape(-1)
    out={}
    checks={}
    for name in ARMS:
        expired()
        full=name=="full"
        compact=name.startswith("tight_")
        mode=name.removeprefix("tight_")
        vals,ix=(v,dense) if full else (mean,anchors)
        x,pos,pad=e.feed(vals,ix,compact)
        loc=pos[:,e.prefix:e.prefix+len(vals)]
        coords=torch.arange(len(vals),device=e.dev) if compact else ix
        assert (loc==coords[None]+e.prefix).all()
        assert (pos[:,e.prefix+len(vals)]==e.prefix+(len(vals) if compact else 576)).all()
        z=replace_mask(e,x,pos,pad,mode,len(vals),validate)
        assert torch.isfinite(z).all()
        if mode in ("full","mean"):
            b=output(e,x,pos,pad)
            d=(z-b).abs()
            checks[name]=dict(max=float(d.max()),pair=float(d.gather(1,e.tokix).max()),
                              top=int((z.argmax(1)==b.argmax(1)).sum()),exact=int((d==0).all(1).sum()))
            assert checks[name]["pair"]<.125
        if full and validate:
            checks["native"]=native(e,pix,x,pos,pad,z)
        top=z.argmax(-1)
        pair=z.gather(1,e.tokix)
        probs=z.softmax(-1).gather(1,e.tokix)
        out[name]=dict(content=digest(vals),position=digest(pos),layout=digest(loc),k=len(vals),
                       pair=pair.tolist(),top=top.tolist(),raw=[e.tok.decode([i]) for i in top.tolist()],
                       mass=(probs*valid).sum(-1).tolist(),top_logit=z.amax(-1).tolist())
    assert len({out[a]["content"] for a in ARMS[1:]})==1
    assert len({out[a]["position"] for a in ARMS[1:]})==2
    return out,checks,digest(pix)


@torch.inference_mode()
def main():
    assets,panel_id=parents()[:2]
    rows=panel(panel_id,"pilot","0123")
    assert len(rows)==24
    config=read(assets)
    e=Native(config,prompts(rows[0]))
    token,=set(tuple(t) for t in e.tokens)
    assert len(set(token))==5
    start=time.monotonic()
    count=0
    sources=set()
    with (OUT/"mass.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            e.questions(prompts(r))
            assert all(tuple(t)==token for t in e.tokens)
            opts=[len(q["options"]) for q in r["questions"]]
            assert all(2<=k<=5 for k in opts)
            valid=torch.arange(5,device=e.dev)[None]<torch.tensor(opts,device=e.dev)[:,None]
            data=dict(id=r["id"],questions=[q["id"] for q in r["questions"]],image=r["sha256"],
                      normal=r["reference_sha256"],options=opts,text=e.text,prefix=e.prefix,
                      template=[sha(o["text"].encode()) for o in e.opts],audit={},pixels={},rgb={})
            for key,ref in (("query",False),("reference",True)):
                im=rgb(r,ref).resize((392,392),Image.Resampling.BICUBIC)
                data["rgb"][key]=sha(im.tobytes())
                data[key],data["audit"][key],data["pixels"][key]=examine(e,im,valid,r["source"] not in sources)
            sources.add(r["source"])
            count+=len(opts)
            print(json.dumps(data,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,count,len(sources),round(time.monotonic()-start,2),flush=True)
    save("summary.json",dict(model="LLaVA7",inputs=parents(),env=ENV,map=e.mapping,panel=panel_id,
        freeze=config["freeze"],arms=ARMS,prompt=PROMPT,tokens=token,side=336,n=len(rows),questions=count,
        sources=sorted(sources),audited_layers=32,peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
