"""OE00–01. Original checkpoint-width responses and controlled out-of-order contributions."""
from mqtqa.engine import ENV,Model,digest
import json
import sys
import time
import torch
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token
from common import OUT,expired,save,sha
from locofields.data import load_rgb
from otherfamily.assets import options
from scorecard import parents,read
from slotqa.design import ALL,CAP,WORDS,panel,questions,report,repair
from slotqa.measure import KEYS

ARMS=("q64","q144","q256","tail64","reverse64","mean64","repeat256")


def variants(z):
    f=z[256]
    return dict(q64=z[64],q144=z[144],q256=f,tail64=f[-64:],
                reverse64=z[64].flip(0),mean64=f.float().reshape(64,4,-1).mean(1).half(),
                repeat256=z[64].repeat_interleave(4,dim=0))


def plain(e,text):
    c=conv_templates["llava_v1"].copy()
    c.append_message(c.roles[0],text)
    c.append_message(c.roles[1],None)
    prompt=c.get_prompt()
    return dict(text=prompt,ids=tokenizer_image_token(prompt,e.tok))


def inputs(e,t,v):
    ids=torch.tensor([t["ids"]],device=e.device)
    text=e.lm.embed_tokens(ids[ids!=-200])
    if v is None:
        assert not (ids==-200).any()
        return ids,text[None]
    pos=t["ids"].index(-200)
    x=torch.cat((text[:pos],v,text[pos:]),0)
    return ids,x.unsqueeze(0)


def readout(e,x,key):
    # The next-token competition for digits is conditional on the documented space.
    z=e.lm(inputs_embeds=x,use_cache=True)
    scores=e.head(z.last_hidden_state[0,-1]).float()
    first=scores
    num=None
    path=[]
    for step in range(CAP):
        assert torch.isfinite(scores).all()
        word=int(scores.argmax())
        path.append(word)
        if word==2 or step+1==CAP:
            break
        z=e.lm(input_ids=x.new_tensor([[word]],dtype=torch.long),past_key_values=z.past_key_values,use_cache=True)
        scores=e.head(z.last_hidden_state[0,-1]).float()
        if key=="count" and step==0 and word==e.space:
            num=scores
    teacher=key=="count" and num is None
    if teacher:
        p=e.lm.embed_tokens(x.new_tensor([[e.space]],dtype=torch.long))
        num=e.head(e.lm(inputs_embeds=torch.cat((x,p),1),use_cache=False).last_hidden_state[0,-1]).float()
    # Keep the full WORDS order required by slotqa.measure, mask irrelevant alternatives.
    chosen=[]
    for w in WORDS:
        relevant=w in KEYS[key]
        chosen.append(float((num if key=="count" else first)[e.vocab[w]]) if relevant else None)
    return (dict(tokens=path,stop="eos" if path[-1]==2 else "cap",
                 raw=e.tok.decode(path[:-1] if path[-1]==2 else path,skip_special_tokens=False),
                 decoded=e.tok.decode(path,skip_special_tokens=True),
                 space=path[0]==e.space,teacher=teacher,scores=chosen,
                 peak=float(first.max()),first=int(first.argmax())),first)


def original(e,k,pixels,t,ids,x,ans,z):
    e.k=k
    m=e.model
    mask=torch.ones_like(ids)
    _,_,a,_,b,_=m.prepare_inputs_labels_for_multimodal(ids,None,mask,None,None,pixels)
    assert torch.equal(b,x) and a.all()
    direct=m(input_ids=ids,images=pixels,attention_mask=mask,use_cache=False).logits[0,-1].float()
    diff=float((direct-z).abs().max())
    y=m.generate(inputs=ids,images=pixels,attention_mask=mask,do_sample=False,max_new_tokens=CAP,
        pad_token_id=0,eos_token_id=2,use_cache=True)
    tokens=y[0].tolist()
    assert tokens==ans["tokens"] and diff<=.2,(tokens,ans,diff)
    return dict(k=k,length=x.size(1),position=t["ids"].index(-200),tokens=tokens,assembled=True,diff=diff)


def setup(e,h):
    ts={k:options(e.tok,dict(prompt=v,answers=KEYS[k])) for k,v in questions().items()}
    assert ts==h["opts"]
    words={}
    e.space,={z[0] for z in ts["count"]["suffix"]}
    for k,t in ts.items():
        for c,seq in zip(KEYS[k],t["suffix"],strict=True):
            assert len(seq)==(2 if k=="count" else 1)
            assert seq[-1]==words.setdefault(c,seq[-1])
    assert len(words)==len(set(words.values()))==len(WORDS)
    e.vocab=words
    return ts


def text_checks(e):
    blind={k:readout(e,inputs(e,plain(e,t),None)[1],k)[0] for k,t in questions().items()}
    records={}
    for state in ALL:
        records[state]={k:readout(e,inputs(e,plain(e,report(state)+repair(k=="reverse")),None)[1],k)[0]
                        for k in ("action","reverse")}
    save("blind.json",blind)
    save("records.json",records)


@torch.inference_mode()
def main():
    part,=sys.argv[1:]
    assert part in ("pilot","rest")
    ids=parents()
    receipt=read(ids[0])
    assert receipt["inputs"][1]==ids[1]
    rows=[r for r in panel(ids[1]) if (r["ticket"] in receipt["pilot"])==(part=="pilot")]
    assert len(rows)==(10 if part=="pilot" else 50)
    e=Model(ids[0])
    ts=setup(e,receipt)
    text_checks(e)
    duration=time.monotonic()
    tests=[]
    with (OUT/"read.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            expired()
            im=load_rgb(r)
            pixels,clip,z=e.image(im)
            variants_here=variants(z)
            diffs={k:dict(exact=torch.equal(z[k],z[256][:k]),max=float((z[k].float()-z[256][:k]).abs().max()),
                    mean=float((z[k].float()-z[256][:k]).abs().mean())) for k in (64,144)}
            for k in (64,144):
                if k==64 or not diffs[k]["exact"] or i==0:
                    variants_here["slice"+str(k)]=z[256][:k]
            arms={}
            for a,v in variants_here.items():
                assert v.shape[1]==4096
                output={}
                for key,t in ts.items():
                    ix,x=inputs(e,t,v)
                    ans,scores=readout(e,x,key)
                    output[key]=ans
                    if not i and a in ("q64","q144","q256") and key in ("upper","count","action"):
                        tests.append(dict(arm=a,key=key,**original(e,len(v),pixels,t,ix,x,ans,scores)))
                arms[a]=dict(k=len(v),hash=digest(v),answers=output)
            print(json.dumps(dict(**r,pixels=digest(pixels),clip=digest(clip),arms=arms,diffs=diffs),
                    allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(rows),diffs,round(time.monotonic()-duration,2),flush=True)
    save("summary.json",dict(inputs=ids,env=ENV,checks=tests,arms=ARMS,part=part,tokens=e.vocab,
        space=e.space,n=len(rows),words=WORDS,cap=CAP,audit=e.audit,questions=questions(),
        peak=[torch.cuda.max_memory_allocated(j) for j in range(2)]))


if __name__=="__main__":
    main()
