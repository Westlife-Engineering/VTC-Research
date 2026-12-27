"""MF. Independent question prefill and short greedy generation with fixed three-axis text coordinates."""
import re
import string

import torch

from common import sha
from engine import IMAGE_TOKEN, tensor_hash

INSTRUCTION = (
    "\nYou are an industrial inspector who checks products by images. "
    "You should judge whether there is a defect in the query image and answer the questions about it."
    "\nAnswer with the option's letter from the given choices directly.\n"
)
ANSWER = "Answer with the option's letter from the given choices directly! "
REFERENCE = ("Following is/are 1 image of normal sample, which can be used as a template "
             "to compare the image being queried.")
QUERY = "Following is the query image: "
QUESTION = "Following is the question list: "
ABC = "ABCDE"


def turns(image, prompt, normal=None):
    def text(value):
        return {"type":"text","text":value}
    def img(value):
        return {"type":"image","image":value}
    content = [text(INSTRUCTION),text(ANSWER)]
    if normal is not None:
        content.extend([text(REFERENCE),img(normal)])
    content.extend([text(QUERY),img(image),text(QUESTION),text(prompt)])
    return [dict(role="user",content=content)]


def parse(response, n):
    letters = re.findall(r"\b([A-E])\b",response)
    return letters[-1] if letters and letters[-1] in string.ascii_uppercase[:n] else None


def template(e,p,image,prompt,smoke=False):
    text = e.processor.apply_chat_template(turns(image,prompt),tokenize=False,
                                            add_generation_prompt=True,add_vision_id=False)
    raw = e.tokenizer.encode(text,add_special_tokens=False)
    assert raw.count(IMAGE_TOKEN)==1
    pre = raw.index(IMAGE_TOKEN)
    n = p["n"]
    expanded = raw[:pre]+[IMAGE_TOKEN]*n+raw[pre+1:]
    ids = torch.tensor([expanded],device=e.device)
    mask = torch.ones_like(ids)
    if smoke:
        batch = e.processor(text=[text],images=[image],return_tensors="pt")
        assert expanded==batch["input_ids"][0].tolist() and batch["attention_mask"].all()
        assert torch.equal(batch["image_grid_thw"].to(e.device),p["grid"])
        assert torch.equal(batch["pixel_values"].to(e.device,torch.half),p["pixels"])
    for a in ABC:
        token, = e.tokenizer.encode(a,add_special_tokens=False)
        assert raw+[token]==e.tokenizer.encode(text+a,add_special_tokens=False)
    pos = e.model.get_rope_index(ids,p["grid"],attention_mask=mask)[0]
    emb = e.model.get_input_embeddings()(ids)
    return dict(ids=ids,mask=mask,pos=pos,text=len(raw)-1,n=n,prefix=pre,before=emb[:,:pre].clone(),
                after=emb[:,pre+n:].clone(),template=sha(text.encode()))


class Answer:
    def __init__(self,e):
        self.e = e
        self.checks = []
        self.calls = 0
        self.stops = set(e.model.generation_config.eos_token_id)
        assert self.stops=={151643,151645}
        self.ids = [e.tokenizer.encode(a,add_special_tokens=False)[0] for a in ABC]
        self.head = e.model.lm_head.weight.device
        self.letter = torch.tensor(self.ids,device=self.head)

    def check(self,p,ts,v,ix,name,x,pos,mask,z,idx):
        e = self.e
        for i in idx:
            u = v if v.ndim==2 else v[i]
            ids = ix if ix.ndim==1 else ix[i]
            t = ts[i]
            select = torch.cat([torch.arange(t["prefix"],device=e.device),t["prefix"]+ids,
                                torch.arange(t["prefix"]+t["n"],t["ids"].shape[1],device=e.device)])
            n = len(select)
            assert n==len(ids)+t["text"] and mask[i,:n].all() and not mask[i,n:].any()
            assert torch.equal(pos[:,i,:n],t["pos"][:,0,select])
            assert torch.equal(x[i,t["prefix"]:t["prefix"]+len(ids)],u)
            data = e.assemble(t,u,ids)
            fresh = e.model(**data).logits[0,-1].float()
            if name=="full":
                direct = e.model(input_ids=t["ids"],attention_mask=t["mask"],pixel_values=p["pixels"],
                                 image_grid_thw=p["grid"],use_cache=False).logits[0,-1].float()
                assert torch.equal(fresh,direct)
            err = (fresh.to(self.head)-z[i]).abs()
            self.checks.append(dict(name=name,index=i,native=name=="full",b1=tensor_hash(fresh),
                                    pair=float(err[self.letter].max()),diff=float(err.max()),
                                    top_match=bool(fresh.argmax().item()==z[i].argmax().item()),
                                    pos=tensor_hash(pos[:,i,:n]),template=t["template"],length=n))

    def run(self,p,ts,v,ix,name,check=(),cap=8):
        e = self.e
        b = len(ts)
        k = ix.shape[-1]
        assert v.shape in ((k,e.width),(b,k,e.width)) and ix.shape in ((k,),(b,k))
        size = k+max(t["text"] for t in ts)
        x = v.new_zeros((b,size,e.width))
        pos = torch.zeros((3,b,size),device=e.device,dtype=torch.long)
        mask = torch.zeros((b,size),device=e.device,dtype=torch.long)
        for i,t in enumerate(ts):
            u = v if v.ndim==2 else v[i]
            ids = ix if ix.ndim==1 else ix[i]
            if k==0:
                data = dict(inputs_embeds=t["bare"],position_ids=t["pos"],attention_mask=t["mask"])
            else:
                data = e.assemble(t,u,ids)
            m = k+t["text"]
            x[i,:m] = data["inputs_embeds"][0]
            pos[:,i,:m] = data["position_ids"][:,0]
            mask[i,:m] = 1
        seq = torch.arange(b,device=e.device)
        end = mask.sum(-1)-1
        last = pos[:,seq,end]
        assert torch.equal(last,last[:1].expand_as(last))
        out = e.lm(inputs_embeds=x,position_ids=pos,attention_mask=mask,use_cache=True)
        y = out.last_hidden_state
        z = e.model.lm_head(y[seq.to(y.device),end.to(y.device)].to(self.head)).float()
        if check:
            self.check(p,ts,v,ix,name,x,pos,mask,z,check)
        self.calls += 1
        first = z[:,self.letter].tolist()
        mass = z.softmax(-1)[:,self.letter].sum(-1).tolist()
        paths = [[] for _ in range(b)]
        complete = set()
        for step in range(cap):
            assert torch.isfinite(z).all()
            nxt = z.argmax(-1)
            for i,a in enumerate(nxt.tolist()):
                if i not in complete:
                    paths[i].append(a)
                    if a in self.stops:
                        complete.add(i)
            if len(complete)==b or step+1==cap:
                break
            mask = torch.cat([mask,mask.new_ones((b,1))],1)
            out = e.lm(input_ids=nxt.to(e.device)[:,None],position_ids=last[:,:,None]+step+1,
                       attention_mask=mask,past_key_values=out.past_key_values,use_cache=True)
            z = e.model.lm_head(out.last_hidden_state[:,-1].to(self.head)).float()
        return [dict(tokens=u,raw=e.tokenizer.decode(u,skip_special_tokens=True),scores=first[i],
                     mass=mass[i],stop="eos" if i in complete else "cap") for i,u in enumerate(paths)]
