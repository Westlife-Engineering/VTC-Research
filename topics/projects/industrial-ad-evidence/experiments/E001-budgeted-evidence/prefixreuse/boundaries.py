"""MI02. Cross the source of retained visual and trailing text KV rows."""
import torch
from transformers import DynamicCache
from prefixreuse.kvcore import leading,suffix,complete,timed


def tail_count(t,kind):
    assert kind in ("A","B","C")
    n=t["after"].shape[1]
    assert n>2
    return dict(A=0,B=1,C=n-1)[kind]


def bind(t,v,ix,l):
    data=leading(t,v,ix)
    if l:
        s=suffix(t,len(ix))
        end=data["attention_mask"].shape[1]+l
        data["inputs_embeds"]=torch.cat([data["inputs_embeds"],s["inputs_embeds"][:,:l]],1)
        data["position_ids"]=torch.cat([data["position_ids"],s["position_ids"][:,:,:l]],2)
        data["attention_mask"]=s["attention_mask"][:,:end]
    return data


def create(e,t,v,ix,l):
    return e.lm(**bind(t,v,ix,l),use_cache=True).past_key_values.to_legacy_cache()


def take(layers,pre,ix,l):
    end=layers[0][0].shape[2]
    ids=torch.cat((torch.arange(pre,device=ix.device),pre+ix,torch.arange(end-l,end,device=ix.device)))
    return tuple(tuple(t.index_select(-2,ids) for t in kv) for kv in layers)


def hybrid(visual,text,l):
    assert l>0
    return tuple(tuple(torch.cat((x[:,:,:-l],y[:,:,-l:]),-2)
                       for x,y in zip(left,right,strict=True))
                 for left,right in zip(visual,text,strict=True))


def first(reader,t,ix,l,layers):
    s=suffix(t,len(ix))
    body=s["inputs_embeds"][:,l:]
    pos=s["position_ids"][:,:,l:]
    mask=s["attention_mask"]
    cache=DynamicCache.from_legacy_cache(layers)
    assert body.shape[1]>=1 and mask.shape[1]==body.shape[1]+cache.get_seq_length()
    e=reader.e
    out=e.lm(inputs_embeds=body,position_ids=pos,attention_mask=mask,use_cache=True,past_key_values=cache)
    z=e.model.lm_head(out.last_hidden_state[:,-1]).float()
    return z,out.past_key_values,mask,pos[:,:,-1:]


def run_one(reader,t,ix,l,layers):
    pending,lead=timed(first,reader,t,ix,l,layers)
    answer,gen=timed(complete,reader,pending)
    return answer,pending[0][0].cpu(),dict(prefill=lead,generate=gen,total=lead+gen)
