"""NC01. Build fixed text prefixes, then answer using only explicit cache tuples."""
import torch
from transformers import DynamicCache
from engine import IMAGE_TOKEN,tensor_hash
from multitask.vqa import template,turns,QUESTION
from prefixreuse.kvcore import leading,footprint,fingerprint


def preamble(e,t):
    assert t["prefix"]==76 and t["n"]==196
    x=t["before"]
    p=t["pos"][:,:,:76]
    assert torch.equal(p,torch.arange(76,device=x.device)[None,None].expand_as(p))
    assert int(t["ids"][0,75])==151652
    return e.lm(inputs_embeds=x,position_ids=p,attention_mask=t["mask"][:,:76],use_cache=True
        ).past_key_values.to_legacy_cache()


def build(e,t,v,ix,tokens):
    assert len(tokens)==16 and t["prefix"]==76 and t["n"]==196
    assert int(t["ids"][0,272])==151653
    assert t["ids"][0,76:272].eq(IMAGE_TOKEN).all()
    common=leading(t,v,ix)
    index=torch.tensor([151653,*tokens],device=v.device).view(1,-1)
    text=e.model.get_input_embeddings()(index)
    pos0=t["pos"][:,:,272:273]
    pos=pos0+torch.arange(17,device=v.device)[None,None]
    force=torch.cat((common["inputs_embeds"],text),1)
    loc=torch.cat((common["position_ids"],pos),2)
    assert force.shape==(1,76+len(ix)+17,e.width)
    assert pos0.min()==pos0.max() and not index.eq(IMAGE_TOKEN).any()
    mask=t["mask"].new_ones((1,force.shape[1]))
    states=e.lm(inputs_embeds=force,position_ids=loc,attention_mask=mask,use_cache=True).past_key_values
    return states.to_legacy_cache()


def strip(cache,n=16):
    return tuple(tuple(t[:,:,-n:].contiguous().clone() for t in kv) for kv in cache)


def append(pre,text):
    return tuple(tuple(torch.cat([x,y],dim=2) for x,y in zip(a,b,strict=True))
                 for a,b in zip(pre,text,strict=True))


def stack(states):
    width=states[0][0][0].shape[2]
    assert all(t.shape[2]==width and t.shape[0]==1 for cache in states for kv in cache for t in kv)
    return tuple(tuple(torch.cat(v,dim=0) for v in zip(*kv,strict=True)) for kv in zip(*states,strict=True))


def describe(cache):
    f=footprint(cache)
    assert f["storage"]==f["logical"]==36864*f["shape"][2]
    return dict(**f,digest=fingerprint(cache))


def drift(a,b):
    def measure(l,h):
        x=torch.cat([state.flatten() for kv in a[l:h] for state in kv]).float()
        y=torch.cat([state.flatten() for kv in b[l:h] for state in kv]).float()
        return (x.sub(y).norm()/x.norm()).item()
    return dict(first=measure(0,1),all=measure(0,36),late=measure(24,36))


def question(e,p,im,q,phrases,tokens):
    t=template(e,p,im,q["prompt"])
    # Empty-prefix and visual spans excluded. Only original prompt after vision_end remains.
    assert t["prefix"]==76 and t["n"]==196 and int(t["ids"][0,272])==151653
    ids=t["ids"][:,273:]
    assert not ids.eq(IMAGE_TOKEN).any() and not ids.eq(151653).any()
    pos=t["pos"][:,:,273:]+16
    assert torch.equal(pos,pos[:,:,:1]+torch.arange(ids.shape[1],device=ids.device)[None,None])
    assert pos.min()==t["pos"][0,0,272]+17
    assert torch.equal(pos[:1].expand_as(pos),pos)
    # Confirm full chat serialization for both fixed phrasings, including whitespace.
    for k,sentence in phrases.items():
        chat=turns(im,q["prompt"])
        assert chat[0]["content"][-2]["text"]==QUESTION
        chat[0]["content"][-2]["text"]=sentence+QUESTION
        text=e.processor.apply_chat_template(chat,tokenize=False,add_generation_prompt=True,add_vision_id=False)
        raw=e.tokenizer.encode(text,add_special_tokens=False)
        expected=t["ids"][0,:77].tolist()+[151653]+tokens[k]+ids[0].tolist()
        assert raw==expected
    return dict(ids=ids.clone(),pos=pos.clone())


def solve(reader,body,states,cap=8):
    # No image, prefix object, visual tensor or prior answer argument.
    e=reader.e
    count=len(states)
    ids=body["ids"].expand(count,-1)
    pos=body["pos"].expand(-1,count,-1)
    cache=DynamicCache.from_legacy_cache(stack(states))
    n=cache.get_seq_length()
    mask=ids.new_ones((count,n+ids.shape[-1]))
    out=e.lm(input_ids=ids,position_ids=pos,attention_mask=mask,past_key_values=cache,use_cache=True)
    assert out.past_key_values.get_seq_length()==mask.shape[-1]
    z=e.model.lm_head(out.last_hidden_state[:,-1]).float()
    first=z[:,reader.letter].tolist()
    digests=[tensor_hash(row) for row in z]
    mass=z.softmax(-1)[:,reader.letter].sum(-1).tolist()
    paths=[[] for _ in states]
    complete=set()
    for step in range(cap):
        assert torch.isfinite(z).all()
        next_id=z.argmax(-1)
        for j,id_ in enumerate(next_id.tolist()):
            if j not in complete:
                paths[j].append(id_)
                if id_ in reader.stops:
                    complete.add(j)
        if len(complete)==count or step+1==cap:
            break
        mask=torch.cat((mask,mask.new_ones((count,1))),1)
        out=e.lm(input_ids=next_id[:,None],position_ids=pos[:,:,-1:]+step+1,
              attention_mask=mask,past_key_values=out.past_key_values,use_cache=True)
        z=e.model.lm_head(out.last_hidden_state[:,-1]).float()
    return [dict(digest=digests[j],answer=dict(tokens=path,raw=e.tokenizer.decode(path,skip_special_tokens=True),
             scores=first[j],mass=mass[j],stop="eos" if j in complete else "cap")) for j,path in enumerate(paths)]
