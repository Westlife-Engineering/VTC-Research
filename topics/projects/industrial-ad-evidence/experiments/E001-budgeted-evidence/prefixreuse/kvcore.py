"""B1 language prefill before or after a fork at the last vision row."""
import hashlib
import time
import torch
from transformers import DynamicCache
from engine import IMAGE_TOKEN,tensor_hash


def timed(f,*args):
    torch.cuda.synchronize()
    start=time.perf_counter_ns()
    result=f(*args)
    torch.cuda.synchronize()
    return result,(time.perf_counter_ns()-start)/1.e6


def fingerprint(layers):
    h=hashlib.sha256()
    for kv in layers:
        for state in kv:
            assert torch.isfinite(state).all()
            h.update(state.contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def footprint(layers):
    elements=bytes_logical=0
    storage={}
    shape=layers[0][0].shape
    for kv in layers:
        assert len(kv)==2
        for t in kv:
            assert t.shape==shape and t.dtype==torch.float16 and t.is_cuda
            elements+=t.numel()
            bytes_logical+=t.numel()*t.element_size()
            s=t.untyped_storage()
            storage[s.data_ptr()]=s.nbytes()
    return dict(layers=len(layers),shape=list(shape),elements=elements,
          storage_tensors=len(storage),logical=bytes_logical,storage=sum(storage.values()))


def leading(t,v,ix):
    length=t["prefix"]
    loc=torch.cat((torch.arange(length,device=v.device),length+ix))
    return dict(inputs_embeds=torch.cat((t["before"],v[None]),1),
                position_ids=t["pos"].index_select(2,loc),
                attention_mask=t["mask"].new_ones((1,len(loc))))


def prefill(e,t,v,ix):
    result=e.lm(**leading(t,v,ix),use_cache=True)
    return result.past_key_values.to_legacy_cache()


def suffix(t,k):
    cut=t["prefix"]+t["n"]
    return dict(inputs_embeds=t["after"],position_ids=t["pos"][:,:,cut:],
                attention_mask=t["mask"].new_ones((1,t["text"]+k)))


def confirm(e,stub,t,v,ix):
    pre=stub["prefix"]
    assert pre==t["prefix"] and t["n"]==stub["n"]==196
    assert int(t["ids"][0,pre-1])==151652 and int(t["ids"][0,pre+196])==151653
    assert (t["ids"][0,pre:pre+196]==IMAGE_TOKEN).all()
    assert torch.equal(t["ids"][:,:pre+196],stub["ids"][:,:pre+196])
    split=leading(stub,v,ix)
    tail=suffix(t,len(ix))
    whole=e.assemble(t,v,ix)
    for key,dim in (("inputs_embeds",1),("position_ids",2)):
        assert torch.equal(whole[key],torch.cat((split[key],tail[key]),dim))
    assert torch.equal(tail["attention_mask"],whole["attention_mask"])
    assert torch.equal(split["attention_mask"],whole["attention_mask"][:,:pre+len(ix)])
    assert torch.equal(whole["position_ids"][:,:,pre+len(ix):],t["pos"][:,:,pre+196:])
    return dict(total=t["text"]+len(ix),prefix=pre+len(ix),pre=pre,tail=t["text"]-pre,
        hash=tensor_hash(whole["position_ids"]),content=tensor_hash(whole["inputs_embeds"]))


def start(reader,t,v,ix,layers=None):
    e=reader.e
    if layers is None:
        feed=e.assemble(t,v,ix)
        feed["use_cache"]=True
    else:
        feed=suffix(t,len(ix))
        cache=DynamicCache.from_legacy_cache(layers)
        feed.update(past_key_values=cache,use_cache=True)
    out=e.lm(**feed)
    z=e.model.lm_head(out.last_hidden_state[:,-1]).float()
    return z,out.past_key_values,feed["attention_mask"],feed["position_ids"][:,:,-1:]


def complete(reader,first,cap=8):
    z,kv,mask,last=first
    assert z.shape[0]==1
    e=reader.e
    s=z[0,reader.letter].tolist()
    m=z.softmax(-1)[0,reader.letter].sum().item()
    raw=[]
    for i in range(cap):
        assert torch.isfinite(z).all()
        nxt=z.argmax(-1)
        token=int(nxt.item())
        raw.append(token)
        if token in reader.stops or i+1==cap:
            break
        mask=torch.cat((mask,mask.new_ones((1,1))),1)
        out=e.lm(input_ids=nxt[:,None],position_ids=last+i+1,attention_mask=mask,
                 past_key_values=kv,use_cache=True)
        kv=out.past_key_values
        z=e.model.lm_head(out.last_hidden_state[:,-1]).float()
    assert kv.get_seq_length()==mask.shape[1]
    return dict(tokens=raw,raw=e.tokenizer.decode(raw,skip_special_tokens=True),scores=s,mass=m,
                stop="eos" if raw[-1] in reader.stops else "cap")


def serial(reader,t,v,ix,layers):
    torch.cuda.reset_peak_memory_stats()
    floor=torch.cuda.memory_allocated()
    first,ms=timed(start,reader,t,v,ix,layers)
    z,cache,mask,last=first
    assert last.shape==(3,1,1) and last.min()==last.max()
    assert cache.get_seq_length()==mask.shape[1]==len(ix)+t["text"]
    out,tail=timed(complete,reader,first)
    peak=torch.cuda.max_memory_allocated()
    return out,z[0].detach().cpu(),dict(prefill_ms=ms,generate_ms=tail,ms=ms+tail,peak=peak,
                    extra=peak-floor,length=len(ix)+t["text"]+len(out["tokens"])-1)
