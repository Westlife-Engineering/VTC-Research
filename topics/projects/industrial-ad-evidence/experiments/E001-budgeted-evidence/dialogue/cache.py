"""OB01. Give the two dialogue turns independent access to the visual KV."""
import torch
from transformers import DynamicCache

from engine import tensor_hash,IMAGE_TOKEN
from prefixreuse.kvcore import prefill
from common import sha


def template(e,t,prompt,record,questions,verify=False):
    """Keep the entire first user turn, including its assistant response and turn delimiter."""
    a = dict(role="user",content=[dict(type="image",image=None),dict(type="text",text=prompt)])
    b = dict(role="assistant",content=[dict(type="text",text=record)])
    history = [a,b]
    def render(turns,g):
        return e.processor.apply_chat_template(turns,tokenize=False,add_generation_prompt=g)
    def encode(x):
        return e.tokenizer.encode(x,add_special_tokens=False)
    start = render([a],True)
    before = render(history,False)
    assert before==start+record+"<|im_end|>\n" and sha(start.encode())==t["template"]
    ids = encode(before)
    pre = t["prefix"]
    n = t["n"]
    assert ids[pre]==IMAGE_TOKEN and n==196 and ids.count(IMAGE_TOKEN)==1
    head = ids[:pre]+[IMAGE_TOKEN]*n+ids[pre+1:]
    assert head[:t["ids"].shape[1]]==t["ids"][0].tolist()
    assert ids[-2:]==[151645,198]
    text = torch.as_tensor([ids[pre+1:]],device=e.device)
    assert int(text[0,0])==151653
    origin = int(t["pos"][0,0,pre+n])
    pos = torch.arange(origin,origin+text.shape[-1],device=e.device)[None,None].expand(3,1,-1)
    assert torch.equal(pos[:,:,:t["text"]-pre],t["pos"][:,:,pre+n:])
    follow = []
    hashes = []
    for q in questions:
        tpl = render(history+[dict(role="user",content=[dict(type="text",text=q)])],True)
        whole = encode(tpl)
        assert tpl.startswith(before) and ids==whole[:len(ids)]
        rest = whole[len(ids):]
        assert rest[0]==151644 and len(rest)>5
        for word in ("Yes","No"):
            assert whole+encode(word)==encode(tpl+word)
        if verify:
            full = torch.as_tensor([head+rest],device=e.device)
            positions = e.model.get_rope_index(full,t["grid"],attention_mask=torch.ones_like(full))[0]
            assert torch.equal(positions[:,:,:t["ids"].shape[1]],t["pos"])
            assert torch.equal(positions[:,:,pre+n:len(head)],pos)
            assert torch.equal(positions[:,:,len(head):],
                 torch.arange(origin+text.shape[1],origin+text.shape[1]+len(rest),device=e.device)[None,None].expand(3,1,-1))
        follow.append(rest)
        hashes.append(sha(tpl.encode()))
    return dict(ids=text,pos=pos,start=origin+text.shape[1],tail=follow,chat=hashes,history=sha(before.encode()))


def feed(e,states,ids,pos):
    front = 0 if states is None else states[0][0].shape[2]
    passed = None if states is None else DynamicCache.from_legacy_cache(states)
    out = e.lm(input_ids=ids,attention_mask=ids.new_ones((1,front+ids.shape[-1])),position_ids=pos,
               past_key_values=passed,use_cache=True)
    val = out.past_key_values.to_legacy_cache()
    assert val[0][0].shape[2]==front+ids.shape[-1]
    return val


def contexts(e,t,v,ix):
    pre = t["prefix"]
    direct = prefill(e,t,v,ix)
    empty = feed(e,None,t["ids"][:,:pre],t["pos"][:,:,:pre])
    return direct,empty


def splice(a,b,take,discard):
    """Take leading rows from a and written-text KV from b. Copy into independent storage."""
    assert len(a)==len(b)
    def joint(x,y):
        assert take<=x.shape[2] and 0<discard<y.shape[2]
        z = torch.cat([x[:,:,:take],y[:,:,discard:]],dim=2)
        assert z.shape[2]==take+y.shape[2]-discard
        assert z.untyped_storage().nbytes()==z.numel()*z.element_size()
        return z
    return tuple(tuple(joint(x,y) for x,y in zip(s,t,strict=True)) for s,t in zip(a,b,strict=True))


def write(e,ctx,chat):
    full,none = ctx
    a = feed(e,full,chat["ids"],chat["pos"])
    b = feed(e,none,chat["ids"],chat["pos"])
    front = full[0][0].shape[2]
    pre = none[0][0].shape[2]
    # For eviction preserve exactly the prefix from the visual run.
    # For a text-only transcript followed by late access insert the original visual prefix.
    return dict(live=a,evict=splice(a,a,pre,front),late=splice(full,b,front,pre),blind=b)


def cost(state):
    actual = 0
    total = 0
    for layer in state:
        for z in layer:
            total += z.numel()*z.element_size()
            actual += z.untyped_storage().nbytes()
    return dict(rows=state[0][0].shape[2],logical_bytes=total,storage_bytes=actual)


def decode(rd,chat,state,cap=10):
    e = rd.e
    device = e.device
    seq = chat["tail"]
    lens = [len(s) for s in seq]
    b,m = len(seq),max(lens)
    prefix = state[0][0].shape[2]
    ids = torch.zeros((b,m),device=device,dtype=torch.long)
    pos = torch.zeros((3,b,m),device=device,dtype=torch.long)
    pad = ids.new_ones((b,prefix+m))
    for j,row in enumerate(seq):
        ids[j,:len(row)] = torch.as_tensor(row,device=device)
        pos[:,j,:len(row)] = torch.arange(chat["start"],chat["start"]+len(row),device=device)
        pad[j,prefix+len(row):] = 0
    idx = torch.arange(b,device=device)
    end = torch.as_tensor(lens,device=device)-1
    last = pos[:,idx,end].unsqueeze(-1)
    past = DynamicCache.from_legacy_cache(tuple(tuple(z.expand(b,-1,-1,-1) for z in kv) for kv in state))
    out = e.lm(input_ids=ids,position_ids=pos,attention_mask=pad,past_key_values=past,use_cache=True)
    y = out.last_hidden_state
    z = e.model.lm_head(y[idx.to(y.device),end.to(y.device)].to(rd.head)).float()
    first = z[:,rd.letter].tolist()
    seqs = [[] for _ in range(b)]
    done = set()
    for step in range(cap):
        assert torch.isfinite(z).all() and out.past_key_values.get_seq_length()==pad.shape[1]
        nxt = z.argmax(-1)
        for j,u in enumerate(nxt.tolist()):
            if j not in done:
                seqs[j].append(u)
                if u in rd.stops:
                    done.add(j)
        if len(done)==b or step+1==cap:
            break
        pad = torch.cat([pad,pad.new_ones((b,1))],dim=1)
        out = e.lm(input_ids=nxt.to(device)[:,None],position_ids=last+step+1,attention_mask=pad,
                   past_key_values=out.past_key_values,use_cache=True)
        z = e.model.lm_head(out.last_hidden_state[:,-1].to(rd.head)).float()
    return [dict(tokens=v,raw=e.tokenizer.decode(v,skip_special_tokens=True),scores=s,
              stop="eos" if v[-1] in rd.stops else "cap") for v,s in zip(seqs,first,strict=True)]


def unsplit(e,rd,t,v,ix,chat,observed):
    """First-token replay in one causal sequence, with an explicit two-phase mask."""
    pre = t["prefix"]
    k = len(ix)
    head = torch.cat([t["before"],v[None],e.model.get_input_embeddings()(chat["ids"])],1)
    prefix = head.shape[1]
    tail = torch.as_tensor([chat["tail"][0]],device=e.device)
    x = torch.cat([head,e.model.get_input_embeddings()(tail)],1)
    m = x.shape[1]
    pos = torch.cat([t["pos"][:,:,:pre],t["pos"][:,:,pre+ix],chat["pos"],
        torch.arange(chat["start"],chat["start"]+tail.shape[-1],device=e.device)[None,None].expand(3,1,-1)],2)
    checks = []
    for arm,ans in observed.items():
        allow = torch.ones((m,m),dtype=torch.bool,device=e.device).tril()
        if arm in ("late","blind"):
            allow[pre+k:prefix,pre:pre+k] = False
        if arm in ("evict","blind"):
            allow[prefix:,pre:pre+k] = False
        mask = x.new_zeros((1,1,m,m)).masked_fill(~allow,torch.finfo(x.dtype).min)
        y = e.lm(inputs_embeds=x,position_ids=pos,attention_mask=mask,use_cache=False).last_hidden_state
        z = e.model.lm_head(y[:,-1].to(rd.head)).float()[0]
        assert torch.isfinite(z).all()
        err = (z[rd.letter]-z.new_tensor(ans[0]["scores"])).abs()
        checks.append(dict(arm=arm,k=k,top=int(z.argmax().item()==ans[0]["tokens"][0]),
            error=err.max().item(),first=tensor_hash(z),pos=tensor_hash(pos)))
    return checks
