"""PK01. Cross frozen report and replay width. Encode each distinct RGB once per image."""
import json
from PIL import Image

import torch

from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,parent_file,read_jsonl,save,sha
from engine import tensor_hash
from fruitqa.read import setup
from multitask.panel import rgb
from multitask.precision import recover
from phrasebox.generate import ARMS,PROMPT
from phrasebox.rules import EDGE,GENERIC,SIDE,WIDTH,paste,tokenize
from scorecard import parents,read


def score(e,rd,seqs,prefix,tails,reverse=False,swap=False):
    # The two completions share the actual prefix through the opening quote.
    # Fillers are strictly causal successors of every scored token.
    device = e.device
    b = 2*len(seqs)
    cut = seqs[0]["inputs_embeds"].shape[1]+len(prefix)
    width = max(map(len,tails))
    fill = 151643 if swap else 151645
    tokens = [prefix+tail+[fill]*(width-len(tail)) for tail in tails]
    ids = torch.tensor(tokens,device=device)
    emb = e.model.get_input_embeddings()(ids)
    inputs = torch.stack([torch.cat([seq["inputs_embeds"][0],v]) for seq in seqs for v in emb])
    pos = seqs[0]["position_ids"]
    assert all(torch.equal(pos,seq["position_ids"]) for seq in seqs)
    post = pos[:,:,-1:]+torch.arange(1,ids.shape[1]+1,device=device)[None,None]
    positions = torch.cat([pos,post],-1).expand(-1,b,-1)
    mask = torch.ones(inputs.shape[:2],device=device,dtype=torch.long)
    result = e.lm(inputs_embeds=inputs.flip(0) if reverse else inputs,position_ids=positions,
                  attention_mask=mask,use_cache=False)
    hs = result.last_hidden_state[:,cut-1:cut+width-1].to(rd.head).contiguous()
    logits = e.model.lm_head(hs.flip(0) if reverse else hs).float()
    assert torch.isfinite(logits).all() and torch.equal(logits[::2,0],logits[1::2,0])
    labels = ids[:,len(prefix):].to(rd.head).repeat(len(seqs),1)
    lp = logits.log_softmax(-1).gather(-1,labels[:,:,None])[:,:,0].tolist()
    pred = logits.argmax(-1).tolist()
    return [dict(original=lp[j][:len(tails[0])],generic=lp[j+1][:len(tails[1])],
                 pred=pred[j][:len(tails[0])]) for j in range(0,b,2)]


def alternatives(im,normal,item,other):
    yield "base",im
    yield "normal",normal
    for k,rect in item["windows"].items():
        yield k,paste(im,normal,rect)
        if k in ("own","truth"):
            yield k+"_ring",paste(im,normal,rect,True)
    if other:
        yield "alternate",paste(im,normal,other["windows"]["own"])


def rewrite(e,rd,p,t,vs,ix,prefix):
    # Only the JSON structure is forced, then greedily regenerate the label.
    tokens = torch.tensor([prefix],device=e.device)
    after = torch.cat([t["after"],e.model.get_input_embeddings()(tokens)],1)
    post = t["pos"][:,:,-1:]+torch.arange(1,len(prefix)+1,device=e.device)[None,None]
    tp = dict(t,text=t["text"]+len(prefix),pos=torch.cat([t["pos"],post],2),after=after)
    ans = rd.run(p,[tp]*len(vs),torch.stack(vs),ix,"rewrite",(),16)
    return [dict(text=x["raw"].split('"')[0],closed='"' in x["raw"],tokens=x["tokens"]) for x in ans]


@torch.inference_mode()
def main():
    ids = parents()
    frozen = parent_file(ids[0],"locked.jsonl")
    assert sha(frozen.read_bytes())==read(ids[0])["sha256"]
    rows = read_jsonl(frozen)
    e,rd = setup("7B",ids,("A","B"))
    fixed = []
    count = encodes = 0
    checks = []
    path = OUT/"responses.jsonl"
    with path.open("x") as f:
        for j,r in enumerate(rows):
            expired()
            im,normal = [rgb(r,ref).resize((SIDE,SIDE),Image.Resampling.BICUBIC) for ref in (False,True)]
            cache = {}
            rec = dict(ticket=r["ticket"],reports={},edits={})
            for src,item in r["arms"].items():
                other = r["arms"].get("mean" if src=="full" else "full")
                prefix,tails = tokenize(e.tokenizer,item)
                assert e.tokenizer.decode(prefix)==item["prefix"]
                buf = dict(prefix=prefix,tails=tails,keys={},scores={})
                for k,image in alternatives(im,normal,item,other):
                    h = sha(image.tobytes())
                    buf["keys"][k] = h
                    if h in cache:
                        continue
                    p = e.prepare(image,SIDE,taps=(16,))
                    repair = recover(e,p)
                    if repair:
                        fixed.append(dict(i=j,hash=h,values=repair))
                    cache[h] = p["visual"]
                    rec["edits"][h] = tensor_hash(p["visual"])
                    if k=="base":
                        base = p
                        t = make(e,base,PROMPT,True,im)
                        assert t["template"]==r["template"]
                assert len(buf["keys"]) in (8,9)
                for arm in ARMS:
                    vs = []
                    for h in buf["keys"].values():
                        v,ix = representation(cache[h],arm)
                        vs.append(v)
                    assert tensor_hash(vs[0])==r["content"][arm]
                    seqs = [e.assemble(t,v,ix) for v in vs]
                    out = []
                    for start in range(0,len(seqs),3):
                        part = seqs[start:start+3]
                        ss = score(e,rd,part,prefix,tails)
                        if not j:
                            for mode in ("reverse","filler"):
                                alt = score(e,rd,part,prefix,tails,mode=="reverse",mode=="filler")
                                diff = max(abs(x-y) for left,right in zip(ss,alt,strict=True)
                                    for key in ("original","generic") for x,y in zip(left[key],right[key],strict=True))
                                check = dict(mode=mode,arm=arm,src=src,start=start,diff=diff,
                                    changes=sum(left["pred"]!=right["pred"] for left,right in zip(ss,alt,strict=True)))
                                checks.append(check)
                                print(check)
                                assert diff<0.05
                        out.extend(ss)
                    if arm==src:
                        for s,w in zip(out,rewrite(e,rd,base,t,vs,ix,prefix),strict=True):
                            s.update(rewrite=w)
                    buf["scores"][arm] = dict(zip(buf["keys"],out,strict=True))
                    count += len(out)
                rec["reports"][src] = buf
            encodes += len(cache)
            print(json.dumps(rec,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(j+1,len(cache),encodes,count)
    save("summary.json",dict(inputs=ids,sha256=sha(path.read_bytes()),n=len(rows),count=count,
        checks=checks,repairs=fixed,encodes=encodes,rewrite=rd.calls,generic=GENERIC,width=WIDTH,
        edge=EDGE,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
