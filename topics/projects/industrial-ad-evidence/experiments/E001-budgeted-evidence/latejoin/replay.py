"""PS01. One common question cache can serve two photographs without a common answer."""
import json
import os
import sys
import time

# Load each model only from its native, frozen environment.
LL = (sys.argv[1] if __name__=="__main__" else os.environ.get("IED_LATEJOIN_FAMILY"))=="LLaVA7"
if LL:
    from llavadepth.replay import ABC,ENV,Native,PROMPT,digest,record
else:
    from contrast.language import Sharded
    from engine import tensor_hash
    from attentionqa.mass import representation
    from multitask.precision import recover
    from multitask.vqa import template,Answer
    from prefixreuse.kvcore import prefill,fingerprint
    from transformers import DynamicCache

import torch
from PIL import Image
from common import OUT,expired,parent_file,read_jsonl,save,sha
from identical.freeze import restore
from latejoin.core import WINDOWS,indices,mask,join,upto,distance
from latejoin.markers import KEYS,RETEST,pick,signature
from multitask.panel import rgb
from scorecard import parents,read


class Append:
    """Native LlamaSdpaAttention accepts a cache with an update method."""
    def __init__(self,i,layer):
        self.i,self.layer,self.written = i,layer,None

    def update(self,k,v,layer_idx,kwargs):
        assert layer_idx==self.i and self.written is None
        self.written = (k,v)
        return tuple(torch.cat((x.to(y.device),y),dim=2) for x,y in zip(self.layer,self.written,strict=True))


def ll_forward(e,x,pos,cache,m,keep):
    y = x
    out = []
    assert len(e.lm.layers)==len(cache)==32
    for i,(layer,t) in enumerate(zip(e.lm.layers,cache,strict=True)):
        unit = Append(i,t)
        assert type(layer.self_attn).__name__=="LlamaSdpaAttention"
        dev = layer.input_layernorm.weight.device
        y = layer(y.to(dev),position_ids=pos.to(dev),attention_mask=m.to(dev),
                  past_key_value=unit,use_cache=False)[0]
        assert unit.written is not None
        if keep:
            out.append(unit.written)
    y = e.lm.norm(y.to(e.dev))
    z = e.model.lm_head(y[:,-1]).float()
    return record(e,z),tuple(out)


def q_forward(e,rd,x,pos,cache,m,keep):
    state = DynamicCache.from_legacy_cache(cache)
    pre = state.get_seq_length()
    assert m.shape[-1]==pre+x.shape[1]
    result = e.lm(inputs_embeds=x,position_ids=pos,attention_mask=m,
                  past_key_values=state,use_cache=True)
    out = result.past_key_values
    assert out.get_seq_length()==m.shape[-1]
    z = e.model.lm_head(result.last_hidden_state[:,-1].to(rd.head)).float()
    assert torch.isfinite(z).all()
    record = dict(top=z.argmax(-1).tolist(),scores=z[:,rd.letter].tolist(),
                  mass=z.softmax(-1)[:,rd.letter[:4]].sum(-1).tolist())
    cache = tuple(tuple(a[:,:,pre:].clone() for a in layer) for layer in out.to_legacy_cache()) if keep else ()
    return record,cache


def make(e,rd,im,d,old,audit):
    if LL:
        pix,v = e.visual(im)
        pre,w = e.prefix,576
        assert digest(pix)==old["pixels"] and digest(v)==old["visual"] and sha(im.tobytes())==old["rgb"]
        assert e.text[0]==e.text[1]
        ix = torch.arange(w,device=e.dev)
        small = v.float().reshape(12,2,12,2,-1).mean((1,3)).reshape(144,-1).half()
        banks = {}
        for key,z,ids in [("F",v,ix),("M",small,ix.view(24,24)[::2,::2].reshape(-1))]:
            x,pos,pad = e.feed(z,ids,False)
            cut = pre+len(z)
            assert pad.all() and torch.equal(x[0,:cut],x[1,:cut])
            if key=="F":
                assert digest(pos)==old["position"]
                tail,where = x[:,cut:].clone(),pos[:,cut:].clone()
            else:
                assert torch.equal(x[:,cut:],tail) and torch.equal(pos[:,cut:],where)
            banks[key] = e.lm(inputs_embeds=x[:1,:cut],position_ids=pos[:1,:cut],use_cache=True).past_key_values
    else:
        p = e.prepare(im,392,taps=(16,))
        recover(e,p)
        ts = [template(e,p,im,v["prompt"],audit) for v in d["views"]]
        assert tensor_hash(p["visual"])==old["visual"] and [t["template"] for t in ts]==old["template"]
        pre, = {t["prefix"] for t in ts}
        w = 196
        tail = torch.cat([t["after"] for t in ts],0)
        where = torch.cat([t["pos"][:,:,pre+w:] for t in ts],1)
        banks = {k:prefill(e,ts[0],*representation(p["visual"],a)) for k,a in (("F","full"),("M","mean"))}
        assert fingerprint(banks["F"])==old["origin"]
    assert where.shape[-1]==tail.shape[1]
    tokens = ([v["ids"][pre+1:] for v in e.opts] if LL
              else [t["ids"][0,pre+w:].tolist() for t in ts])
    return pre,w,tail,where,banks,tokens


def infer(e,rd,pre,w,tail,pos,banks,owner,old,audit):
    n = tail.shape[1]
    primary = not owner
    arms,proof = {},{}
    if primary:
        owner.update(tail=tail.clone(),pos=pos.clone())
    else:
        assert torch.equal(owner["tail"],tail) and torch.equal(owner["pos"],pos)
    def run(cache,start,k,visible,keep=False):
        x,p = tail[:,start:],pos[...,start:]
        front = cache[0][0].shape[2]
        assert front==pre+k+start
        m = mask(x,pre,k,front,n-start,visible)
        if LL:
            return ll_forward(e,x,p,cache,m,keep)
        return q_forward(e,rd,x,p,cache,m.expand(2,-1,-1,-1),keep)
    if primary:
        pure = upto(banks["F"],pre)
        no_photo,text = run(pure,0,0,(),True)
        assert all(t.shape[2]==n for layer in text for t in layer)
        owner.update(template=tuple(tuple(t[:1].clone() for t in kv) for kv in pure),none=no_photo,blind=text)
    for key in ("F","M"):
        if audit or not primary:
            # Prefix before the first visual token cannot use the photograph.
            for kv,ref in zip(banks[key],owner["template"],strict=True):
                if key=="F":
                    assert all(torch.equal(y,x[:,:,:pre].to(y.device)) for x,y in zip(kv,ref,strict=True))
    for a in WINDOWS:
        chosen = indices(n,a)
        width = "M" if a=="mean" or a[0]=="M" else "F"
        k = w if width=="F" else w//4
        if a=="none":
            arms[a] = owner["none"]
            proof["none"] = distance(arms[a],old["arms"][a])
            continue
        start = 0 if a in ("early","spread") else chosen[0]
        seen = tuple(i-start for i in chosen)
        state = join(banks[width],owner["blind"],start)
        arms[a],_ = run(state,start,k,seen)
        if a in ("full","mean"):
            proof[a] = distance(arms[a],old["arms"][a])
            assert proof[a]["max_error"]<.5
        if audit and start:
            explicit,_ = run(join(banks[width],owner["blind"],0),0,k,chosen)
            proof["mask."+a] = distance(arms[a],explicit)
            assert proof["mask."+a]["max_error"]<.5
    return arms,proof


def by_role(e,rd,pre,w,tail,pos,banks,slots,old,keys=KEYS):
    n = tail.shape[1]
    arms,checks = {},{}
    for a in keys:
        k = w//4 if a in ("mean","mean_options","mean_lex") else w
        states = banks["F" if k==w else "M"]
        state = tuple(tuple(x.expand(2,-1,-1,-1) for x in kv) for kv in states)
        masks = [mask(tail,pre,k,pre+k,n,pick(c,a)) for c in slots]
        m = torch.cat(masks,dim=0)
        if LL:
            arms[a],_ = ll_forward(e,tail,pos,state,m,False)
        else:
            arms[a],_ = q_forward(e,rd,tail,pos,state,m,False)
        if a in old["arms"]:
            checks[a] = distance(arms[a],old["arms"][a])
            assert checks[a]["max_error"]<.5
    return arms,checks


@torch.inference_mode()
def main():
    model = sys.argv[1]
    rest = len(sys.argv)==3 and sys.argv[2]=="rest"
    moved = len(sys.argv)==3 and sys.argv[2]=="move"
    relay = moved or len(sys.argv)==3 and sys.argv[2]=="relay"
    if moved:
        from latejoin.rebind import KEYS as receiver_keys,rebind
    elif relay:
        from latejoin.bridge import KEYS as receiver_keys,cross
    marked = rest or relay or len(sys.argv)==3 and sys.argv[2]=="boundaries"
    keys = RETEST if rest else KEYS
    assert marked or len(sys.argv)==2
    ids = parents()
    frozen,base,assets,tests = ids[:4]
    assert model==("LLaVA7" if LL else "7B") and read(tests)["passed"]==2
    ref,meta = read(base),read(assets)
    assert ref["model"]==model and ref["inputs"][:2]==[frozen,assets]
    jobs = restore(frozen,"rest" if rest else "pilot")
    archive = read_jsonl(parent_file(base,"depth.jsonl"))
    assert len(jobs)==len(archive)==ref["n"]==(105 if rest else 24)
    if LL:
        rd = None
    else:
        e = Sharded(meta["source"])
        rd = Answer(e)
        assert rd.ids==ref["tokens"]
    if marked:
        role_id,prev = (ids[4],base) if rest else ids[4:6]
        stamps = read(role_id)
        if relay:
            assert read(prev)["inputs"][:5]==ids[:5] and read(ids[6])["passed"]==3
        else:
            assert stamps["inputs"][:2]==[frozen,prev]
        assert tuple(stamps["keys"])==keys and stamps["model"]==model
        slots = parent_file(role_id,"slots.jsonl")
        assert sha(slots.read_bytes())==stamps["digest"]
        markers = read_jsonl(slots)
        reference = archive if rest else read_jsonl(parent_file(prev,"join.jsonl"))
        assert len(markers)==len(reference)==len(archive)
    tic = time.monotonic()
    path = OUT/"join.jsonl"
    with path.open("x") as fd:
        for i,((d,rs),old) in enumerate(zip(jobs,archive,strict=True)):
            expired()
            assert old["uid"]==d["uid"] and d["digests"]==[r["sha256"] for r in rs]
            if LL:
                qs = [dict(prompt=PROMPT+v["prompt"],answers=list(ABC)) for v in d["views"]]
                if i==0:
                    e = Native(meta,qs)
                    assert e.mapping==ref["map"] and meta["freeze"]==ref["freeze"]
                else:
                    e.questions(qs)
                assert all(a==ref["tokens"] for a in e.tokens)
                assert [sha(q["text"].encode()) for q in e.opts]==old["templates"]
            owner = {}
            results = []
            for j,(r,v) in enumerate(zip(rs,old["cases"],strict=True)):
                assert r["sha256"]==v["image"]
                im = rgb(r).resize((392,392),Image.Resampling.BICUBIC)
                audit = i<2 and not j
                pre,w,tail,pos,banks,tokens = make(e,rd,im,d,v,audit)
                if marked:
                    assert markers[i]["uid"]==d["uid"]==reference[i]["uid"]
                    slots = markers[i]["records"]
                    assert [signature(t) for t in tokens]==[c["digest"] for c in slots]
                    before = reference[i]["cases"][j]
                    assert before["image"]==v["image"]
                    if relay:
                        def advance(*args):
                            return ll_forward(e,*args) if LL else q_forward(e,rd,*args)
                        if moved:
                            answers,checks = rebind(e,LL,advance,pre,w,tail,pos,banks,slots,d["views"],before)
                        else:
                            answers,checks = cross(advance,pre,w,tail,pos,banks,slots,before,audit)
                    else:
                        answers,checks = by_role(e,rd,pre,w,tail,pos,banks,slots,before,keys)
                else:
                    answers,checks = infer(e,rd,pre,w,tail,pos,banks,owner,v,audit)
                results.append(dict(image=v["image"],arms=answers,checks=checks))
                del banks
            print(json.dumps(dict(uid=d["uid"],cases=results,pre=pre,w=w,n=tail.shape[1]),
                             allow_nan=False,separators=(",",":")),file=fd,flush=True)
            print(i+1,d["task"],tail.shape[1],round(time.monotonic()-tic,2),results[0]["checks"],flush=True)
    save("summary.json",dict(inputs=ids,model=model,n=len(jobs),part="rest" if rest else "pilot",tokens=ref["tokens"],
        arms=receiver_keys if relay else keys if marked else WINDOWS,
        digest=sha(path.read_bytes()),depth=len(e.lm.layers),map=e.mapping,env=ENV if LL else "4.51.3",
        peak=[torch.cuda.max_memory_allocated(k) for k in range(2)]))


if __name__=="__main__":
    main()
