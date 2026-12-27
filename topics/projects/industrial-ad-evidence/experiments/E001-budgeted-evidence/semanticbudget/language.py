"""OS02. Replay unchanged OS01 region maps in the MLLM sharing exactly the same penultimate feature stream."""
from otherfamily.replay import Native,digest,ENV
import json
import sys
import time

from PIL import Image
import torch

from common import OUT,expired,parent_file,read_jsonl,save,sha
from handbook.panel import retrieve
from multitask.panel import rgb
from scorecard import parents,read
from semanticbudget.joint import ARMS,KEYS,LIMIT,pool,route
from semanticbudget.layout import ALL


def qs(book,c):
    return [dict(prompt=book[c][k],answers=("A","B")) for k in KEYS]


def visual(e,g,d):
    assert g["ticket"]==d["ticket"] and g["sha256"]==d["digest"] and g["category"]==d["category"]
    im = rgb(g).resize((392,392),Image.Resampling.BICUBIC)
    keep = []
    handle = e.lm.mm_projector.register_forward_pre_hook(lambda m,args:keep.append(args[0][0].detach().clone()))
    try:
        pix,v = e.visual(im)
    finally:
        handle.remove()
    x, = keep
    assert x.shape==(576,1024)
    assert sha(im.tobytes())==d["image"] and digest(pix)==d["pixels"] and digest(x)==d["features"]
    return pix,x,v


def decode(e,x,i):
    state = e.lm(inputs_embeds=x,use_cache=True)
    path = []
    for j in range(LIMIT):
        y = e.model.lm_head(state.last_hidden_state[0,-1].to(e.dev)).float()
        assert torch.isfinite(y).all()
        if not j:
            first = y
        t = int(y.argmax())
        path.append(t)
        if t==2 or j+1==LIMIT:
            break
        state = e.lm(input_ids=torch.tensor([[t]],device=e.dev),
                     past_key_values=state.past_key_values,use_cache=True)
    eos = t==2
    return dict(raw=e.tok.decode(path[:-1] if eos else path,skip_special_tokens=False),
            tokens=path,stop="eos" if eos else "cap",scores=first[e.tokix[i]].tolist(),peak=float(first.max())),first


def audit(e,pix,x,i,first,ans,full):
    m = e.model
    if full:
        ix = e.ids[i]
        expected = m.prepare_inputs_labels_for_multimodal(ix,None,None,None,None,pix)[4]
        assert torch.equal(expected,x)
        args = dict(input_ids=ix,images=pix)
    else:
        args = dict(inputs_embeds=x)
    y = m(**args,use_cache=False).logits[0,-1].float()
    diff = float((first-y).abs().max())
    assert diff<.2
    row = dict(n=x.shape[1],diff=diff,top=int(y.argmax())==ans["tokens"][0],digest=digest(x))
    if full:
        # Independent reference: build every prefix through the original pixel forward without a cache.
        # Pinned LLaVA's generate wrapper cannot consume transformers' cache_position keyword.
        tokens = [int(y.argmax())]
        while tokens[-1]!=2 and len(tokens)<LIMIT:
            tail = torch.tensor([tokens],device=ix.device)
            yy = m(input_ids=torch.cat((ix,tail),1),images=pix,use_cache=False).logits[0,-1].float()
            tokens.append(int(yy.argmax()))
        row.update(generated=tokens,same=tokens==ans["tokens"])
    return row


@torch.inference_mode()
def main():
    phase, = sys.argv[1:]
    assert phase in ("pilot","rest")
    ids = parents()
    q,_,book = retrieve(ids[0])
    h = read(ids[2])
    assert h["inputs"][:2]==ids[:2] and h["methods"]==list(ALL) and read(ids[3])["inputs"][:2]==[ids[0],ids[2]]
    routes = read_jsonl(parent_file(ids[2],"routes.jsonl"))
    jobs = [(g,d) for g,d in zip(q,routes,strict=True) if g["split"]==phase]
    e = Native(read(ids[1]),qs(book,jobs[0][0]["category"]))
    assert e.tok.eos_token_id==2
    layouts,checks = {},[]
    seen = set()
    start = time.monotonic()
    with (OUT/"out.jsonl").open("x") as f:
        for j,(g,d) in enumerate(jobs):
            expired()
            c = g["category"]
            e.questions(qs(book,c))
            info = dict(length=e.text,options=e.opts,choices=e.tokens)
            assert info==layouts.setdefault(c,info) and e.text[0]==e.text[1] and e.text[2]==e.text[3]
            pix,x,v = visual(e,g,d)
            row = dict(ticket=g["ticket"],digest=g["sha256"],features=digest(x),pixels=digest(pix),
                       category=c,arms={})
            for arm in ARMS:
                expired()
                levels = route(d["layouts"],arm)
                pre = arm.startswith("pre_")
                u = pool(x if pre else v,levels)
                vv = e.lm.mm_projector(u[None])[0] if pre else u
                assert vv.shape==(576 if arm=="full" else 144,4096) and vv.isfinite().all()
                if arm=="uniform":
                    ref = v.float().reshape(12,2,12,2,-1).mean((1,3)).reshape(144,-1).half()
                    row["uniform_diff"] = float((vv-ref).abs().max())
                    assert torch.allclose(vv,ref,atol=.00002,rtol=.002)
                ans = {}
                for i,(before,after) in enumerate(e.ref):
                    z = torch.cat((before,vv,after))[None]
                    assert z.shape==(1,e.text[i]+len(vv),4096)
                    ans[KEYS[i]],first = decode(e,z,i)
                    if c not in seen and arm in ("full","semantic") and i in (0,3):
                        result = audit(e,pix,z,i,first,ans[KEYS[i]],arm=="full")
                        checks.append(dict(arm=arm,category=c,key=KEYS[i],**result))
                row["arms"][arm] = dict(content=digest(vv),answers=ans,slots=len(vv))
            seen.add(c)
            print(json.dumps(row,separators=(",",":"),ensure_ascii=False,allow_nan=False),file=f,flush=True)
            print(j+1,len(jobs),round(time.monotonic()-start,2),flush=True)
    assert len(checks)==32 and len(seen)==8 and len(jobs)==(32 if phase=="pilot" else 64)
    save("summary.json",dict(inputs=ids,phase=phase,n=len(jobs),layouts=layouts,arms=ARMS,keys=KEYS,
                checks=checks,cap=LIMIT,env=ENV,peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
