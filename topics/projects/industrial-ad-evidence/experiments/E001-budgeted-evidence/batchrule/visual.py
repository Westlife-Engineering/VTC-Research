"""OU02. Reuse each native image sequence across allocations. Preserve text timing and embeddings."""
from collections import defaultdict
import json
import sys
import time

import torch

from attentionqa.mass import representation
from batchrule.design import CAP,LETTERS
from batchrule.schedule import JOBS,jobs,units
from common import OUT,expired,save,sha
from engine import IMAGE_TOKEN,tensor_hash
from fruitqa.read import setup
from scorecard import parents
from temporalqa.freeze import image
from temporalqa.reader import assemble,check

BATCH = 2


def load_picture(e,r):
    im = image(r)
    u = e.inputs(im,392)
    return dict(im=im,pix=u["pixels"],grid=u["grid"],
        receipt=dict(file=r["sha256"],pixels=tensor_hash(u["pixels"]),by_count={}))


def prepare(e,s,refs,cache,verify,packed_cache):
    a = [cache[v["ticket"]] for name,v,n in refs]
    im = [u["im"] for u in a]
    ix = iter(im)
    parts = [dict(type="text",text=val) if k=="text" else dict(type="image",image=next(ix)) for k,val in s]
    text = e.processor.apply_chat_template([dict(role="user",content=parts)],tokenize=False,
                                  add_generation_prompt=True,add_vision_id=False)
    raw = e.tokenizer.encode(text,add_special_tokens=False)
    for w in LETTERS:
        assert raw+e.tokenizer.encode(w,add_special_tokens=False)==e.tokenizer.encode(text+w,add_special_tokens=False)
    assert raw.count(IMAGE_TOKEN)==len(refs)
    ids = torch.tensor([[i for i in raw for _ in range(196 if i==IMAGE_TOKEN else 1)]],device=e.device)
    mask = torch.ones_like(ids)
    grid = torch.cat([u["grid"] for u in a])
    key = tuple(v["ticket"] for name,v,n in refs)
    pix = torch.cat([u["pix"] for u in a]) if verify or key not in packed_cache else None
    if key not in packed_cache:
        # Match the native visual-tower GEMM shapes, including the number of images.
        values = e.vi(pix,grid_thw=grid).reshape(len(a),196,e.width)
        assert values.isfinite().all()
        reps = []
        for place,(frame,src) in enumerate(zip(values,a,strict=True)):
            big,small = (representation(frame,k) for k in ("full","mean"))
            reps.append({196:big,49:small})
            receipt = src["receipt"]["by_count"]
            dig = dict(full=tensor_hash(big[0]),mean=tensor_hash(small[0]))
            assert receipt.setdefault(f"{len(a)}.{place}",dig)==dig
        packed_cache[key] = reps
    states = packed_cache[key]
    if verify:
        b = e.processor(text=[text],images=im,return_tensors="pt")
        assert b["attention_mask"].all() and torch.equal(b["input_ids"],ids.cpu())
        assert torch.equal(b["pixel_values"].half(),pix.cpu()) and torch.equal(grid.cpu(),b["image_grid_thw"])
    pos = e.model.get_rope_index(ids,grid,attention_mask=mask)[0]
    loc = (ids[0]==IMAGE_TOKEN).nonzero().flatten()
    assert loc.numel()==len(refs)*196
    p = dict(token=IMAGE_TOKEN,steps=len(refs),inputs=dict(pixel_values=pix,image_grid_thw=grid))
    t = dict(ids=ids,mask=mask,pos=pos,loc=loc)
    v,indices = [],[]
    widths = []
    for i,((role,z,k),x) in enumerate(zip(refs,a,strict=True)):
        w,j = states[i][k]
        v.append(w)
        indices.append(j+i*196)
        widths.append(k)
    vis,keep = torch.cat(v),torch.cat(indices)
    packed = assemble(e,t,p,vis,keep,False)
    sig = dict(template=sha(text.encode()),words=len(raw)-len(refs),widths=widths,
               pos=tensor_hash(packed["pos"]),nonvisual=tensor_hash(pos[:,:,ids[0]!=IMAGE_TOKEN]))
    return packed,sig,(p,t)


def work(e,rd,x,demos,mode,cache,checks):
    plan,_ = jobs(x,demos,mode)
    packed_cache = {}
    by = defaultdict(list)
    for key,(arm,s,refs) in plan.items():
        for role,r,n in refs:
            if r["ticket"] not in cache:
                cache[r["ticket"]] = load_picture(e,r)
        by[arm].append((key,s,refs))
    out = {}
    for arm,group in by.items():
        for i in range(0,len(group),BATCH):
            expired()
            audit = arm not in checks
            batch = group[i:i+BATCH]
            prepared = [prepare(e,s,g,cache,audit and j==0,packed_cache) for j,(k,s,g) in enumerate(batch)]
            ts = [a for a,_,_ in prepared]
            assert all(t["text"]==ts[0]["text"] for t in ts)
            ans = rd.run(None,ts,ts[0]["bare"][0,:0],ts[0]["keep"][:0],"text",cap=CAP)
            if audit:
                p,t = prepared[0][2]
                checks[arm] = check(e,rd,p,t,ts[0],ans[0],arm.endswith(".full"))
            for ((b,sig,_),z,(key,_,_)) in zip(prepared,ans,batch,strict=True):
                out[key] = dict(answer=z,**sig)
    return dict(key=x["key"],calls=len(out),answers=out)


@torch.inference_mode()
def main():
    model,mode,phase,part = sys.argv[1:]
    assert mode in JOBS and part in ("all","0","1","2")
    ids = parents()
    xs,_,demos = units(ids[0],mode,phase)
    if part!="all":
        xs = [x for x in xs if x["demo"]=="YWR"[int(part)]]
    e,rd = setup(model,ids,LETTERS)
    cache,checks = {},{}
    start = time.monotonic()
    n = 0
    with (OUT/"out.jsonl").open("x") as stream:
        for i,x in enumerate(xs):
            result = work(e,rd,x,demos,mode,cache,checks)
            n += result["calls"]
            print(json.dumps(result,separators=(",",":"),ensure_ascii=False,allow_nan=False),file=stream,flush=True)
            print(i+1,len(xs),n,round(time.monotonic()-start,2),flush=True)
    assert set(checks)==set(JOBS[mode])
    save("receipts.json",{k:v["receipt"] for k,v in cache.items()})
    save("summary.json",dict(inputs=ids,model=model,mode=mode,phase=phase,part=part,n=len(xs),
         answers=n,checks=checks,batch=BATCH,cap=CAP,arms=JOBS[mode],calls=rd.calls,choices=rd.ids,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
