"""RD01. Reuse independent cell embeddings. Swap order before pooling."""
import json
from PIL import Image
import torch
from common import OUT, expired, save, sha
from engine import IMAGE_TOKEN, tensor_hash
from fruitqa.read import setup
from scorecard import parents, read
from traybalance.design import ARMS, TASKS, WORDS, prompt, transform
from trayproof.read import features
from trayread.read import verify


def template(e, images, pixels, question, full):
    parts = [dict(type='image',image=im) for im in images]+[dict(type='text',text=question)]
    text = e.processor.apply_chat_template([dict(role='user',content=parts)],tokenize=False,
                                          add_generation_prompt=True,add_vision_id=False)
    raw = e.tokenizer.encode(text,add_special_tokens=False)
    for w in WORDS:
        assert raw+e.tokenizer.encode(w,add_special_tokens=False)==e.tokenizer.encode(text+w,add_special_tokens=False)
    b = e.processor(text=[text],images=images,return_tensors='pt')
    grid = b['image_grid_thw'].to(e.device)
    assert grid.tolist()==[[1,8,8]]*2 and b['attention_mask'].all()
    assert torch.equal(b['pixel_values'].to(e.device,torch.float16),pixels)
    ids = b['input_ids'].to(e.device)
    assert ids[0].tolist()==[j for i in raw for j in [i]*(16 if i==IMAGE_TOKEN else 1)]
    pos = e.model.get_rope_index(ids,grid,attention_mask=torch.ones_like(ids))[0]
    ix = torch.where(ids[0]==IMAGE_TOKEN)[0].view(2,16)
    if not full:
        keep = ids[0]!=IMAGE_TOKEN
        keep[ix[0,::2]] = True
        keep[ix[1,1::2]] = True
        ids,pos = ids[:,keep],pos[:,:,keep]
    meta = dict(ids=tensor_hash(ids),pos=tensor_hash(pos),visual=int((ids==IMAGE_TOKEN).sum()),
                text=int((ids!=IMAGE_TOKEN).sum()),prompt=sha(text.encode()))
    return dict(ids=ids,pos=pos,pixels=pixels,grid=grid,meta=meta)


def batch(e,rd,t,ys,first):
    ids = t['ids']
    mask = torch.ones_like(ids)
    emb = e.model.get_input_embeddings()(ids)
    items = []
    for y in ys:
        x = emb.clone()
        x[ids==IMAGE_TOKEN] = y.flatten(0,1)
        items.append(dict(bare=x,mask=mask,pos=t['pos'],text=ids.shape[1]))
    ans = rd.run(None,items,emb[0,:0],ids[0,:0],'prepared',cap=1)
    check = None
    if first:
        check = verify(e,rd,items[0],ans[0])
        if t['meta']['visual']==32:
            z = e.model(input_ids=ids,pixel_values=t['pixels'],image_grid_thw=t['grid'],
                        attention_mask=mask,use_cache=False).logits[0,-1].to(rd.head).float()
            check.update(native_top=int(z.argmax())==ans[0]['tokens'][0],
                         native_diff=float((z[rd.letter]-z.new_tensor(ans[0]['scores'])).abs().max()))
    return ans,check


@torch.inference_mode()
def main():
    ids = parents()
    h = read(ids[0])
    rows = read(ids[0],'queries.json')
    assert len(rows)==h['n']==33 and list(ARMS)==h['arms']
    e,rd = setup('7B',ids,WORDS)
    bank,ts,checks = {},{},[]
    pairs = []
    for r in rows:
        expired()
        key = r['query']['ticket']
        if key not in bank:
            v,tiles,pix = features(e,r)
            bank[key] = v['16']
        ix = r['cells']
        if not pairs:
            images = [tiles[i].resize((112,112),Image.Resampling.BICUBIC) for i in ix]
            pixels = pix.view(15,64,-1)[ix].flatten(0,1)
            for task in TASKS:
                for swap in (0,1):
                    q = prompt(task,swap)
                    assert q==h['prompts'][task][swap]
                    for full in (False,True):
                        ts[task,swap,full] = template(e,images,pixels,q,full)
        pairs.append(bank[key][ix])
    assert len(bank)==22
    print('Verified 22 original trays')
    with (OUT/'actions.jsonl').open('x') as f:
        for start in range(0,len(rows),6):
            for arm in ARMS:
                expired()
                variants = [(i,b,transform(x.flip(0) if b else x,arm))
                            for i,x in enumerate(pairs[start:start+6],start) for b in (0,1)]
                content = [tensor_hash(v) for _,_,v in variants]
                for task in TASKS:
                    for swap in (0,1):
                        t = ts[task,swap,arm=='full']
                        answers,check = batch(e,rd,t,[v for _,_,v in variants],start==0)
                        if check:
                            checks.append(dict(arm=arm,task=task,swap=swap,**check))
                        for (i,b,_),a,c in zip(variants,answers,content,strict=True):
                            rec = dict(row=i,query=rows[i],reverse=b,arm=arm,task=task,swap=swap,
                                       answer=a,meta=t['meta'],content=c)
                            print(json.dumps(rec,allow_nan=False,separators=(',',':')),file=f)
            f.flush()
            print(start,rd.calls)
    save('summary.json',dict(inputs=ids,words=WORDS,tokens=rd.ids,arms=ARMS,checks=checks,
         calls=rd.calls,n=len(rows),peak=[torch.cuda.max_memory_allocated(i) for i in range(2)],
         mapping=e.mapping,actions=sha((OUT/'actions.jsonl').read_bytes())))


if __name__=='__main__':
    main()
