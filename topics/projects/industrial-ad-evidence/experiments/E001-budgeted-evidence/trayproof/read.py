"""OT01. Same local tensors as OH and NV. Joint decisions never receive detector margins."""
import json
import time
from PIL import Image
import torch
from common import OUT, expired, save, sha
from engine import IMAGE_TOKEN, tensor_hash
from fruitqa.read import setup
from locofields.data import load_rgb
from scorecard import parents, read
from targetpoint.layout import crops, shrink
from targetpoint.local import encode
from trayproof.design import ARMS, CAP, PROMPT
from trayproof.panel import SLOTS
from trayread.read import verify

def features(e,r):
    with load_rgb(r['query']) as im:
        cells = list(crops(im))
    tiles = [encode(e,t,112) for t in cells]
    assert not any(t['repair'] for t in tiles)
    v = torch.stack([t['visual'] for t in tiles])
    assert v.shape==(15,16,e.width) and torch.isfinite(v).all()
    pair = {'16':v,'4':shrink(v)}
    for k,x in pair.items():
        assert tensor_hash(x)==r[k]['content']
    return pair, cells, torch.cat([t['pixels'] for t in tiles])

def prepare(e,values,images=None):
    parts = []
    for i,label in enumerate(SLOTS):
        tag = ('\n' if i else '')+label+'='
        if images is None:
            parts.append(dict(type='text',text=tag+str(values[i])))
        else:
            parts.extend([dict(type='text',text=tag),dict(type='image',image=images[i])])
    parts.append(dict(type='text',text=PROMPT))
    text = e.processor.apply_chat_template([dict(role='user',content=parts)],tokenize=False,
                        add_generation_prompt=True,add_vision_id=False)
    grid = pixels = None
    if images is not None:
        b = e.processor(text=[text],images=images,return_tensors='pt')
        grid = b['image_grid_thw'].to(e.device)
        ids = b['input_ids'].to(e.device)
        pixels = b['pixel_values'].to(e.device,torch.half)
        assert b['attention_mask'].all()
    else:
        ids = torch.tensor([e.tokenizer.encode(text,add_special_tokens=False)],device=e.device)
    mask = torch.ones_like(ids)
    pos = e.model.get_rope_index(ids,grid,attention_mask=mask)[0]
    return dict(ids=ids,mask=mask,pos=pos,grid=grid,pixels=pixels)

def visual_templates(e,tiles,pixels):
    templates = {}
    for width,side in [('16',112),('4',56)]:
        src = prepare(e,None,[x.resize((side,side),Image.Resampling.BICUBIC) for x in tiles])
        assert src['grid'].tolist()==[[1,side//14,side//14]]*15
        if width=='16':
            assert torch.equal(src['pixels'],pixels)
        templates[width]=src
    return templates

def pack(e,src,v=None):
    ids = src['ids']
    emb = e.model.get_input_embeddings()(ids)
    ix = ids==IMAGE_TOKEN
    n = int(ix.sum())
    if v is not None:
        assert n==v.shape[0]*v.shape[1] and v.shape[0]==15
        emb[ix]=v.flatten(0,1)
    else:
        assert n==0
    t = dict(bare=emb,text=ids.shape[1],mask=src['mask'],pos=src['pos'])
    m = dict(text=ids.shape[1]-n,visual=n,ids=tensor_hash(ids),pos=tensor_hash(src['pos']),
             content=tensor_hash(v) if v is not None else None)
    return t,m

def batch(e,rd,items,check):
    ts,meta = zip(*items)
    assert len(set(t['text'] for t in ts))==1
    answers = rd.run(None,ts,ts[0]['bare'][0,:0],ts[0]['mask'][0,:0],'prepared',cap=CAP)
    q = verify(e,rd,ts[0],answers[0]) if check else None
    return [dict(answer=a,meta=m) for a,m in zip(answers,meta,strict=True)],q

@torch.inference_mode()
def main():
    ids = parents()
    panel = read(ids[0],'panel.json')
    e,rd = setup('7B',ids,('PASS','FAIL'))
    start = time.monotonic()
    checks = []
    with (OUT/'decisions.jsonl').open('x') as f:
        for j in range(0,len(panel['rows']),6):
            expired()
            rows = panel['rows'][j:j+6]
            group = []
            for r in rows:
                v,tiles,pix = features(e,r)
                if not j and not group:
                    tpl = visual_templates(e,tiles,pix)
                group.append(v)
            for arm in ARMS:
                if arm.startswith('image'):
                    k = arm[5:]
                    items = [pack(e,tpl[k],v[k]) for v in group]
                else:
                    vals = [r['gold'] if arm=='gold' else r[arm[4:]]['counts'] for r in rows]
                    items = [pack(e,prepare(e,z)) for z in vals]
                out,q = batch(e,rd,items,j==0)
                if q:
                    if arm=='image16':
                        s = tpl['16']
                        direct = e.model(input_ids=s['ids'],pixel_values=s['pixels'],image_grid_thw=s['grid'],
                                         attention_mask=s['mask'],use_cache=False).logits[0,-1].to(rd.head).float()
                        a = out[0]['answer']
                        q['native_top'] = int(direct.argmax())==a['tokens'][0]
                        q['native_diff'] = float((direct[rd.letter]-direct.new_tensor(a['scores'])).abs().max())
                    checks.append(dict(arm=arm,**q))
                for r,d in zip(rows,out,strict=True):
                    print(json.dumps(dict(ticket=r['query']['ticket'],arm=arm,**d),allow_nan=False),file=f)
                f.flush()
            print(j+len(rows),rd.calls,round(time.monotonic()-start,2),flush=True)
    save('summary.json',dict(inputs=ids,arms=ARMS,prompt=PROMPT,cap=CAP,checks=checks,words=['PASS','FAIL'],
        tokens=rd.ids,calls=rd.calls,peak=[torch.cuda.max_memory_allocated(i) for i in range(2)],
        decisions=sha((OUT/'decisions.jsonl').read_bytes())))

if __name__=='__main__':
    main()
