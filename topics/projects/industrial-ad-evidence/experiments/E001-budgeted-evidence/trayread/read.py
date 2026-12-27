"""NY01. Encode one physical board. All retained cell records use the same image bytes."""
import time,json
from unittest.mock import patch
from PIL import Image
import torch
from common import OUT,expired,save,parent_file,read_jsonl,sha
from engine import IMAGE_TOKEN,tensor_hash
from fruitqa.read import setup
from locofields.data import load_rgb
from scorecard import parents
from targetpoint.cells import load_panel
from targetpoint.layout import crops
from targetpoint.local import WORDS
from targetpoint.board import assemble,GLOBAL
from trayread.design import CAP,PROMPT,TOWERS,MODES,SIZES,format_rows

def encode(e,r,prior,first):
    assert r['ticket']==prior['ticket'] and r['sha256']==prior['sha256']
    tiles=list(crops(load_rgb(r)))
    ps=[e.inputs(t,112,PROMPT) for t in tiles]
    grid,pixels,perm,tile_pixels=assemble(e,tiles,ps)
    assert tensor_hash(pixels)==prior['checks']['pixels']
    assert tuple(e.vi.fullatt_block_indexes)==GLOBAL
    values={}
    for k in TOWERS:
        with patch.object(e.vi,'fullatt_block_indexes',list(GLOBAL) if k=='board' else []):
            v=e.vi(pixels,grid_thw=grid)[perm].reshape(15,16,-1)
        assert torch.isfinite(v).all() and tensor_hash(v)==prior['arms'][k]['content']
        values[k]=v
    if not first:return values,None
    whole=Image.new('RGB',(560,336))
    tiles=[u.resize((112,112),Image.Resampling.BICUBIC) for u in tiles]
    for j,t in enumerate(tiles):whole.paste(t,(112*(j%5),112*(j//5)))
    return values,{1:([whole],pixels),15:(tiles,tile_pixels),0:([],None)}

def template(e,images,pixels):
    n=len(images)
    assert n in (1,15,0)
    content=[dict(type='image',image=im) for im in images]+[dict(type='text',text=PROMPT)]
    text=e.processor.apply_chat_template([dict(role='user',content=content)],tokenize=False,
                     add_generation_prompt=True,add_vision_id=False)
    raw=e.tokenizer.encode(text,add_special_tokens=False)
    assert raw.count(IMAGE_TOKEN)==n
    for w in WORDS:
        assert raw+e.tokenizer.encode(w,add_special_tokens=False)==e.tokenizer.encode(text+w,add_special_tokens=False)
    if n:
        b=e.processor(text=[text],images=images,return_tensors='pt')
        assert torch.equal(b['pixel_values'].to(e.device,torch.float16),pixels)
        assert b['attention_mask'].all()
        grid=b['image_grid_thw'].to(e.device)
        assert grid.tolist()==([[1,24,40]] if n==1 else [[1,8,8]]*15)
        ids=b['input_ids'].to(e.device)
        assert ids[0].tolist()==[j for u in raw for j in [u]*((240//n) if u==IMAGE_TOKEN else 1)]
        pos=e.model.get_rope_index(ids,grid,attention_mask=torch.ones_like(ids))[0]
        ix=torch.where(ids[0]==IMAGE_TOKEN)[0]
        for span in ix.view(n,-1):
            w=4 if n==15 else 20
            a=torch.arange(len(span),device=e.device)
            assert ids[0,span[0]-1]==151652 and ids[0,span[-1]+1]==151653
            assert torch.equal(span,span[0]+a)
            assert torch.equal(pos[:,0,span],pos[0,0,span[0]]+torch.stack((a*0,a//w,a%w)))
    else:
        ids=torch.tensor([raw],device=e.device)
        pos=torch.arange(len(raw),device=e.device)[None,None].expand(3,1,-1)
        grid=None
        ix=ids[0,:0]
    return dict(pos=pos,ids=ids,grid=grid,ix=ix,template=sha(text.encode()),pixels=pixels)

def pack(e,t,v=None,mode='blind',size=0):
    ids=t['ids'][0]
    pos=t['pos']
    keep=torch.arange(len(ids),device=e.device)
    if v is not None:
        y,ix=format_rows(v,mode,size)
        visual=t['ix'][ix]
        pre=t['ix'][0]
        post=t['ix'][-1]+1
        if mode in ('raster','grouped','gaps'):
            keep=torch.cat([keep[:pre],visual,keep[post:]])
        else:
            wanted=ids!=IMAGE_TOKEN
            wanted[visual]=True
            keep=keep[wanted]
        assert torch.equal(keep[ids[keep]==IMAGE_TOKEN],visual)
        if mode=='spaces':
            inner=(torch.arange(len(ids),device=e.device)>pre)&(torch.arange(len(ids),device=e.device)<post)&(ids!=IMAGE_TOKEN)
            assert inner.sum()==28
            ids=ids.clone()
            space,=e.tokenizer.encode(' ',add_special_tokens=False)
            ids[inner]=space
    ids=ids[keep]
    p=pos[:,:,keep]
    x=e.model.get_input_embeddings()(ids[None])
    if v is not None:x[0,ids==IMAGE_TOKEN]=y
    record=dict(text=len(keep)-size,visual=size,pos=tensor_hash(p),index=tensor_hash(keep),
        ids=tensor_hash(ids),template=t['template'],content=tensor_hash(x[0,ids==IMAGE_TOKEN]))
    return dict(bare=x,text=len(keep),pos=p,mask=torch.ones_like(ids[None])),record

def verify(e,rd,t,answer,src=None):
    z=e.model(inputs_embeds=t['bare'],position_ids=t['pos'],attention_mask=t['mask'],
            use_cache=False).logits[0,-1].to(rd.head).float()
    info=dict(top=int(z.argmax())==answer['tokens'][0],diff=float((z[rd.letter]-z.new_tensor(answer['scores'])).abs().max()))
    if src:
        direct=e.model(input_ids=src['ids'],pixel_values=src['pixels'],image_grid_thw=src['grid'],
                       attention_mask=t['mask'],use_cache=False).logits[0,-1].to(rd.head).float()
        assert torch.equal(z,direct)
        info['native']=True
    return info

def call(rd,ts):
    empty=ts[0]['bare'][0,:0]
    return rd.run(None,ts,empty,ts[0]['mask'][0,:0],'prepared',cap=CAP)

@torch.inference_mode()
def main():
    ids=parents()
    start=time.monotonic()
    panel=load_panel(ids[0])
    prior=read_jsonl(parent_file(ids[2],'board.jsonl'))
    e,rd=setup('7B',ids,WORDS)
    features=[]
    for j,(r,b) in enumerate(zip(panel,prior,strict=True)):
        expired()
        zs,images=encode(e,r,b,j==0)
        features.append(zs)
        if j==0:tpl={n:template(e,*pair) for n,pair in images.items()}
    print('inputs checked',len(panel),round(time.monotonic()-start,2),flush=True)
    blind,meta=pack(e,tpl[0])
    ba,=call(rd,[blind])
    save('blind.json',dict(record=meta,answer=ba,check=verify(e,rd,blind,ba)))
    checks=[]
    with (OUT/'joint.jsonl').open('x') as f:
        for size in SIZES:
            for mode in MODES:
                n=1 if mode in ('raster','grouped') else 15
                for tower in TOWERS:
                    expired()
                    ts,ms=zip(*(pack(e,tpl[n],v[tower],mode,size) for v in features))
                    answers=call(rd,ts)
                    native=tower=='board' and mode=='raster' and size==240
                    q=verify(e,rd,ts[0],answers[0],tpl[n] if native else None)
                    checks.append(dict(tower=tower,mode=mode,size=size,**q))
                    for r,m,a in zip(panel,ms,answers,strict=True):
                        val=dict(ticket=r['ticket'],tower=tower,mode=mode,size=size,record=m,answer=a)
                        print(json.dumps(val,allow_nan=False,separators=(',',':')),file=f)
                    f.flush()
                    print(tower,size,mode,rd.calls,round(time.monotonic()-start,2),flush=True)
    save('summary.json',dict(inputs=ids,model='7B',n=len(panel),prompt=PROMPT,cap=CAP,words=WORDS,
          tokens=rd.ids,calls=rd.calls,checks=checks,modes=MODES,towers=TOWERS,sizes=SIZES,
          peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':main()
