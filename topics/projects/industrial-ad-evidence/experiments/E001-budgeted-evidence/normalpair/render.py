"""Two dense images in their native template, then 49+49 rows with dense coordinates."""
import torch
from common import sha
from engine import IMAGE_TOKEN,tensor_hash
from multitask.vqa import turns,ABC
from normalpair.design import labels

def form(e,p,im,n,nim,prompt,cue,smoke=False):
    msgs=turns(im,prompt,nim)
    assert msgs[0]['content'][2]['text']==labels['compare']
    msgs[0]['content'][2]['text']=labels[cue]
    text=e.processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,add_vision_id=False)
    raw=e.tokenizer.encode(text,add_special_tokens=False)
    assert raw.count(IMAGE_TOKEN)==2
    full=[]
    for t in raw:full.extend([t]*(196 if t==IMAGE_TOKEN else 1))
    ids=torch.tensor([full],device=e.device)
    mask=torch.ones_like(ids)
    grid=torch.cat([n['grid'],p['grid']])
    if smoke:
        b=e.processor(text=[text],images=[nim,im],return_tensors='pt')
        assert b['input_ids'][0].tolist()==full and b['attention_mask'].all()
        assert torch.equal(b['image_grid_thw'].to(e.device),grid)
        assert torch.equal(b['pixel_values'].to(e.device,torch.float16),torch.cat([n['pixels'],p['pixels']]))
    for a in ABC:
        token,=e.tokenizer.encode(a,add_special_tokens=False)
        assert raw+[token]==e.tokenizer.encode(text+a,add_special_tokens=False)
    pos=e.model.get_rope_index(ids,grid,attention_mask=mask)[0]
    ix=torch.where(ids[0]==IMAGE_TOKEN)[0].reshape(2,196)
    a=torch.arange(196,device=e.device)
    for span in ix:
        assert torch.equal(span,span[0]+a) and ids[0,span[0]-1]==151652 and ids[0,span[-1]+1]==151653
        base=pos[0,0,span[0]]
        assert torch.equal(pos[:,0,span],base+torch.stack((a*0,a//14,a%14)))
    return dict(ids=ids,mask=mask,pos=pos,grid=grid,ix=ix,text=len(raw)-2,
          embedding=e.model.get_input_embeddings()(ids),template=sha(text.encode()))

def pack(t,left,right,grid):
    assert left.shape==right.shape and len(left)==len(grid)
    mask=t['ids'][0]!=IMAGE_TOKEN
    mask[t['ix'][:,grid].flatten()]=True
    keep=mask.nonzero().flatten()
    ids=t['ids'][0,keep]
    new=t['embedding'][:,keep].clone()
    new[0,ids==IMAGE_TOKEN]=torch.cat([left,right])
    assert len(ids)==t['text']+2*len(grid) and (keep[1:]>keep[:-1]).all()
    return dict(bare=new,text=len(ids),pos=t['pos'][:,:,keep],mask=t['mask'][:,keep],keep=keep)

def paired_call(rd,ts):
    e=rd.e
    return rd.run(None,ts,ts[0]['bare'][0,:0],ts[0]['keep'][:0],'dual')

def check(e,rd,n,p,t,left,right,grid,answer,native=False):
    allrows=torch.arange(196,device=e.device)
    s=pack(t,left,right,grid)
    r=pack(t,n['visual'],p['visual'],allrows)
    def logits(row):
        return e.model(inputs_embeds=row['bare'],attention_mask=row['mask'],position_ids=row['pos'],
                       use_cache=False).logits[0,-1].to(rd.head).float()
    assert torch.equal(r['pos'],t['pos']) and torch.equal(s['pos'],r['pos'][:,:,s['keep']])
    y=r['bare'].clone()
    for k in range(2):
        v=r['bare'][0,t['ix'][k]].view(7,2,7,2,e.width).float().mean((1,3)).reshape(49,e.width).half()
        assert torch.equal(v,(left,right)[k])
        y[0,t['ix'][k,grid]]=v
    assert torch.equal(y[:,s['keep']],s['bare'])
    z=logits(s)
    diag=dict(position=tensor_hash(s['pos']),b1=tensor_hash(z),top=int(z.argmax())==answer['tokens'][0],
        max_error=float((z[rd.letter]-z.new_tensor(answer['scores'])).abs().max()))
    if native:
        pixels=torch.cat([n['pixels'],p['pixels']])
        both=e.vi(pixels,grid_thw=t['grid'])
        assert torch.isfinite(both).all()
        native_rows=pack(t,both[:196],both[196:],allrows)
        direct=e.model(input_ids=t['ids'],attention_mask=t['mask'],pixel_values=pixels,
                    image_grid_thw=t['grid'],use_cache=False).logits[0,-1].to(rd.head).float()
        assert torch.equal(direct,logits(native_rows))
        u=logits(r)
        diag.update(native=True,b1_native=tensor_hash(direct),native_equal=bool(torch.equal(u,direct)),
            split_vis_max=float((both.float()-torch.cat([n['visual'],p['visual']]).float()).abs().max()),
            split_logit_max=float((u-direct).abs().max()),split_top=int(u.argmax())==int(direct.argmax()))
        bare=paired_call(rd,[native_rows])[0]
        # Check raw greedy decoding, with all generation processors disabled.
        generated=e.model.generate(input_ids=t['ids'],attention_mask=t['mask'],pixel_values=pixels,
            image_grid_thw=t['grid'],do_sample=False,repetition_penalty=1.0,max_new_tokens=8,use_cache=True)
        pre=t['ids'].shape[1]
        assert generated[0,pre:].tolist()==bare['tokens']
        diag.update(native_generated=bare['tokens'],complete_replay=True)
    return diag
