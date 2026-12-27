"""NY02. Compare the same local prefix in a batch or a single block-masked sequence."""
import json,time
import torch
from common import OUT,expired,save,parent_file,read_jsonl,sha
from engine import IMAGE_TOKEN,tensor_hash
from fruitqa.read import setup
from scorecard import parents
from targetpoint.cells import load_panel
from targetpoint.local import WORDS
from targetpoint.layout import PROMPT
from trayread.read import encode
from trayread.design import format_rows

SETTINGS=(('isolated',240),('isolated',60),('board',240))
MODES=('separate','shared','shared_reverse','open','spread','spread_reverse')

def attention(p,q,shared,device):
    s=torch.arange(p+15*q,device=device)
    ok=s[:,None]>=s[None,:]
    if shared:
        grp=(s-p)//q
        ok &= ((s[None,:]<p)|(grp[None,:]==grp[:,None]))
    return ok

def base(e,images):
    tile=images[15][0][0]
    content=[dict(type='text',text=PROMPT),dict(type='image',image=tile)]
    text=e.processor.apply_chat_template([dict(role='user',content=content)],tokenize=False,
                               add_generation_prompt=True,add_vision_id=False)
    raw=e.tokenizer.encode(text,add_special_tokens=False)
    assert raw.count(IMAGE_TOKEN)==1
    for w in WORDS:
        assert raw+e.tokenizer.encode(w,add_special_tokens=False)==e.tokenizer.encode(text+w,add_special_tokens=False)
    batch=e.processor(text=[text],images=[tile],return_tensors='pt')
    ids=batch['input_ids'].to(e.device)
    grid=batch['image_grid_thw'].to(e.device)
    assert ids[0].tolist()==[j for u in raw for j in [u]*(16 if u==IMAGE_TOKEN else 1)]
    assert grid.tolist()==[[1,8,8]] and batch['attention_mask'].all()
    pix=batch['pixel_values'].to(e.device,torch.half)
    assert torch.equal(pix,images[15][1][:64])
    pre=raw.index(IMAGE_TOKEN)-1
    assert ids[0,pre]==151652 and ids[0,pre+17]==151653
    pos=e.model.get_rope_index(ids,grid,attention_mask=torch.ones_like(ids))[0][:,0]
    return dict(pre=pre,ids=ids,grid=grid,pixels=pix,template=sha(text.encode()),pos=pos,
                emb=e.model.get_input_embeddings()(ids)[0])

def build(t,v,mode,size):
    device=v.device
    k=size//15
    p=t['pre']
    rows,_=format_rows(v,'reverse' if mode.endswith('_reverse') else 'marked',size)
    ell=len(t['emb'])
    keep=torch.cat((torch.arange(p+1,device=device),
        torch.arange(16,device=device).reshape(4,4)[::4//int(k**.5),::4//int(k**.5)].flatten()+p+1,
        torch.arange(p+17,ell,device=device)))
    q=len(keep)-p
    assert t['ids'][0,keep[p+1:p+1+k]].eq(IMAGE_TOKEN).all()
    pos=t['pos'][:,keep]
    emb=t['emb'][keep]
    body=emb[p:].repeat(15,1,1)
    body[:,1:k+1]=rows.reshape(15,k,-1)
    if mode=='separate':
        x=torch.cat((emb[:p].expand(15,p,-1),body),1)
        z=pos[:,None].repeat(1,15,1)
        mask=torch.ones((15,p+q),dtype=torch.long,device=device)
        idx=torch.tensor([p+q-1],device=device)
        edges=15*(p+q)*(p+q+1)//2
    else:
        x=torch.cat((emb[:p],body.flatten(0,1)),0)[None]
        bodypos=pos[:,p:].repeat(1,15)
        if mode.startswith('spread'):
            step=1+int(pos[0,-1])-int(pos[0,p])
            bodypos+=torch.arange(15,device=device).repeat_interleave(q)[None]*step
        z=torch.cat((pos[:,:p],bodypos),1)[:,None]
        ok=attention(p,q,mode.startswith('shared'),device)
        mask=torch.zeros_like(ok,dtype=x.dtype).masked_fill(~ok,torch.finfo(x.dtype).min)[None,None]
        edges=int(ok.sum())
        idx=p+q*torch.arange(1,16,device=device)-1
    lens=dict(sequences=len(x),prefill=x.shape[0]*x.shape[1],prefix=p,unit=q,
             allowed=edges,square=x.shape[0]*x.shape[1]**2)
    return dict(inputs_embeds=x,position_ids=z,attention_mask=mask,use_cache=False),idx,lens

def infer(e,rd,t,v,m,size,check=False):
    data,idx,cost=build(t,v,m,size)
    act=e.lm(**data).last_hidden_state
    u=act[:,idx.to(act.device)].reshape(15,e.width)
    y=e.model.lm_head(u.to(rd.head)).float()
    assert torch.isfinite(y).all()
    raw=y.argmax(-1).tolist()
    digit=y[:,rd.letter]
    a=dict(top=raw,decoded=[e.tokenizer.decode([u]) for u in raw],scores=digit.tolist(),
           digit_mass=y.softmax(-1)[:,rd.letter].sum(-1).tolist(),cost=cost,
           pos=tensor_hash(data['position_ids']),mask=tensor_hash(data['attention_mask']))
    if check:
        assert m=='shared'
        # Truncate to each selected branch and run the ordinary single-image forward.
        p,q=cost['prefix'],cost['unit']
        checks=[]
        for i in (0,7,14):
            take=torch.cat([torch.arange(p),torch.arange(p+q*i,p+q*(i+1))]).to(e.device)
            x=data['inputs_embeds'][:,take]
            z=data['position_ids'][:,:,take]
            logits=e.model(inputs_embeds=x,position_ids=z,attention_mask=torch.ones(x.shape[:2],
                dtype=torch.long,device=e.device),use_cache=False).logits[0,-1].float().to(rd.head)
            checks.append(dict(i=i,top=int(logits.argmax())==raw[i],diff=float((y[i]-logits).abs().max())))
        a['checks']=checks
    return a

@torch.inference_mode()
def main():
    ids=parents()
    start=time.monotonic()
    panel=load_panel(ids[0])
    prior=read_jsonl(parent_file(ids[2],'board.jsonl'))
    e,rd=setup('7B',ids,WORDS)
    with (OUT/'prefix.jsonl').open('x') as f:
        for i,(r,b) in enumerate(zip(panel,prior,strict=True)):
            expired()
            features,images=encode(e,r,b,i==0)
            if i==0:
                t=base(e,images)
                visual=e.vi(t['pixels'],grid_thw=t['grid'])
                inp=t['emb'].clone()
                inp[t['ids'][0]==IMAGE_TOKEN]=visual
                mask=torch.ones_like(t['ids'])
                native=e.model(input_ids=t['ids'],pixel_values=t['pixels'],image_grid_thw=t['grid'],
                        attention_mask=mask,use_cache=False).logits[0,-1]
                replay=e.model(inputs_embeds=inp[None],position_ids=t['pos'][:,None],attention_mask=mask,
                        use_cache=False).logits[0,-1]
                assert torch.equal(native,replay)
            for tower,size in SETTINGS:
                for m in MODES:
                    a=infer(e,rd,t,features[tower],m,size,i==0 and m=='shared')
                    print(json.dumps(dict(ticket=r['ticket'],tower=tower,size=size,mode=m,**a),
                          allow_nan=False,separators=(',',':')),file=f)
            f.flush()
            print(i+1,len(panel),round(time.monotonic()-start,2),flush=True)
    save('summary.json',dict(inputs=ids,model='7B',n=len(panel),prompt=PROMPT,template=t['template'],
        words=WORDS,tokens=rd.ids,modes=MODES,settings=SETTINGS,native=tensor_hash(native),
        peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':main()
