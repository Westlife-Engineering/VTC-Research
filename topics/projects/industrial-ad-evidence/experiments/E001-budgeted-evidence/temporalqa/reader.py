"""ON01. Native temporal pairs versus splitting attention over frame-local spatial pairs."""
import torch
from engine import tensor_hash
from revisitqa.anchor import paired
from temporalqa.design import mean_frames,questions,pixel_digest,CAP,WORDS,WIDTH

def message(e,ims,video,body):
    head=[dict(type='video',video=ims)] if video else [dict(type='image',image=x) for x in ims]
    return e.processor.apply_chat_template([dict(role='user',content=head+[dict(type='text',text=body)])],
                tokenize=False,add_generation_prompt=True,add_vision_id=False)

def prepare(e,frames,arm,verify):
    single=arm=='single'
    video=arm not in ('single','images')
    if arm=='split':ims=[x for x in frames for _ in range(2)]
    elif arm=='blur':ims=mean_frames(frames)
    else:ims=frames
    fps=len(ims)/2 if video else None
    opts=dict(videos=[ims],fps=fps) if video else dict(images=ims)
    config=e.model.config
    token=config.video_token_id if video else config.image_token_id
    grid='video_grid_thw' if video else 'image_grid_thw'
    value='pixel_values_videos' if video else 'pixel_values'
    text=message(e,ims,video,questions(None if single else 0)[0])
    enc=e.processor(text=[text],return_tensors='pt',**opts)
    inputs={grid:enc[grid].to(e.device),value:enc[value].to(e.device,torch.half)}
    if video:
        seconds=torch.as_tensor(enc['second_per_grid_ts']).flatten().tolist()
        assert seconds==[2/fps] and config.vision_config.tokens_per_second==2
        inputs['second_per_grid_ts']=seconds
    steps=len(ims)//2 if video else len(ims)
    assert inputs[grid].tolist()==([[steps,28,28]] if video else [[1,28,28]]*steps)
    pix=inputs[value]
    assert pix.shape==(steps*784,1176) and config.vision_config.temporal_patch_size==2
    # The processor must pack the original order without temporal subsampling.
    if verify:
        by_frame=pix.view(steps,784,3,2,14,14)
        for i,x in enumerate(ims):
            a=e.inputs(x,392)['pixels'].view(784,3,2,14,14)
            assert torch.equal(a[:,:,0],by_frame[i//2 if video else i,:, :,i%2 if video else 0])
    v=e.vi(pix,grid_thw=inputs[grid])
    assert tuple(v.shape)==(196*steps,e.width) and torch.isfinite(v).all()
    p=dict(inputs=inputs,visual=v,video=video,token=token,ims=ims,steps=steps,
           native_ids=enc['input_ids'].to(e.device),opts=opts)
    return p

def language(e,p,q,verify):
    video=p['video']
    text=message(e,p['ims'],video,q)
    raw=e.tokenizer.encode(text,add_special_tokens=False)
    for word in WORDS:
        assert raw+e.tokenizer.encode(word,add_special_tokens=False)==e.tokenizer.encode(text+word,add_special_tokens=False)
    n=196*p['steps'] if video else 196
    assert raw.count(p['token'])==(1 if video else p['steps'])
    ids=torch.tensor([[k for k in raw for _ in range(n if k==p['token'] else 1)]],device=e.device)
    mask=torch.ones_like(ids)
    if verify:
        actual=e.processor(text=[text],return_tensors='pt',**p['opts'])
        assert torch.equal(ids.cpu(),actual['input_ids']) and actual['attention_mask'].all()
    kw={k:v for k,v in p['inputs'].items() if not k.startswith('pixel')}
    pos=e.model.get_rope_index(ids,attention_mask=mask,**kw)[0]
    loc=(ids[0]==p['token']).nonzero().flatten()
    assert len(loc)==196*p['steps']
    spans=pos[:,0,loc].view(3,p['steps'],196)
    g=torch.arange(196,device=e.device)
    if video:
        base=spans[0,0,0]
        time=torch.arange(p['steps'],device=e.device)*(2 if p['steps']==2 else 1)
        assert torch.equal(spans[0],base+time[:,None].expand(-1,196))
        assert torch.equal(spans[1],base+(g//14).expand(p['steps'],-1))
        assert torch.equal(spans[2],base+(g%14).expand(p['steps'],-1))
    return dict(ids=ids,mask=mask,pos=pos,loc=loc)

def reduction(v):
    keep=[];vals=[]
    for j,part in enumerate(v.view(4,196,-1)):
        name,x,ix=next(paired(part,v.new_zeros(196)))
        assert name=='mean2' and len(ix)==98
        keep.append(ix+j*196);vals.append(x)
    return torch.cat(vals),torch.cat(keep)

def assemble(e,t,p,v,ix,tied):
    ids=t['ids'];loc=t['loc']
    kept=ids[0]!=p['token']
    kept[loc[ix]]=True
    k=kept.nonzero().flatten()
    b=e.model.get_input_embeddings()(ids)[:,k].clone()
    pos=t['pos'][:,:,k].clone()
    dst=torch.searchsorted(k,loc[ix])
    assert torch.equal(k[dst],loc[ix])
    if tied:
        assert len(ix)==392 and p['steps']==4
        pos[0,0,dst]=t['pos'][0,0,loc[0]]+2*(ix//392)
        assert torch.equal(pos[1:],t['pos'][1:,:,k])
    b[0,dst]=v
    assert torch.equal(pos[:,:,~(ids[0,k]==p['token'])],t['pos'][:,:,ids[0]!=p['token']])
    return dict(bare=b,mask=t['mask'][:,k],pos=pos,text=len(k),keep=k)

def run_batch(rd,ts):
    # All rows of a batch decode at the same next absolute text position.
    assert 1<=len(ts)<=2
    return rd.run(None,ts,ts[0]['bare'][0,:0],ts[0]['keep'][:0],'text',cap=CAP)

def check(e,rd,p,t,b,y,native):
    z=e.model(inputs_embeds=b['bare'],attention_mask=b['mask'],position_ids=b['pos'],
              use_cache=False).logits[0,-1].to(rd.head).float()
    info=dict(top=int(z.argmax())==y['tokens'][0],err=float((z[rd.letter]-z.new_tensor(y['scores'])).abs().max()))
    assert info['err']<.25
    if native:
        args=dict(input_ids=t['ids'],attention_mask=t['mask'],**p['inputs'])
        direct=e.model(**args,use_cache=False).logits[0,-1].to(rd.head).float()
        assert torch.equal(z,direct)
        path=e.model.generate(**args,do_sample=False,repetition_penalty=1.,max_new_tokens=CAP,use_cache=True)
        full=path[0,t['ids'].shape[1]:].tolist()
        assert run_batch(rd,[b])[0]['tokens']==full
        info.update(native=True,path_same=full==y['tokens'])
    return info

def read_one(e,rd,frames,mode,verify,tests):
    p=prepare(e,frames,mode,verify)
    step=p['steps']
    positions=[None] if mode=='single' else list(range(4))
    templates=[[language(e,p,q,verify and not (i or j)) for j,q in enumerate(questions(i))] for i in positions]
    assert torch.equal(p['native_ids'],templates[0][0]['ids'])
    pix=next(v for k,v in p['inputs'].items() if k.startswith('pixel'))
    result={}
    for arm in (('split','space','tied') if mode=='split' else (mode,)):
        if arm in ('space','tied'):v,ix=reduction(p['visual'])
        else:v=p['visual'];ix=torch.arange(len(v),device=e.device)
        assert len(ix)==WIDTH.get(arm,196)
        answers=[[] for _ in positions];text=[];sig=[]
        for task in range(3):
            batch=[assemble(e,tr[task],p,v,ix,arm=='tied') for tr in templates]
            m=batch[0]
            assert all(torch.equal(x['pos'],m['pos']) for x in batch)
            token_slots=templates[0][task]['ids'][0,m['keep']]==p['token']
            if not task:
                times=m['pos'][0,0,token_slots].view(step,-1)[:,0]
                times=(times-times[0]).tolist()
            text.append(m['text']-len(ix))
            sig.append(dict(pos=tensor_hash(m['pos']),nonvisual=tensor_hash(m['pos'][:,:,~token_slots])))
            for j in range(0,len(batch),2):
                a=run_batch(rd,batch[j:j+2])
                for u,x in enumerate(a):answers[j+u].append(x)
            if verify and task==0:
                tests.append(dict(arm=arm,**check(e,rd,p,templates[0][0],m,answers[0][0],arm==mode)))
        result[arm]=dict(rgb=pixel_digest(p['ims']),pixels=tensor_hash(pix),grid=step,
                        fps=p['opts'].get('fps'),times=times,visual=tensor_hash(v),rows=len(ix),
                        text=text,sig=sig,answers=answers)
    return result
