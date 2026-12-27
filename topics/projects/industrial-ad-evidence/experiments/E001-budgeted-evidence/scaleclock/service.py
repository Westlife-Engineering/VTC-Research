"""NJ01. Real request path, no tensor hash or parent results access in request()."""
import os,random
from pathlib import Path
import torch
from PIL import Image
from common import OUT,sha,save
from engine import IMAGE_TOKEN
from multitask.vqa import turns
from scaleclock.overflow import guarded

PLAN='2c40c34dfa150ab88d5c455aa7da279da22363e8da35cc031bcce99352e4180e'
CONFIGS={'196n':(196,49),'392m49':(392,49),'392n':(392,196),
         '784m49':(784,49),'784m196':(784,196),'784n':(784,784)}
MODES=('ad','all')

def lock_plan():
    b=(Path(os.environ['IED_EXP'])/'results/scaleclock/PLAN.md').read_bytes()
    assert sha(b)==PLAN
    (OUT/'scaleclock-plan.md').write_bytes(b)

def stages(arms):
    paths=[(a,m) for a in arms for m in MODES]
    for i in range(10):
        for j in range(len(paths)):yield ('warm',i,*paths[(j+i)%len(paths)])
    for seed in (20261227,20261228):
        gen=random.Random(seed)
        order=list(paths)
        gen.shuffle(order)
        indices=list(range(24))
        gen.shuffle(indices)
        seq=[(i,*order[(t+j)%len(order)]) for t,i in enumerate(indices) for j in range(len(order))]
        for phase,events in [('f',seq),('r',reversed(seq))]:
            for event in events:yield (phase+str(seed-20261226),*event)

def choose(qs,mode):
    assert mode in MODES
    if mode=='all':return qs
    return [qs[0]]

def compress(v,side,count):
    n=side//28
    k=int(count**.5)
    assert n%k==0 and k*k==count and len(v)==n*n
    ids=torch.arange(n*n,device=v.device)
    if k==n:return v,ids
    d=n//k
    groups=ids.view(k,d,k,d).transpose(1,2).reshape(count,d*d)
    return v[groups].float().mean(1).half(),groups[:,0]

def build(e,im,grid,n,words):
    msg=e.processor.apply_chat_template(turns(im,words),tokenize=False,add_generation_prompt=True,add_vision_id=False)
    raw=e.tokenizer.encode(msg,add_special_tokens=False)
    pre=raw.index(IMAGE_TOKEN)
    ids=torch.tensor([raw[:pre]+[IMAGE_TOKEN]*n+raw[pre+1:]],device=e.device)
    mask=torch.ones_like(ids)
    pos=e.model.get_rope_index(ids,grid,attention_mask=mask)[0]
    emb=e.model.get_input_embeddings()(ids)
    return dict(ids=ids,mask=mask,pos=pos,text=len(raw)-1,n=n,prefix=pre,before=emb[:,:pre],after=emb[:,pre+n:])

def encode(e,image,arm,bodies):
    side,count=CONFIGS[arm]
    im=image.resize((side,side),Image.Resampling.BICUBIC)
    batch=e.processor.image_processor(images=[im],return_tensors='pt')
    grid=batch['image_grid_thw'].to(e.device)
    px=batch['pixel_values'].to(e.device,torch.float16)
    v=e.vi(px,grid_thw=grid)
    v,repair=guarded(e,px,grid,side,v)
    x,g=compress(v,side,count)
    ts=[build(e,im,grid,len(v),s) for s in bodies]
    return dict(side=side,pixels=px,grid=grid,n=len(v),visual=v,repair=repair),x,g,ts,im

def generate(e,x,g,ts):
    # Same packing and cache updates as multitask.vqa.Answer without letter diagnostics.
    b=len(ts)
    n=len(g)+max(t['text'] for t in ts)
    state=x.new_zeros((b,n,e.width))
    pos=torch.zeros((3,b,n),device=e.device,dtype=torch.long)
    mask=torch.zeros((b,n),device=e.device,dtype=torch.long)
    for i,t in enumerate(ts):
        packet=e.assemble(t,x,g)
        h=t['text']+len(g)
        state[i,:h]=packet['inputs_embeds'][0]
        pos[:,i,:h]=packet['position_ids'][:,0]
        mask[i,:h]=1
    seq=torch.arange(b,device=e.device)
    end=mask.sum(1)-1
    last=pos[:,seq,end]
    out=e.lm(inputs_embeds=state,position_ids=pos,attention_mask=mask,use_cache=True)
    z=e.model.lm_head(out.last_hidden_state[seq,end]).float()
    paths=[[] for t in ts]
    finished=set()
    for step in range(8):
        if not torch.isfinite(z).all():raise FloatingPointError('nonfinite logits')
        nxt=z.argmax(-1)
        for i,v in enumerate(nxt.tolist()):
            if i in finished:continue
            paths[i].append(v)
            if v in (151643,151645):finished.add(i)
        if len(finished)==b or step==7:break
        mask=torch.cat([mask,mask.new_ones((b,1))],1)
        out=e.lm(input_ids=nxt[:,None],position_ids=last[:,:,None]+step+1,attention_mask=mask,
                 past_key_values=out.past_key_values,use_cache=True)
        z=e.model.lm_head(out.last_hidden_state[:,-1]).float()
    return dict(tokens=paths,raw=[e.tokenizer.decode(v,skip_special_tokens=True) for v in paths],
                text=[t['text'] for t in ts],k=len(g),calls=step+1)

def request(e,image,arm,bodies):
    p,x,g,ts,im=encode(e,image,arm,bodies)
    return dict(generate(e,x,g,ts),repair=p["repair"])

def peak():
    return dict(peak_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20)

def oom(i,arm,mode):
    save('oom.json',dict(i=i,arm=arm,mode=mode,**peak()))
