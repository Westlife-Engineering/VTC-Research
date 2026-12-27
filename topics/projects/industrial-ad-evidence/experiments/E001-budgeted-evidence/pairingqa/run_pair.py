"""MW01. All image/answer orders retain native coordinates, including controlled duplicates."""
import json,sys,time
import torch
from PIL import Image
from common import OUT,expired,parent_file,read_jsonl,save,sha
from contrast.language import Sharded
from engine import IMAGE_TOKEN,tensor_hash
from identical.freeze import restore
from multitask.panel import rgb
from multitask.precision import recover
from multitask.vqa import Answer
from pairingqa.design import ARMS,SETUPS,derive,question,turns
from scorecard import read,parents

def encode(e,r,old):
    im=rgb(r).resize((392,392),Image.Resampling.BICUBIC)
    p=e.prepare(im,392,taps=(16,))
    assert recover(e,p)==old['repair'] and r['sha256']==old['image']
    p['im']=im
    a=torch.arange(196,device=e.device)
    grid=a.view(7,2,7,2).transpose(1,2).reshape(49,4)
    p['full']=p['visual'],a
    p['mean']=p['visual'][grid].float().mean(1).half(),grid[:,0]
    for arm in ARMS:
        assert tensor_hash(p[arm][0])==old['arms'][arm]['content']
        assert p[arm][1].tolist()==old['arms'][arm]['selected']
    return p

def render(e,images,body,mapping=False,make_turns=turns):
    # The actual processor sees every prompt, including the zero-information duplicated inputs.
    ims=[r['im'] for r in images]
    text=e.processor.apply_chat_template(make_turns(ims,body,mapping),tokenize=False,add_generation_prompt=True,add_vision_id=False)
    raw=e.tokenizer.encode(text,add_special_tokens=False)
    assert raw.count(IMAGE_TOKEN)==len(ims)
    for a in 'AB':
        letter,=e.tokenizer.encode(a,add_special_tokens=False)
        assert e.tokenizer.encode(text+a,add_special_tokens=False)==raw+[letter]
    pack=e.processor(text=[text],images=ims,return_tensors='pt')
    ids=pack['input_ids'].to(e.device)
    assert ids[0].tolist()==[u for u in raw for _ in range(196 if u==IMAGE_TOKEN else 1)]
    mask=pack['attention_mask'].to(e.device)
    grid=pack['image_grid_thw'].to(e.device)
    assert mask.all() and torch.equal(grid,torch.cat([p['grid'] for p in images]))
    pixels=torch.cat([p['pixels'] for p in images])
    assert torch.equal(pack['pixel_values'].to(e.device,torch.half),pixels)
    ix=(ids[0]==IMAGE_TOKEN).nonzero().flatten().reshape(len(ims),196)
    pos=e.model.get_rope_index(ids,grid,attention_mask=mask)[0]
    a=torch.arange(196,device=e.device)
    for span in ix:
        assert torch.equal(span,a+span[0]) and ids[0,span[0]-1]==151652 and ids[0,span[-1]+1]==151653
        assert torch.equal(pos[:,0,span],pos[0,0,span[0]]+torch.stack((a*0,a//14,a%14)))
    return dict(ids=ids,mask=mask,grid=grid,pixels=pixels,ix=ix,pos=pos,text=len(raw)-len(images),
                embedding=e.model.get_input_embeddings()(ids),text_hash=sha(text.encode()))

def compress(t,images,arm):
    mask=t['ids'][0]!=IMAGE_TOKEN
    for i,p in enumerate(images):
        mask[t['ix'][i,p[arm][1]]]=True
    keep=mask.nonzero().flatten()
    pos=t['pos'][:,:,keep]
    v=t['embedding'][:,keep].clone()
    for i,p in enumerate(images):
        x,g=p[arm]
        slots=torch.searchsorted(keep,t['ix'][i,g])
        assert torch.equal(keep[slots],t['ix'][i,g])
        assert torch.equal(pos[:,:,slots],t['pos'][:,:,t['ix'][i,g]])
        v[0,slots]=x
    assert len(keep)==t['text']+sum(len(p[arm][1]) for p in images)
    return dict(bare=v,mask=t['mask'][:,keep],pos=pos,text=len(keep),keep=keep)

def decode(rd,ts):
    return rd.run(None,ts,ts[0]['bare'][0,:0],ts[0]['keep'][:0],'text',cap=8)

def check(e,rd,t,b,y,native):
    def replay(x):
        return e.model(inputs_embeds=x,attention_mask=b['mask'],position_ids=b['pos'],
                  use_cache=False).logits[0,-1].to(rd.head).float()
    a=replay(b['bare'])
    z=dict(top=int(a.argmax())==y['tokens'][0],
           err=float((a[rd.letter[:2]]-a.new_tensor(y['scores'][:2])).abs().max()))
    if native:
        vis=e.vi(t['pixels'],grid_thw=t['grid'])
        x=b['bare'].clone()
        slots=t['ix'].flatten()
        z['split_vis_diff']=float((x[0,slots].float()-vis.float()).abs().max())
        x[0,slots]=vis
        direct=e.model(input_ids=t['ids'],attention_mask=t['mask'],image_grid_thw=t['grid'],
                       pixel_values=t['pixels'],use_cache=False).logits[0,-1].to(rd.head).float()
        assert torch.equal(direct,replay(x))
        answer=decode(rd,[dict(b,bare=x)])[0]
        path=e.model.generate(input_ids=t['ids'],attention_mask=t['mask'],image_grid_thw=t['grid'],
                     pixel_values=t['pixels'],do_sample=False,repetition_penalty=1.,max_new_tokens=8,use_cache=True)
        assert answer['tokens']==path[0,t['ids'].shape[1]:].tolist()
        z.update(native=True,split_logit_diff=float((a-direct).abs().max()),native_tokens=answer['tokens'])
    return z

@torch.inference_mode()
def main():
    ids=parents()
    prior=read(ids[3])
    part=sys.argv[1]
    assert prior['frozen']==ids[2] and prior['part']==part and prior['model']=='7B'
    jobs=restore(ids[2],part)
    old=read_jsonl(parent_file(ids[3],'cases.jsonl'))
    e=Sharded(read(ids[1])['source'])
    rd=Answer(e)
    assert prior['tokens']==rd.ids
    checks=[];start=time.monotonic()
    with (OUT/'pairs.jsonl').open('x') as f:
        for i,((d,rs),ref) in enumerate(zip(jobs,old,strict=True)):
            expired()
            assert d['uid']==ref['uid']
            stem,words=derive(d,rs)
            p={k:encode(e,r,z) for k,r,z in zip('XY',rs,ref['cases'],strict=True)}
            record=dict(uid=d['uid'],questions=d['questions'],visual=[tensor_hash(p[c]['visual']) for c in 'XY'],cases={})
            signatures={}
            for key in SETUPS:
                images=[p[c] for c in key]
                ts=[render(e,images,question(stem,words,k)) for k in [0,1]]
                cases={}
                for arm in ARMS:
                    batch=[compress(t,images,arm) for t in ts]
                    sig=[dict(prompt=t['text_hash'],ids=tensor_hash(t['ids']),pos=tensor_hash(b['pos']),
                             text=t['text'],n=b['text']) for t,b in zip(ts,batch)]
                    assert sig==signatures.setdefault((len(key),arm),sig)
                    ans=decode(rd,batch)
                    if not i:
                        for k,(t,b,y) in enumerate(zip(ts,batch,ans)):
                            audit=check(e,rd,t,b,y,arm=='full' and key in ('X','XY') and k==0)
                            checks.append(dict(case=key,arm=arm,k=k,**audit))
                    cases[arm]=dict(signatures=sig,answers=ans)
                record['cases'][key]=cases
            print(json.dumps(record,allow_nan=False),file=f,flush=True)
            if i%4==0:print(i+1,len(jobs),round(time.monotonic()-start,2),flush=True)
    save('summary.json',dict(inputs=ids,panel=ids[2],model='7B',lock=e.lock,tokens=rd.ids,n=len(jobs),part=part,
               arms=ARMS,keys=SETUPS,checks=checks,calls=rd.calls,cap=8,side=392))
if __name__=='__main__':main()
