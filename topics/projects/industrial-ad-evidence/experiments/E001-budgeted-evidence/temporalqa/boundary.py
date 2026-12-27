"""ON02. Replay native endpoints and separate inner separators, visual offsets, and text gap."""
import json,sys,time
import torch
from common import expired,save,OUT,sha
from engine import tensor_hash
from fruitqa.read import setup
from scorecard import parents,read
from temporalqa.design import WORDS,questions,CAP
from temporalqa.freeze import image,restore
from temporalqa.layout import VARIANTS,layout
from temporalqa.reader import prepare,language,reduction,run_batch

def scene(e,frames,first):
    p=prepare(e,frames,'images',first)
    forms=[[language(e,p,q,first and i==0 and j==0) for j,q in enumerate(questions(i))] for i in range(4)]
    emb=e.model.get_input_embeddings()
    blank,=e.tokenizer.encode(' ',add_special_tokens=False)
    assert e.tokenizer.decode([blank])==' '
    for i in range(4):
        for j,t in enumerate(forms[i]):
            t['embed']=emb(t['ids'])
            t['space']=emb(t['ids'].new_tensor([blank]))[0]
            loc=t['loc'].view(4,196)
            assert (t['ids'][0,loc[:,0]-1]==e.model.config.vision_start_token_id).all()
            assert (t['ids'][0,loc[:,-1]+1]==151653).all()
    return p['visual'],forms,blank

def condition(rd,templates,arm,visual,ix):
    result=[[] for _ in range(4)]
    sig=[];text=[]
    for j in range(3):
        t=templates[0][j]
        idx,pos,isvisual,isblank=layout(t,arm,ix)
        batch=[]
        assert int(isvisual.sum())==len(visual)==len(ix)
        for i in range(4):
            u=templates[i][j]
            assert torch.equal(t['pos'],u['pos']) and torch.equal(t['loc'],u['loc'])
            x=u['embed'][:,idx].clone()
            x[0,isvisual]=visual
            if isblank.any():
                x[0,isblank]=u['space']
            assert torch.equal(x[0,isvisual],visual)
            batch.append(dict(text=len(idx),bare=x,mask=u['mask'][:,idx],pos=pos,keep=idx))
        text.append(len(idx)-len(ix))
        sig.append(dict(pos=tensor_hash(pos),nonvisual=tensor_hash(pos[:,:,~isvisual]),
                        visual=tensor_hash(pos[:,:,isvisual]),body=tensor_hash(batch[0]['bare'][0,~isvisual])))
        for k in (0,2):
            ans=run_batch(rd,batch[k:k+2])
            for h,a in enumerate(ans):result[k+h].append(a)
    return dict(sig=sig,text=text,answers=result,rows=len(ix))

def check(new,old):
    assert new['text']==old['text'] and new['rows']==old['rows']
    assert all(a[k]==v for a,b in zip(new['sig'],old['sig'],strict=True) for k,v in b.items())
    pairs=[(a,b) for x,y in zip(new['answers'],old['answers'],strict=True) for a,b in zip(x,y,strict=True)]
    assert len(pairs)==12
    return dict(n=len(pairs),paths=sum(a['tokens']==b['tokens'] for a,b in pairs),
                exact=sum(a==b for a,b in pairs),
                max_error=max(abs(z-w) for a,b in pairs for z,w in zip(a['scores'],b['scores'],strict=True)))

@torch.inference_mode()
def main():
    ids=parents()
    mode,=sys.argv[1:]
    if mode=='pilot':
        arms=tuple(VARIANTS)
        width=784
    else:
        from temporalqa.transfer import TRANSFER
        assert mode=='transfer'
        arms=TRANSFER
        width=392
    part='pilot' if mode=='pilot' else 'rest'
    assert read(ids[2])['part']==part and read(ids[2])['inputs'][0]==ids[0]
    jobs=[r for r in restore(ids[0],'queries') if (r['block']==0)==(part=='pilot')]
    prior=restore(ids[2],'orders')
    assert [r['key'] for r in jobs]==[r['key'] for r in prior]
    e,rd=setup('7B',ids,WORDS)
    cache={};tic=time.monotonic()
    path=OUT/'decisions.jsonl'
    with path.open('x') as f:
        for j,(r,prev) in enumerate(zip(jobs,prior)):
            expired()
            for z in r['frames']:
                if z['ticket'] not in cache:cache[z['ticket']]=image(z)
            frames=[cache[z['ticket']] for z in r['frames']]
            v,templates,blank=scene(e,frames,j==0)
            old=prev['arms']
            h=tensor_hash(v)
            assert h==old['split']['visual']==old['images']['visual']
            if width==784:ix=torch.arange(width,device=e.device)
            else:
                v,ix=reduction(v)
                assert tensor_hash(v)==old['space']['visual']
            checks={};out={}
            for a in arms:
                out[a]=condition(rd,templates,a,v,ix)
                if a=='split' or (a=='images' and width==784):
                    checks[a]=check(out[a],old[a if width==784 else 'space'])
            print(json.dumps(dict(key=r['key'],arms=out,pre=h,visual=tensor_hash(v),checks=checks),
                         allow_nan=False,separators=(',',':')),file=f,flush=True)
            print(j+1,len(jobs),rd.calls,round(time.monotonic()-tic,2),checks,flush=True)
    save('summary.json',dict(inputs=ids,part=part,decisions=sha(path.read_bytes()),arms=arms,width=width,
           blank=blank,tokens=rd.ids,words=WORDS,cap=CAP,calls=rd.calls,
           peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':main()
