"""MG01. Run identical orders on sealed notes or on original visual rows."""
import time
import numpy as np
import torch
from common import OUT,expired,save,sha
from engine import Engine
from scorecard import parents,read
from workorder.notes import fetch,FORBID
from workorder.gold import answer,order,text_read,WORDS

def factual(note,word):
    return 'Observation: '+note+'\nWhich feature does the observation suggest more strongly?\nA. '+WORDS[word]+'\nB. '+WORDS[1-word]+'\nAnswer A or B only.'

def fact_check(e,observation):
    out=[]
    for word in range(2):
        text=factual(observation,word)
        prompt=e.processor.apply_chat_template([{'role':'user','content':[dict(type='text',text=text)]}],
                     tokenize=False,add_generation_prompt=True)
        ids=e.tokenizer.encode(prompt,add_special_tokens=False)
        for w,k in [('A',32),('B',33)]:
            assert e.tokenizer.encode(prompt+w,add_special_tokens=False)==ids+[k]
        t=torch.tensor([ids],device=e.device)
        a=e.model(input_ids=t,attention_mask=torch.ones_like(t),use_cache=False).logits[0,-1].float()
        out.append([float(a[32]),float(a[33]),int(a.argmax()),len(ids)])
    return out

@torch.inference_mode()
def main():
    par=parents()
    assert read(par[7])['direct']==8
    raw=read(par[8],'notes.json')
    rows=fetch()
    assert len(raw)==len(rows)==24
    e=Engine()
    seq=[]; checks=[]; start=time.monotonic()
    for j,(info,(key,p,other,im,sel)) in enumerate(zip(raw,rows,strict=True)):
        expired()
        assert key==info['id'] and other==info['other'] and info['pixels']==sha(im.tobytes()) and info['hot']==sel.tolist()
        note=info['note']
        assert len(note.split())<=12 and not FORBID.search(note)
        if not note: assert info['blocked']
        cmd=[]
        q=e.prepare(im,224,prompt=order(0,0))
        for work in range(2):
            for reverse in range(2):
                desc=order(work,reverse)
                t=e.inputs(im,224,prompt=desc)
                assert torch.equal(q['pixels'],t['pixels']) and t['prefix']==q['prefix']
                pos=e.model.get_rope_index(t['ids'],t['grid'],attention_mask=t['mask'])[0]
                b=e.model.get_input_embeddings()(t['ids'])
                ctx=dict(t,pos=pos,before=b[:,:t['prefix']],after=b[:,t['prefix']+64:])
                values=[]
                for k,idx in enumerate((np.arange(64),sel)):
                    ix=torch.as_tensor(idx,device=e.device)
                    z=e.assemble(ctx,q['visual'][ix],ix)
                    a=e.model(**z).logits
                    if not j and not k:
                        c=e.model(input_ids=t['ids'],attention_mask=t['mask'],pixel_values=t['pixels'],image_grid_thw=t['grid'],
                                  use_cache=False).logits
                        assert torch.equal(c[0,-1],a[0,-1])
                        checks.append(True)
                    values.append(answer(e,a)+[z['inputs_embeds'].shape[1]])
                sent=order(work,reverse,note) if note else order(work,reverse,'The surface was observed.')
                values.append(text_read(e,sent))
                cmd.append(values)
        seq.append(dict(id=key,answer=cmd,fact=fact_check(e,note) if note else []))
        print(j+1,round(time.monotonic()-start,2),flush=True)
    save('answers.json',seq)
    save('summary.json',dict(inputs=par,n=len(seq),checks=checks,answers=['full','hot','note'],
                             seconds=time.monotonic()-start))

if __name__=='__main__':
    main()
