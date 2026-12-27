"""MG01. Synthetic instruction check with no images or production-policy claims."""
import numpy as np
import torch
from common import save
from engine import Engine
from scorecard import parents,table

WORDS=('pit','scratch')
TEMPLATES=('The surface shows a pit.','The surface shows a scratch.',
           'A small round depression is visible on the surface.',
           'A thin linear groove is visible on the surface.',
           'The surface was observed.')

def order(inspect,swap,note=None):
    clauses=[]
    for index in (swap,1-swap):
        action='send the part for reinspection' if index==inspect else 'release the part'
        clauses.append('If there is a '+WORDS[index]+', '+action+'.')
    fact=('Observation: '+note+'\n') if note is not None else ''
    return fact+'Work order:\n'+'\n'.join(clauses)+'\nDoes this part require reinspection? Answer Yes or No only.'

def answer(e,logits):
    v=logits[0,-1].float()
    assert torch.isfinite(v).all()
    return [float(v[9454]),float(v[2753]),int(v.argmax())]

def text_read(e,text):
    prompt=e.processor.apply_chat_template([{'role':'user','content':[dict(type='text',text=text)]}],
                 tokenize=False,add_generation_prompt=True)
    t=e.tokenizer
    ids=t.encode(prompt,add_special_tokens=False)
    for w,k in [('Yes',9454),('No',2753)]:
        assert t.encode(prompt+w,add_special_tokens=False)==ids+[k]
    inputs=torch.tensor([ids],device=e.device)
    z=e.model(input_ids=inputs,attention_mask=torch.ones_like(inputs),use_cache=False).logits
    return answer(e,z)+[len(ids)]

@torch.inference_mode()
def main():
    e=Engine()
    out=[]; z=[]
    for i,note in enumerate(TEMPLATES):
        y=[]
        for work in range(2):
            for swap in range(2):
                data=text_read(e,order(work,swap,note))
                y.append(data)
                q=data[0]-data[1]
                truth=work==i%2
                out.append(dict(note=i,inspect=work,swap=swap,yes=int(truth) if i<4 else '',gap=q,
                                first=data[2],ok=int(data[2]==(9454 if truth else 2753)) if i<4 else '',length=data[3]))
        z.append(y)
    x=np.array(z)
    table('gold.csv',out)
    save('summary.json',dict(inputs=parents(),notes=TEMPLATES,values=z,
          direct=int(sum(r['ok'] for r in out[:8])),definition=int(sum(r['ok'] for r in out[8:16])),
          valid=int(np.isin(x[:,:,2],[9454,2753]).sum())))

if __name__=='__main__':
    main()
