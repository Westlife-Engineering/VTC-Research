"""NE02. Short, teacher-forced intervened histories at one target slot, no truth tokens."""
import json
import time
from bisect import bisect_left,bisect_right
from itertools import accumulate
import torch
from PIL import Image
from common import expired,OUT,parent_file,read_jsonl,save
from contrast.language import Sharded
from engine import tensor_hash
from multitask.panel import panel,rgb
from multitask.vqa import template,ABC
from multitask.grade import TASK
from multitask.read import SIDE
from scorecard import parents,read
from jointqa.message import prompts,permutation

CONTEXT=('own','swap','mask')
PREFIX=('old','rotate')
TASKS=('class','reason')
ORDER=('forward','reverse')
IMAGES=('real','gray')

def aligned(jobs):
    assert len(jobs)==16
    for j,r in enumerate(jobs):
        donor=jobs[(j+4)%16]
        assert donor['source']!=r['source']
        qs=r['questions']
        tasks=[TASK[q['task']] for q in qs]
        assert sorted(tasks)==sorted(['ad','class','describe','loc','reason'])
        idx={TASK[q['task']]:q for q in donor['questions']}
        yield r,donor,tasks,[idx[k] for k in tasks]

def histories(letters,counts,slot):
    assert len(letters)==len(counts) and 0<=slot<len(letters)
    assert all(l in ABC[:n] for l,n in zip(letters,counts))
    return dict(old=letters[:slot],rotate=[ABC[(ABC.index(l)+1)%n] for l,n in zip(letters[:slot],counts)])

def ranges(s,bodies,order,target):
    out=[]
    at=0
    for j,i in enumerate(permutation(len(bodies),order),1):
        header=f'{j}. '
        start=s.index(header+bodies[i],at)+len(header)
        at=start+len(bodies[i])
        if i==target:continue
        for line in bodies[i].splitlines(keepends=True):
            if line.startswith('Question: '):off=9
            elif line[:1] in ABC and line[1:3]=='. ':off=2
            else:off=0
            end=start+len(line.rstrip('\r\n'))
            if end>start+off:out.append((start+off,end))
            start+=len(line)
    return out

def erase(e,t,bodies,order,target):
    # Decode only the post-image region; locate every token touching non-target text.
    a=t['prefix']+t['n']
    tok=e.tokenizer
    seq=t['ids'][0,a:].tolist()
    def decode(xs):
        return tok.decode(xs,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    text=decode(seq)
    parts=[decode([i]) for i in seq]
    edges=[0,*accumulate(len(s) for s in parts)]
    if ''.join(parts)!=text:
        edges=[len(decode(seq[:k])) for k in range(len(seq)+1)]
    assert edges==sorted(edges) and edges[-1]==len(text)
    hide=set()
    for lo,hi in ranges(text,bodies,order,target):
        hide.update(range(bisect_right(edges,lo)-1,bisect_left(edges,hi)))
    mask,=tok.encode(' X',add_special_tokens=False)
    new=t['ids'].clone()
    new[0,[a+i for i in hide]]=mask
    assert bodies[target] in decode(new[0,a:].tolist()) and len(hide)>0
    return dict(t,ids=new,after=e.model.get_input_embeddings()(new[:,a:])),len(hide)

def simulate(e,t,v,prefix,tokens):
    data=e.assemble(t,v,torch.arange(196,device=e.device))
    pos=data['position_ids']
    last=pos[:,:,-1]
    mask=data['attention_mask']
    out=e.lm(inputs_embeds=data['inputs_embeds'],position_ids=pos,attention_mask=mask,use_cache=True)
    greedy=[]
    for j in range(len(prefix)+1):
        z=e.model.lm_head(out.last_hidden_state[:,-1].to(e.model.lm_head.weight.device)).float()[0]
        assert torch.isfinite(z).all()
        greedy.append(int(z.argmax()))
        if j==len(prefix):
            return dict(greedy=greedy,scores=z[tokens[int(j>0)]].tolist())
        mask=torch.cat([mask,mask.new_ones((1,1))],1)
        out=e.lm(input_ids=mask.new_tensor([[prefix[j]]]),position_ids=last[:,:,None]+j+1,
            attention_mask=mask,past_key_values=out.past_key_values,use_cache=True)

@torch.inference_mode()
def main():
    ids=parents()
    src=read(ids[2])
    assert src['inputs'][:2]==ids[:2] and src['model']=='7B'
    jobs=[r for r in panel(ids[0],'pilot') if r['status']=='abnormal']
    old={r['id']:r for r in read_jsonl(parent_file(ids[2],'records.jsonl'))}
    e=Sharded(read(ids[1])['source'])
    tokens=[[e.tokenizer.encode(s+k,add_special_tokens=False) for k in ABC] for s in ('',' ')]
    assert all(len(x)==1 for a in tokens for x in a)
    tokens=[[x[0] for x in a] for a in tokens]
    const=e.prepare(Image.new('RGB',(SIDE,SIDE),(128,)*3),SIDE,taps=(16,))
    tic=time.monotonic()
    count=0
    with (OUT/'target.jsonl').open('x') as f:
        for i,(r,donor,tasks,dqs) in enumerate(aligned(jobs)):
            expired()
            im=rgb(r).resize((SIDE,SIDE),Image.Resampling.BICUBIC)
            p=e.prepare(im,SIDE,taps=(16,))
            assert torch.equal(p['grid'],const['grid'])
            prev=old[r['id']]
            qs=r['questions']
            assert prev['questions']==[q['id'] for q in qs] and prev['image']==r['sha256']
            bodies=[q['prompt'] for q in qs]
            for order in ORDER:
                ix=permutation(len(qs),order)
                own=template(e,p,im,prompts(bodies,order)[0],i==0)
                assert prev['templates'][order]['hashes']==[own['template']]
                for goal in TASKS:
                    j=tasks.index(goal)
                    slot=ix.index(j)
                    other=[q['prompt'] if k!=j else bodies[k] for k,q in enumerate(dqs)]
                    mask,nmask=erase(e,own,bodies,order,j)
                    swapped=template(e,p,im,prompts(other,order)[0],i==0)
                    opts=dict(own=own,swap=swapped,mask=mask)
                    info={k:dict(text=t['text'],ids=tensor_hash(t['ids']),pos=tensor_hash(t['pos'])) for k,t in opts.items()}
                    assert info['own']['ids']!=info['mask']['ids'] and info['own']['pos']==info['mask']['pos']
                    for origin,rep in zip(IMAGES,(p,const)):
                        arm=prev['arms'][f'{origin}.{order}.full']
                        assert tensor_hash(rep['visual'])==arm['content']
                        u,=arm['answers']
                        letters=u['raw'].split()
                        assert [tokens[int(z>0)][ABC.index(l)] for z,l in enumerate(letters)]==u['tokens'][:-1]
                        hist=histories(letters,[len(qs[k]['options']) for k in ix],slot)
                        forced={k:[tokens[int(z>0)][ABC.index(l)] for z,l in enumerate(v)] for k,v in hist.items()}
                        result={}
                        for context in CONTEXT:
                            result[context]={}
                            for a in PREFIX:
                                if slot==0 and a=='rotate':
                                    result[context][a]=result[context]['old']
                                    continue
                                d=simulate(e,opts[context],rep['visual'],forced[a],tokens)
                                if context=='own' and a=='old':
                                    assert d['greedy']==u['tokens'][:slot+1]
                                    if slot==0:assert d['scores']==u['scores']
                                result[context][a]=d
                                count+=1
                        item=dict(id=r['id'],donor=donor['id'],origin=origin,target=goal,qid=qs[j]['id'],slot=slot,
                            order=order,source=r['source'],info=info,hidden=nmask,prefix=forced,result=result)
                        print(json.dumps(item,allow_nan=False,separators=(',',':')),file=f,flush=True)
            print(i+1,count,round(time.monotonic()-tic,3),flush=True)
    save('summary.json',dict(inputs=ids,n=16,targets=128,model='7B',side=SIDE,lock=e.lock,
        tokens=tokens,calls=count,peak=[torch.cuda.max_memory_allocated(k) for k in range(2)]))

if __name__=='__main__':
    main()
