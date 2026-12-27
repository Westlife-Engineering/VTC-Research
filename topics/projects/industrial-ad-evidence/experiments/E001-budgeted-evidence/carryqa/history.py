"""MP01. Real first-turn generations as forced assistant history under either visual input."""
import sys,json,time
import torch
from carryqa.opportunity import PAIRS
from common import expired,save,OUT,parent_file,read_jsonl,sha
from engine import Engine,IMAGE_TOKEN,tensor_hash
from multitask.panel import rgb,panel
from multitask.grade import TASK
from multitask.precision import recover
from multitask.vqa import ABC,ANSWER,QUESTION,turns,template,parse,Answer
from scorecard import read,parents

NAMES=('full_raw','mean_raw','full_code','mean_code','full_swap','mean_swap')


def swap(q,a,b):
    opts=q['options'].copy()
    def body():
        return ''.join(f'{ABC[i]}. {s}\n' for i,s in enumerate(opts))
    old=body()
    assert q['prompt'].endswith(old)
    i,j=ABC.index(a),ABC.index(b)
    opts[i],opts[j]=opts[j],opts[i]
    return q['prompt'][:-len(old)]+body()


def messages(e,p,im,prev,ans,current,check=False):
    msgs=turns(im,prev)+[dict(role='assistant',content=ans),
              dict(role='user',content=[dict(type='text',text=ANSWER+QUESTION+current)])]
    def format_turns(turn):
        return e.processor.apply_chat_template(turn,tokenize=False,add_generation_prompt=True,add_vision_id=False)
    txt=format_turns(msgs)
    assert txt.startswith(format_turns(msgs[:1])+ans+'<|im_end|>') and txt.count('<|image_pad|>')==1
    def encode(t):
        return e.tokenizer.encode(t,add_special_tokens=False)
    raw=encode(txt)
    pre=raw.index(IMAGE_TOKEN)
    n=p['n']
    packed=raw[:pre]+[IMAGE_TOKEN]*n+raw[pre+1:]
    ids=torch.tensor([packed],device=e.device)
    mask=torch.ones_like(ids)
    if check:
        batch=e.processor(text=[txt],images=[im],return_tensors='pt')
        assert batch['input_ids'][0].tolist()==packed
        assert torch.equal(batch['pixel_values'].to(e.device,torch.half),p['pixels'])
        assert torch.equal(batch['image_grid_thw'].to(e.device),p['grid'])
        for w in ABC:
            assert encode(txt+w)==raw+encode(w) and len(encode(w))==1
    pos=e.model.get_rope_index(ids,p['grid'],attention_mask=mask)[0]
    emb=e.model.get_input_embeddings()(ids)
    return dict(ids=ids,mask=mask,pos=pos,text=len(raw)-1,n=n,prefix=pre,before=emb[:,:pre].clone(),
                after=emb[:,pre+n:].clone(),template=sha(txt.encode()))


def prompts(e,p,im,prev,raw,nextq,check):
    codes=[parse(z,len(prev['options'])) for z in raw]
    assert all(codes)
    rotated=swap(prev,*codes)
    seq=[]
    for j,ans in enumerate(raw+codes+codes):
        a=prev['prompt'] if j<4 else rotated
        seq.append(messages(e,p,im,a,ans,nextq['prompt'],check and j==0))
    assert len(set(t['text'] for t in seq[2:]))==1
    # Exactly one changed assistant token within each option order (or equality).
    for u,v in [(2,3),(4,5)]:
        assert int((seq[u]['ids']!=seq[v]['ids']).sum())==int(codes[0]!=codes[1])
        assert torch.equal(seq[u]['pos'],seq[v]['pos'])
    return seq


@torch.inference_mode()
def main():
    mode=sys.argv[1]
    subset=sys.argv[2] if len(sys.argv)>2 else 'all'
    assert mode in ('pilot','rest') and subset in ('all','02','13')
    src=read(parents()[0])['inputs'][:-1]
    e=Engine()
    reader=Answer(e)
    n=0
    start=time.monotonic()
    tags=('full','mean')
    clean_checks=[]
    with (OUT/'multiturn.jsonl').open('x') as f:
        for rid in src:
            s=read(rid)
            if s['part']!=mode or (subset!='all' and s['sources']!=subset):
                continue
            assert s['model']=='3B' and s['lock']==e.lock and s['tokens']==reader.ids
            jobs=panel(s['panel'],mode,s['sources'])
            evidence=read_jsonl(parent_file(rid,'answers.jsonl'))
            for r,d in zip(jobs,evidence,strict=True):
                assert r['id']==d['id']
                if r['status']!='abnormal':
                    continue
                expired()
                im=rgb(r).resize((392,392),3)
                p=e.prepare(im,392,taps=(16,))
                recover(e,p)
                v=p['visual']
                assert tensor_hash(v)==d['visual']
                original=[template(e,p,im,q['prompt'],n==0) for q in r['questions']]
                assert all(t['template']==h for t,h in zip(original,d['template'],strict=True))
                ids=torch.arange(196,device=e.device)
                tiles=ids.reshape(7,2,7,2).transpose(1,2).reshape(49,4)
                feed=dict(full=(v,ids),mean=(v[tiles].float().mean(1).half(),tiles[:,0]))
                for name,(a,b) in feed.items():
                    old=d['arms'][name]
                    assert old['selected']==b.tolist() and old['content']==tensor_hash(a)
                    if not any(t[0]==rid for t in clean_checks):
                        got=reader.run(p,original,a,b,name,(0,len(original)-1))
                        assert got==old['answers']
                if not any(t[0]==rid for t in clean_checks):
                    clean_checks.append([rid,n])
                q=r['questions']
                by={TASK[x['task']]:j for j,x in enumerate(q)}
                out=[]
                for first,second in PAIRS:
                    i,j=by[first],by[second]
                    raw=[d['arms'][tag]['answers'][i]['raw'] for tag in tags]
                    ts=prompts(e,p,im,q[i],raw,q[j],n==0)
                    item=dict(name=[first,second],raw=raw,text=[t['text'] for t in ts],
                             template=[t['template'] for t in ts],arms={})
                    for name,(a,b) in feed.items():
                        z=reader.run(p,ts,a,b,name,(0,2,5) if n==0 else ())
                        for ix,u in enumerate(ts):
                            for k,t in enumerate(ts[:ix]):
                                if t['template']==u['template']:
                                    assert z[ix]==z[k]
                        item['arms'][name]=z
                    out.append(item)
                print(json.dumps(dict(id=r['id'],visual=d['visual'],questions=out),allow_nan=False),file=f,flush=True)
                n+=1
                if n%8==0 or n==1:
                    print(mode,n,round(time.monotonic()-start,1),flush=True)
    assert n==(16 if mode=='pilot' else (80 if subset=='all' else 40))
    save('summary.json',dict(inputs=parents(),mode=mode,subset=subset,model='3B',lock=e.lock,n=n,pairs=PAIRS,names=NAMES,
       tokens=reader.ids,checks=reader.checks,calls=reader.calls,clean_checks=clean_checks,peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    main()
