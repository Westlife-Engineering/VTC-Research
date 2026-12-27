"""Score by original question ID across full/compact, independent/joint, image/gray."""
import re
import runpy
from collections import defaultdict
from statistics import mean
from itertools import product
from pathlib import Path
from common import parent_file,read_jsonl,save
from scorecard import table,parents,read
from multitask.panel import panel
from multitask.grade import TASK,ALL
from multitask.vqa import parse
from jointqa.message import ORDERS,SOURCES,WIDTHS,CAP,responses,work

ARMS=['.'.join(x) for x in product(SOURCES,ORDERS,WIDTHS)]
KEYWORDS=re.compile(r'\b(?:defects?|defective|anomal(?:y|ies|ous)|abnormal(?:ity|ities)?|damag(?:e|es|ed)|flaws?)\b',re.I)

def audit():
    ids=parents()
    h=read(ids[3])
    assert h['inputs']==ids[:3] and h['model']=='7B' and h['cap']==CAP
    data=read_jsonl(parent_file(ids[3],'records.jsonl'))
    old=read_jsonl(parent_file(ids[2],'answers.jsonl'))
    records=[]
    constant=defaultdict(set)
    total=0
    for r,u,z in zip(panel(ids[0],'pilot'),old,data,strict=True):
        qs=r['questions']
        assert r['id']==z['id']==u['id'] and u['image']==z['image']==r['sha256']
        assert u['questions']==z['questions']==[q['id'] for q in qs]
        assert z['templates']['single']==dict(text=u['text'],hashes=u['template'])
        assert set(z['arms'])==set(ARMS)
        tasks=[TASK[q['task']] for q in qs]
        assert tasks.count('ad')==1
        j=tasks.index('ad')
        other=[q for t,q in zip(tasks,qs) if t!='ad']
        t='ad.bad' if r['status']=='abnormal' else 'ad.good'
        tasks[j]=t
        cue=dict(status=r['status'],n=len(qs),ad_first=j==0,ad_last=j==len(qs)-1,
            cue_stem=any(KEYWORDS.search(q['prompt'].split('\n')[0]) for q in other),
            cue_any=any(KEYWORDS.search(q['prompt']) for q in other),
            has_loc='loc' in tasks)
        scores={}
        for k,item in z['arms'].items():
            source,mode,width=k.split('.')
            g=list(range(196)) if width=='full' else [28*i+2*j for i in range(7) for j in range(7)]
            assert item['selected']==g and item['content']==z['arms'][source+'.single.'+width]['content']
            if source=='gray':constant[width].add(item['content'])
            if source=='real' and mode=='single':
                assert all(item[field]==val for field,val in u['arms'][width].items())
            a=item['answers']
            for b in a:
                assert 0<len(b['tokens'])<=CAP[mode] and b['stop'] in ('cap','eos')
                assert (b['stop']=='eos')==(b['tokens'][-1] in (151643,151645))
                if b['stop']=='cap':assert len(b['tokens'])==CAP[mode]
            text=z['templates'][mode]['text']
            cost=work(text,len(g),a)
            assert cost==item['cost'] and cost['lm_calls']==len(item['shapes'])
            assert sum(x*y for x,y in item['shapes'])==cost['rows']
            total+=cost['lm_calls']
            counts=[len(q['options']) for q in qs]
            raw=[b['raw'] for b in a]
            s=responses(raw,counts,mode)
            if mode=='single':
                assert s['pred']==[parse(v,c) for v,c in zip(raw,counts,strict=True)]
            s.update(cost=cost,hit=[int(p==q['answer']) for p,q in zip(s['pred'],qs,strict=True)])
            scores[k]=s
        records.append(dict(source=r['source'],id=r['id'],qid=z['questions'],tasks=tasks,cue=cue,arms=scores))
    assert len(records)==24==h['n'] and len({q for r in records for q in r['qid']})==119==h['questions']
    assert all(len(t)==1 for t in constant.values()) and len(constant)==2
    assert total==h['lm_calls'] and h['calls']==24*len(ARMS)
    return records

def select(data,group):
    out=[]
    for r in data:
        ix=[j for j,t in enumerate(r['tasks']) if group in ('all',t,r['cue']['status'],r['source'])
            or group==('ad' if t.startswith('ad.') else 'other')
            or group==r['cue']['status']+'.other' and not t.startswith('ad.')]
        if ix:out.append((r,ix))
    return out

def brief(part,k):
    d=[r['arms'][k] for r,ix in part]
    v=[[r['arms'][k]['hit'][i] for i in ix] for r,ix in part]
    return dict(images=len(part),n=sum(map(len,v)),correct=sum(map(sum,v)),whole=sum(map(all,v)),
        macro=mean(map(mean,v)),strict_images=sum(all(a['strict']) for a in d),
        shape=sum(a['shape'] for a in d),aligned=sum(a['aligned'] for a in d),
        valid_images=sum(all(a['pred']) for a in d),
        strict_slots=sum(r['arms'][k]['strict'][i] for r,ix in part for i in ix),valid=sum(r['arms'][k]['pred'][i] is not None for r,ix in part for i in ix),
        strict_hits=sum(r['arms'][k]['hit'][i] and r['arms'][k]['strict'][i] for r,ix in part for i in ix))

def change(part,a,b):
    v=[[r['arms'][b]['hit'][i]-r['arms'][a]['hit'][i] for i in ix] for r,ix in part]
    f=[(r['arms'][a]['pred'][i],r['arms'][b]['pred'][i]) for r,ix in part for i in ix]
    z=[int(all(r['arms'][b]['hit'][i] for i in ix))-int(all(r['arms'][a]['hit'][i] for i in ix)) for r,ix in part]
    return dict(base=a,to=b,images=len(part),n=len(f),comparable=sum(x is not None and y is not None for x,y in f),
        changed=sum(x!=y for x,y in f),gain=sum(t.count(1) for t in v),loss=sum(t.count(-1) for t in v),
        plus=sum(sum(t)>0 for t in v),minus=sum(sum(t)<0 for t in v),
        mixed=sum(min(t)<0<max(t) for t in v),whole_gain=z.count(1),whole_loss=z.count(-1))

def rescue(part,w,order):
    # Attribute no causal effect. Count whether rescues would already succeed on the gray input.
    ks=[s+'.'+a+'.'+w for s in SOURCES for a in ('single',order)]
    cells=[[r['arms'][k]['hit'][i] for k in ks] for r,ix in part for i in ix]
    return dict(width=w,order=order,n=len(cells),gain=sum((not a) and b for a,b,c,d in cells),
        loss=sum(a and not b for a,b,c,d in cells),
        gain_gray_hit=sum((not a) and b and d for a,b,c,d in cells),
        gain_gray_gain=sum((not a) and b and (not c) and d for a,b,c,d in cells),
        loss_gray_miss=sum(a and (not b) and (not d) for a,b,c,d in cells),
        image_only_single=sum(a and not c for a,b,c,d in cells),
        image_only_joint=sum(b and not d for a,b,c,d in cells),
        gray_correct=sum(d for a,b,c,d in cells))

def main():
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_jointqa.py'))
    names=[k for k in tests if k.startswith('test_')]
    for k in names:tests[k]()
    data=audit()
    groups=['all','ad','other','abnormal','normal','abnormal.other','normal.other',*ALL,*sorted({r['source'] for r in data})]
    by={g:select(data,g) for g in groups}
    summary=[dict(group=g,arm=k,**brief(v,k)) for g,v in by.items() for k in ARMS]
    pairs=[]
    for a,b in [('single','forward'),('single','reverse'),('forward','reverse')]:
        for s,w in product(SOURCES,WIDTHS):pairs.append((f'{s}.{a}.{w}',f'{s}.{b}.{w}'))
    pairs.extend((f'{s}.{o}.full',f'{s}.{o}.mean') for s,o in product(SOURCES,ORDERS))
    pairs.extend((f'gray.{o}.{w}',f'real.{o}.{w}') for o,w in product(ORDERS,WIDTHS))
    links=[dict(group=g,**change(v,a,b)) for g,v in by.items() for a,b in pairs]
    costs=[]
    for k in ARMS:
        z=[r['arms'][k]['cost'] for r in data]
        costs.append(dict(arm=k,**{field:(max if field in ('peak','max_out') else sum)(v[field] for v in z) for field in z[0]}))
    cues=[]
    for s in ('abnormal','normal'):
        rows=[r['cue'] for r in data if r['cue']['status']==s]
        cues.append(dict(status=s,images=len(rows),**{t:sum(u[t] for u in rows) for t in rows[0] if t!='status'}))
    table('rescue.csv',[dict(group=g,**rescue(v,w,m)) for g,v in by.items() for w,m in product(WIDTHS,ORDERS[1:])])
    table('summary.csv',summary)
    table('change.csv',links)
    table('cost.csv',costs)
    table('clues.csv',cues)
    table('by_question.csv',[dict(qid=q,task=r['tasks'][i],**{k:r['arms'][k]['pred'][i] for k in ARMS})
              for r in data for i,q in enumerate(r['qid'])])
    save('summary.json',dict(inputs=parents(),images=len(data),questions=119,tests=names,
        counts=[v for v in summary if v['group']=='all'],clues=cues))
if __name__=='__main__':
    main()
