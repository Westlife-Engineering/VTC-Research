"""NE02. Hold actual NE01 output prefixes fixed when reading the target token."""
from itertools import product
from statistics import mean
from pathlib import Path
from math import isfinite
import runpy
import re
from common import parent_file,read_jsonl,save
from multitask.panel import panel
from multitask.vqa import ABC
from jointqa.depend import CONTEXT,PREFIX,ORDER,TASKS,IMAGES,aligned,histories
from jointqa.message import permutation
from scorecard import parents,read,table

def check():
    ids=parents()
    h=read(ids[4])
    assert h['inputs'][:4]==ids[:4] and h['model']=='7B' and h['targets']==128
    tokens=h['tokens']
    old={r['id']:r for r in read_jsonl(parent_file(ids[2],'records.jsonl'))}
    raw=read_jsonl(parent_file(ids[4],'target.jsonl'))
    lookup={(r['id'],r['target'],r['origin'],r['order']):r for r in raw}
    assert len(raw)==len(lookup)==128
    jobs=[r for r in panel(ids[0],'pilot') if r['status']=='abnormal']
    total=0
    meta=[]
    cells={}
    for r,donor,tasks,dqs in aligned(jobs):
        for goal,order in product(TASKS,ORDER):
            j=tasks.index(goal)
            qs=r['questions']
            q=qs[j]
            ix=permutation(len(qs),order)
            slot=ix.index(j)
            own=[len(qs[t]['options']) for t in ix]
            other=[len(dqs[t]['options']) for t in ix]
            info=None
            for origin in IMAGES:
                z=lookup[r['id'],goal,origin,order]
                assert z['slot']==slot and z['qid']==q['id'] and z['donor']==donor['id']
                if info is None:
                    info=z['info']
                    assert info['mask']['pos']==info['own']['pos'] and info['mask']['ids']!=info['own']['ids']
                    assert info['mask']['text']==info['own']['text'] and z['hidden']>0
                    meta.append(dict(task=goal,order=order,slot=1+slot,length=info['own']['text'],
                        swap=info['swap']['text'],hidden=z['hidden'],count_change=any(x!=y for x,y in zip(own[:slot],other[:slot]))))
                else:assert info==z['info']
                ans,=old[r['id']]['arms'][f'{origin}.{order}.full']['answers']
                hist=histories(ans['raw'].split(),own,slot)
                assert z['prefix']=={k:[tokens[int(c>0)][ABC.index(l)] for c,l in enumerate(v)] for k,v in hist.items()}
                assert z['result']['own']['old']['greedy']==ans['tokens'][:slot+1]
                for a,b in product(CONTEXT,PREFIX):
                    v=z['result'][a][b]
                    if not slot:assert v==z['result'][a]['old']
                    assert len(v['greedy'])==slot+1 and len(v['scores'])==len(ABC) and all(map(isfinite,v['scores']))
                    total+=int(bool(slot) or b=='old')
                    n=len(q['options'])
                    gold=ABC.index(q['answer'])
                    score=v['scores'][:n]
                    diff=score[gold]-max(x for i,x in enumerate(score) if i!=gold)
                    tok=v['greedy'][-1]
                    choice=tokens[int(slot>0)][:n]
                    if tok in choice:
                        pred=ABC[choice.index(tok)]
                        assert score[choice.index(tok)]==max(score)
                    else:pred=None
                    if a=='own' and b=='old':assert pred==ans['raw'].split()[slot]
                    cells[goal,origin,order,a,b,r['id']]=dict(pred=pred,hit=int(pred==q['answer']),
                        gap=diff,tie=int(diff==0),valid=int(pred is not None),
                        invalid_prefix=int(a=='swap' and any(l not in ABC[:m] for l,m in zip(hist[b],other[:slot]))))
    assert total==h['calls'] and len(cells)==128*6
    return meta,cells,[r['id'] for r in jobs]

def compare(x,y):
    delta=[b['gap']-a['gap'] for a,b in zip(x,y,strict=True)]
    return dict(n=len(x),changed=sum(a['pred']!=b['pred'] for a,b in zip(x,y)),
        gain=sum(a['hit']<b['hit'] for a,b in zip(x,y)),loss=sum(a['hit']>b['hit'] for a,b in zip(x,y)),
        shift=mean(delta),abs_shift=mean(map(abs,delta)))

def cue_words(target,others):
    # A weak non-visual test. No stemming, stop lists, true answers or images used to rank.
    def words(s):
        return set(re.findall('[a-z]{4,}',s.lower()))
    options=[words(s) for s in target['options']]
    pool=words(' '.join(others))
    ratios=[len(s & pool)/max(1,len(s)) for s in options]
    return [ABC[j] for j,v in enumerate(ratios) if v==max(ratios)]

def lexical():
    out=[]
    jobs=[r for r in panel(parents()[0],'pilot') if r['status']=='abnormal']
    frozen=list(aligned(jobs))
    for task,other,scope in product(TASKS,['own','swap'],['whole','stem']):
        scores=[]
        for r,d,tasks,dqs in frozen:
            i=tasks.index(task)
            qs=r['questions']
            side=qs if other=='own' else dqs
            cues=[q['prompt'] if scope=='whole' else q['prompt'].split('\n')[0] for j,q in enumerate(side) if j!=i]
            best=cue_words(qs[i],cues)
            hit=qs[i]['answer'] in best
            scores.append((len(best),hit,1/len(qs[i]['options'])))
        out.append(dict(task=task,context=other,scope=scope,n=len(scores),
            unique=sum(k==1 for k,v,r in scores),unique_hit=sum(k==1 and v for k,v,r in scores),
            expected=sum(v/k for k,v,r in scores),uniform=sum(r for k,v,r in scores)))
    return out

def main():
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_jointqa.py'))
    names=[t for t in tests if t.startswith('test_')]
    for t in names:tests[t]()
    meta,cells,ids=check()
    rows=[]
    layout=[]
    for task,o in product(TASKS,ORDER):
        x=[m for m in meta if m['task']==task and m['order']==o]
        layout.append(dict(task=task,order=o,n=len(x),first=min(v['slot'] for v in x),last=max(v['slot'] for v in x),
              letters_changed=sum(v['count_change'] for v in x),length=mean(v['length'] for v in x),
              swap=mean(v['swap'] for v in x),abs_change=mean(abs(v['swap']-v['length']) for v in x),
              hidden=mean(v['hidden'] for v in x)))
    for task,image in product(TASKS,IMAGES):
        def get(o,a,b):
            return [cells[task,image,o,a,b,i] for i in ids]
        for o,a,b in product(ORDER,CONTEXT,PREFIX):
            d=get(o,a,b)
            rows.append(dict(task=task,image=image,order=o,context=a,prefix=b,n=len(d),
              valid=sum(v['valid'] for v in d),correct=sum(v['hit'] for v in d),margin=mean(v['gap'] for v in d),
              strict=sum(v['gap']>0 for v in d),tie=sum(v['tie'] for v in d),
              invalid_prefix=sum(v['invalid_prefix'] for v in d)))
    compare_rows=[]
    for task,image in product(TASKS,IMAGES):
        def add(method,a,b):
            def grab(arm):
                return [cells[(task,image,*arm,i)] for i in ids]
            compare_rows.append(dict(task=task,image=image,move=method,base='.'.join(a),to='.'.join(b),
                                 **compare(grab(a),grab(b))))
        for c,u in product(CONTEXT,PREFIX):add('order',('forward',c,u),('reverse',c,u))
        for o,c in product(ORDER,CONTEXT):add('prefix',(o,c,'old'),(o,c,'rotate'))
        for o,u,c in product(ORDER,PREFIX,CONTEXT[1:]):add('context',(o,'own',u),(o,c,u))
    # Describe reversals of the NE01 order differences within the original images.
    order_effect=[]
    for task,image,c,b in product(TASKS,IMAGES,CONTEXT,PREFIX):
        better,worse=ORDER[::-1] if task=='class' else ORDER
        def differences(i,context,prefix):
            x,y=[cells[task,image,o,context,prefix,i] for o in (better,worse)]
            return (x['hit']-y['hit'], x['gap']-y['gap'])
        p=[differences(i,'own','old') for i in ids]
        q=[differences(i,c,b) for i in ids]
        n=[i for i,(h,l) in enumerate(p) if h>0]
        order_effect.append(dict(task=task,image=image,context=c,prefix=b,favored=better,n=len(ids),
            base_gain=len(n),remaining=sum(q[i][0]>0 for i in n),inverted=sum(q[i][0]<0 for i in n),
            net_before=sum(h for h,m in p),net_after=sum(h for h,m in q),
            margin_before=mean(m for h,m in p),margin_after=mean(m for h,m in q)))
    table('paired_order.csv',order_effect)
    table('overlap.csv',lexical())
    table('effects.csv',compare_rows)
    table('cells.csv',rows)
    table('layout.csv',layout)
    save('summary.json',dict(inputs=parents(),images=len(ids),cells=len(cells),tests=names,layout=layout))

if __name__=='__main__':
    main()
