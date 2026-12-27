"""NV02. Report the actual number of language and image rows consumed, separately by arm."""
from pathlib import Path
from collections import Counter
import runpy
import numpy as np
from common import read_jsonl,parent_file,save,sha
from scorecard import parents,read,table
from locofields.freeze import dump
from targetpoint.cells import load_panel
from targetpoint.layout import ARMS,PROMPT,partitions
from targetpoint.local_measure import one,target,score,parse

def work(name,rows):
    packs=[r['arms'][name] for r in rows]
    enc=1 if name.startswith('scene') else 15
    side=392 if enc==1 else (112 if name.startswith('tile16') else 56)
    visual,={p['rows'] for p in packs}
    text,={p['text'] for p in packs}
    paths=[[len(a['tokens']) for a in p['answers']] for p in packs]
    assert all(len(p)==15 for p in paths)
    n=[sum(p) for p in paths]
    ticks=[max(p)-1 for p in paths]
    return dict(method=name,n=len(rows),encodes=enc,pixels=enc*side**2,patches=enc*(side//14)**2,
               before_pool=enc*(side//28)**2,queries=15,visual_each=visual,visual_total=visual*15,
               text_each=text,text_total=text*15,prefill=(visual+text)*15,
               generated_min=min(n),generated_max=max(n),generated_avg=sum(n)/len(n),
               batched_steps_avg=sum(ticks)/len(n),decode_rows_avg=sum(ticks)*15/len(n))

def summarize(k,items):
    stats=sum((Counter(r['stats']) for r in items),Counter())
    d={x:stats[x] for x in items[0]['stats']}
    assert sum(d[f'n{i}'] for i in range(3))+d['invalid']+d['other']==15*len(items)
    return dict(method=k,trays=len(items),correct=d['h0']+d['h1']+d['h2'],**d,
        auc0=(d['wins0']+.5*d['ties0'])/(14*len(items)),auc2=(d['wins2']+.5*d['ties2'])/(14*len(items)))

def main():
    ids=parents()
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_targetpoint_local.py'))
    tests=[k for k in suite if k.startswith('test_')]
    for k in tests:suite[k]()
    pn,rid=ids[:2]
    h=read(rid)
    assert h['inputs'][0]==pn and h['methods']==list(ARMS) and h['prompt']==PROMPT
    assert h['n']==11 and h['calls']==78 and len(h['checks'])==len(ARMS)
    blind=read(rid,'blind.json')
    p=parent_file(pn,'targets.jsonl')
    assert sha(p.read_bytes())==read(pn)['targets']
    rows=read_jsonl(parent_file(rid,'local.jsonl'))
    items=[]
    for a,b,r in zip(load_panel(pn),read_jsonl(p),rows,strict=True):
        assert a['ticket']==b['ticket']==r['ticket'] and a['sha256']==r['sha256']
        goals=(b['double'],b['empty'])
        def add(k,vals,stats):
            items.append(dict(ticket=a['ticket'],arm=k,values=vals,goals=goals,stats=stats))
        for k,v in r['arms'].items():
            if k=='scene4_global':assert v['selected']==[[s[0] for s in g] for g in partitions()]
            else:assert v['selected']==list(range(v['rows']))
            assert len(v['answers'])==15
            add(k,[parse(ans) for ans in v['answers']],score(v['answers'],goals))
        assert r['arms']['scene4_global']['content']==r['arms']['scene4']['content']
        add('blind',[parse(blind['answers'][0])]*15,score(blind['answers'],goals))
        add('always1',[1]*15,one([1]*15,np.zeros((15,3)),*goals))
        y=np.asarray(b['yellow'],float)
        v=target(*b['rgb'])
        add('yellow_prior',v,one(v,np.stack([-y,np.zeros_like(y),y],axis=1),*goals))
    methods=(*ARMS,'blind','always1','yellow_prior')
    tab=[summarize(k,[a for a in items if a['arm']==k]) for k in methods]
    table('counts.csv',tab)
    table('work.csv',[work(k,rows) for k in ARMS])
    table('confusion.csv',[dict(method=k,gold=j,**{f'pred_{label}':sum(
        int(x==j and (y==label if label in (0,1,2) else y not in (0,1,2)))
        for r in items if r['arm']==k for x,y in zip(target(*r['goals']),r['values'])) for label in (0,1,2,'other')})
        for k in methods for j in range(3)])
    save('summary.json',dict(inputs=ids,records=dump('decisions',items),tests=tests,blind=blind['text'],
          checks=len(h['checks']),top=sum(x['top_match'] for x in h['checks']),native=sum(x['native'] for x in h['checks']),
          max_logit=max(x['diff'] for x in h['checks']),repairs=sum(bool(z) for r in rows for z in r['repairs'])))
if __name__=='__main__':main()
