"""NY02. Score the actual unrestricted first token and the digit-only choice separately."""
from pathlib import Path
from collections import Counter
import runpy
import numpy as np
from common import parent_file,read_jsonl,save,sha
from locofields.freeze import dump
from scorecard import parents,read,table
from targetpoint.cells import load_panel
from targetpoint.layout import PROMPT
from trayread.prefix import SETTINGS,MODES
from trayread.measure import stats

def main():
    ids=parents()
    pn,rid,ny=ids[:3]
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_trayread_prefix.py'))
    tests=[k for k in suite if k.startswith('test_')]
    for k in tests:suite[k]()
    h=read(rid)
    assert h['inputs'][0]==pn and h['inputs'][3]==read(ny)['inputs'][1]
    assert h['prompt']==PROMPT and h['words']==list('0123456789')
    assert len(h['tokens'])==len(set(h['tokens']))==10
    ts=[r['ticket'] for r in load_panel(pn)]
    path=parent_file(pn,'targets.jsonl')
    assert sha(path.read_bytes())==read(pn)['targets']
    goals={a['ticket']:[a['double'],a['empty']] for a in read_jsonl(path)}
    assert list(goals)==ts
    rows=read_jsonl(parent_file(rid,'prefix.jsonl'))
    by={(x['ticket'],x['tower'],x['size'],x['mode']):x for x in rows}
    assert len(rows)==len(by)==11*len(SETTINGS)*len(MODES)
    checks=[q for x in rows for q in x.get('checks',[])]
    assert len(checks)==9
    index={n:i for i,n in enumerate(h['tokens'])}
    cost=[];counts=[];items=[];match=[]
    for tower,size in SETTINGS:
        canon={}
        for mode in MODES:
            base=dict(tower=tower,visual=size,mode=mode)
            signed=[]
            for t in ts:
                a=by[t,tower,size,mode]
                values=[index.get(c,-1) for c in a['top']]
                digit=np.argmax(a['scores'],axis=1).tolist()
                assert all(u==v or u==-1 and w not in h['words'] for u,v,w in zip(values,digit,a['decoded'],strict=True))
                b={k:a[k] for k in ('top','scores','digit_mass')}
                b.update(values=values,digit=digit)
                if mode.endswith('_reverse'):b={k:v[::-1] for k,v in b.items()}
                signed.append(b)
                items.append(dict(**base,ticket=t,values=b['values'],digits=b['digit'],goals=goals[t]))
            canon[mode]={k:np.array([b[k] for b in signed]) for k in signed[0]}
            v=canon[mode]
            for k in ('values','digit'):
                one=[stats(x,goals[t]) for t,x in zip(ts,v[k].tolist(),strict=True)]
                y=sum((Counter(x) for x in one),Counter())
                counts.append(dict(**base,choice=k,**{q:y[q] for q in one[0]},mass=float(v['digit_mass'].mean())))
            info=a['cost']
            assert all(by[t,tower,size,mode]['cost']==info for t in ts)
            cost.append(dict(**base,**info,text=info['prefill']-size,readouts=15))
        for a,b in [('separate','shared'),('shared','shared_reverse'),('shared','open'),
                         ('open','spread'),('spread','spread_reverse')]:
            u,v=canon[a],canon[b]
            diff=np.abs(u['scores']-v['scores'])
            match.append(dict(tower=tower,visual=size,before=a,after=b,top_changes=int((u['top']!=v['top']).sum()),
                 digit_changes=int((u['digit']!=v['digit']).sum()),mean_abs=float(diff.mean()),
                 max_abs=float(diff.max()),first_changed=int((u['top'][:,0]!=v['top'][:,0]).sum())))
    table('prefix_counts.csv',counts)
    table('prefix_work.csv',cost)
    table('prefix_delta.csv',match)
    save('summary.json',dict(inputs=ids,tests=tests,records=dump('decisions',items),checks=len(checks),
                top=sum(c['top'] for c in checks),diff=max(c['diff'] for c in checks)))
if __name__=='__main__':main()
