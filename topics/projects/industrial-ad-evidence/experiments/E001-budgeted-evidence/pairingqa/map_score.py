"""MW02. Decode a single assignment letter, then use exactly MW01's mapping logic."""
from collections import Counter
import math,runpy
from pathlib import Path
from common import read_jsonl,parent_file,save
from identical.freeze import restore,LIMIT
from multitask.release import SOURCES
from scorecard import read,parents,table
from pairingqa.design import ARMS,SETUPS
from pairingqa.metrics import inspect,attribution,parse
from pairingqa.score import summary,load

def expand(raw):
    return dict(raw,raw={'A':'A,B','B':'B,A','':''}[parse(raw['raw'],1)])

def main():
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_pairingqa.py'))
    checks=[n for n in tests if n.startswith('test_')]
    for n in checks:tests[n]()
    ids=parents()
    prev=load(ids[4])[0]
    assert read(ids[5])['inputs'][:5]==ids[:5]
    run=ids[6]
    h=read(run)
    assert h['inputs']==ids[:6] and h['n']==24 and h['calls']==193 and h['tokens']==[32,33,34,35,36]
    raw=read_jsonl(parent_file(run,'pairs.jsonl'))
    prior=read_jsonl(parent_file(ids[4],'pairs.jsonl'))
    out=[];book=[];factors=[];forms=Counter()
    for (d,rs),x,u in zip(restore(ids[2],'pilot'),raw,prior,strict=True):
        assert x['uid']==d['uid']==u['uid']
        assert x['visual']==u['visual'] and x['questions']==d['questions']
        assert set(x['cases'])==set(SETUPS[2:])
        meta=dict(uid=d['uid'],task=d['task'],source=d['source'])
        for arm in ARMS:
            v={}
            for q in SETUPS[2:]:
                lane='mapped' if q in ('XY','YX') else 'duplicate'
                w=x['cases'][q][arm]
                assert w['signatures']==x['cases']['XY'][arm]['signatures']
                v[q]=list(map(expand,w['answers']))
                for ans,s in zip(w['answers'],w['signatures'],strict=True):
                    n=98 if arm=='mean' else 392
                    assert s['n']==s['text']+n and len(ans['scores'])==5
                    assert all(math.isfinite(z) for z in ans['scores'])
                    assert 1<=len(ans['tokens'])<=8 and (ans['tokens'][-1] in [151643,151645])==(ans['stop']=='eos')
                    book.append(dict(arm=arm,lane=lane,text=s['text'],visual=n,n=s['n'],generated=len(ans['tokens'])))
                    forms[arm,lane,ans['raw']]+=1
            out.append(dict(**meta,arm=arm,**inspect(v,True)))
            a=attribution(v)
            a['first_factor']=a.pop('first')
            a['sep_total']=a.pop('sep')
            assert a['sep_total']==out[-1]['evidence']
            factors.append(dict(**meta,arm=arm,**a))
    summ=[];changes=[];parts=[];ledger=[]
    for arm in ARMS:
        for lane in ('mapped','duplicate'):
            led=[x for x in book if x['lane']==lane and x['arm']==arm]
            ledger.append(dict(arm=arm,lane=lane,prompts=len(led),**summary(led,['visual','text','n','generated'])))
    keys=set(out[0])-set(('task','source','uid','arm'))
    fkeys=set(factors[0])-set(('task','source','uid','arm'))
    for level in ['all',*LIMIT,*SOURCES]:
        def get(rows,arm):
            return [x for x in rows if x['arm']==arm and level in ('all',x['task'],x['source'])]
        for arm in ARMS:
            g=get(out,arm)
            if not g:continue
            summ.append(dict(group=level,arm=arm,pairs=len(g),**summary(g,sorted(keys))))
            parts.append(dict(group=level,arm=arm,pairs=len(g),**summary(get(factors,arm),sorted(fkeys))))
            for lane in ('single','double','full'):
                p=get(out,'full') if lane=='full' else [a for a in get(prev,arm) if a['lane']==lane]
                if lane==arm:continue
                assert [x['uid'] for x in p]==[x['uid'] for x in g]
                for field in ('four','sep_both','sep_mean','strict_all'):
                    freq=Counter((x[field],y[field]) for x,y in zip(p,g))
                    changes.append(dict(group=level,base=lane,to=arm,field=field,n=len(p),
                        both=freq[1,1],gain=freq[0,1],loss=freq[1,0],neither=freq[0,0]))
    table('main.csv',summ);table('terms.csv',parts);table('cost.csv',ledger)
    table('switch.csv',changes);table('rows.csv',out)
    table('forms.csv',[dict(arm=k[0],lane=k[1],response=k[2],n=n) for k,n in forms.items()])
    save('summary.json',dict(inputs=ids,tests=checks,n=h['n'],arms=ARMS,terms=parts[:2]))
if __name__=='__main__':main()
