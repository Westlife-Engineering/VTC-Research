"""One row per pair. Compare valid mappings, not raw correct-letter counts across protocols."""
from collections import Counter
import csv,runpy
from pathlib import Path
from statistics import mean
import math
from common import read_jsonl,parent_file,save
from identical.freeze import restore,LIMIT
from identical.grade import contrast
from multitask.release import SOURCES
from scorecard import read,parents,table
from pairingqa.design import ARMS,SETUPS,derive
from pairingqa.metrics import inspect,attribution

AVERAGES=('evidence','weak','bias','label_offset','shared_preference','first_factor','second','sep_total','interaction')

def load(run):
    h=read(run)
    panel=h['panel'];part=h['part'];mu=h['inputs'][3]
    assert h['inputs'][:3]==parents()[:3] and h['model']=='7B' and h['tokens']==[32,33,34,35,36]
    assert h['side']==392 and h['n']*12+2==h['calls']
    raw=read_jsonl(parent_file(run,'pairs.jsonl'))
    prior=read_jsonl(parent_file(mu,'cases.jsonl'))
    out=[];book=[];records=[];factors=[];forms=Counter()
    for (d,rs),x,u in zip(restore(panel,part),raw,prior,strict=True):
        stem,words=derive(d,rs)
        assert x['uid']==d['uid']==u['uid'] and x['questions']==d['questions']
        assert [p['visual'] for p in u['cases']]==x['visual']
        assert set(x['cases'])==set(SETUPS)
        meta=dict(uid=d['uid'],task=d['task'],source=d['source'],part=part)
        for arm in ARMS:
            k=49 if arm=='mean' else 196
            v={q:x['cases'][q][arm]['answers'] for q in SETUPS}
            for q in SETUPS:
                r=x['cases'][q][arm]
                assert r['signatures']==x['cases']['X' if len(q)==1 else 'XY'][arm]['signatures']
                assert len(v[q])==len(r['signatures'])==2
                for j,(ans,t) in enumerate(zip(v[q],r['signatures'])):
                    assert t['n']==t['text']+k*len(q) and 0<len(ans['tokens'])<=8
                    assert all(math.isfinite(a) for a in ans['scores'])
                    assert (ans['tokens'][-1] in [151645,151643])==(ans['stop']=='eos')
                    lane='single' if len(q)==1 else ('double' if q in ('XY','YX') else 'duplicate')
                    book.append(dict(**meta,lane=lane,arm=arm,key=q,order=j,text=t['text'],visual=k*len(q),
                        n=t['n'],generated=len(ans['tokens'])))
                    forms[lane,arm,ans['raw']]+=1
            for pair in (False,True):
                out.append(dict(**meta,arm=arm,lane='double' if pair else 'single',**inspect(v,pair)))
            a=attribution(v)
            a['first_factor']=a.pop('first')
            a['sep_total']=a.pop('sep')
            assert a['sep_total']==out[-1]['evidence']
            factors.append(dict(**meta,arm=arm,**a))
            original=contrast(d,u,arm,h['tokens'])
            records.append(dict(**meta,arm=arm,**original))
    assert len(raw)==len({x['uid'] for x in raw})==h['n']
    return out,book,records,factors,forms

def summary(g,fields):
    return {k:(mean if k in AVERAGES else sum)(float(r[k]) if k in AVERAGES else int(r[k]) for r in g) for k in fields}

def main():
    test=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_pairingqa.py'))
    cases=[n for n in test if n.startswith('test_')]
    for t in cases:test[t]()
    run=parents()[4]
    out,book,records,factors,forms=load(run)
    summ=[];changes=[];parts=[];mu=[];ledger=[]
    for arm in ARMS:
        for lane in ('single','double','duplicate'):
            led=[x for x in book if x['lane']==lane and x['arm']==arm]
            ledger.append(dict(arm=arm,lane=lane,prompts=len(led),**summary(led,['visual','text','n','generated'])))
    keys=set(out[0])-set(('task','source','uid','arm','part','lane'))
    fkeys=set(factors[0])-set(('task','source','uid','arm','part'))
    for level in ['all',*LIMIT,*SOURCES]:
        def get(rows,arm,lane=''):
            return [x for x in rows if x['arm']==arm and (not lane or lane==x['lane']) and level in ('all',x['task'],x['source'])]
        if not get(out,'full'):continue
        for arm in ARMS:
            for lane in ('single','double'):
                g=get(out,arm,lane)
                summ.append(dict(group=level,arm=arm,lane=lane,pairs=len(g),**summary(g,sorted(keys))))
            b=get(factors,arm)
            parts.append(dict(group=level,arm=arm,pairs=len(b),**summary(b,sorted(fkeys))))
            u=get(records,arm)
            mu.append(dict(group=level,arm=arm,pairs=len(u),
                    **summary(u,('hits','valid','other','both','four','sepboth','evidence'))))
        for a,b in [(('full','single'),('mean','single')),(('full','double'),('mean','double')),
                    (('full','single'),('full','double')),(('mean','single'),('mean','double'))]:
            p,q=get(out,*a),get(out,*b)
            assert [x['uid'] for x in p]==[x['uid'] for x in q]
            for field in ['four','first_four','sep_both','sep_mean','strict_all']:
                freq=Counter((x[field],y[field]) for x,y in zip(p,q))
                changes.append(dict(group=level,base='.'.join(a),to='.'.join(b),field=field,n=len(p),
                    both=freq[1,1],gain=freq[0,1],loss=freq[1,0],neither=freq[0,0]))
    table('main.csv',summ);table('terms.csv',parts);table('cost.csv',ledger)
    table('mu.csv',mu);table('switch.csv',changes);table('rows.csv',out)
    table('forms.csv',[dict(lane=k[0],arm=k[1],response=k[2],n=n) for k,n in forms.items()])
    save('summary.json',dict(inputs=parents(),tests=cases,n=read(run)['n'],arms=ARMS,terms=parts[:2]))
if __name__=='__main__':main()
