"""NP01. Aggregate all paired outcomes, retaining raw signs and image IDs outside repository."""
from collections import Counter
from pathlib import Path
import runpy
import numpy as np
from common import parent_file,read_jsonl,sha,save
from locofields.data import load_rgb
from locofields.freeze import dump
from liquidqa.panel import load,build
from liquidqa.protocol import PROMPTS,WORDS,ARMS,groups
from liquidqa.measure import ICONS,COLORS,PANEL_DIGEST,geometry,parse,pairs,levels,actual
from scorecard import parents,read,table

def verify(ids):
    pn,run=ids[:2]
    p=read(pn)
    meta=read(run)
    assert p['inputs_digest']==PANEL_DIGEST and meta['panel']==pn and meta['keys']==list(PROMPTS)
    assert meta['words']==list(WORDS) and meta['prompts']==PROMPTS and meta['methods']==list(ARMS)
    qs=load(pn)
    again,t=build(p['inputs'][0])
    assert again==qs and t==read_jsonl(parent_file(pn,'targets.jsonl'))
    assert len(ICONS)==len(qs) and meta['calls']==len(qs)*len(ARMS)+1
    assert len(meta['checks'])==3*len(ARMS)
    old=read_jsonl(parent_file(run,'read.jsonl'))
    coords={k:ix.tolist() for k,_,ix in groups('cpu')}
    blind=parse(read(run,'blind.json')['answers'])
    results=[]
    for q,gt,icon,raw in zip(qs,t,ICONS,old,strict=True):
        assert q['ticket']==gt['ticket']==raw['ticket'] and q['sha256']==raw['sha256']
        with load_rgb(q) as im: item=dict(**gt,icon=icon,**geometry(im))
        answers=dict(blind=blind)
        for k in ARMS:
            b=raw['arms'][k]
            assert b['selected']==coords[k] and b['templates']==old[0]['arms']['full']['templates']
            answers[k]=parse(b['answers'])
        item['answers']=answers
        results.append(item)
    return results,dict(max_logit=max(x['diff'] for x in meta['checks']),max_word=max(x['pair'] for x in meta['checks']),
        repair=sum(bool(x['meta']['repair']) for x in old),native=sum(x['native'] for x in meta['checks']),
        top=sum(x['top_match'] for x in meta['checks']),checks=len(meta['checks']))

def values(rows,k,s):
    return [r['answers'][k][s] for r in rows]

def hit(r,k):
    return int(r['answers'][k]['direction']==r['fill'])

def quality(rows,methods,edges):
    part=pairs(rows)
    table('actual.csv',[actual(rows,k) for k in methods])
    table('color.csv',[dict(icon=c,**actual([r for r in rows if r['icon']==c],k)) for c in COLORS for k in methods])
    rank=[]
    for k in methods:
        for score in ('diff','high_z','negative_low_z','free_z'):
            z=values(rows,k,score) if score!='negative_low_z' else [-x for x in values(rows,k,'low_z')]
            for g,ix in part.items():rank.append(dict(method=k,score=score,group=g,**levels(z,ix)))
        empty=[(i,j) for i,a in enumerate(rows) for j,b in enumerate(rows) if a['fill']=='empty' and b['fill']!='empty']
        rank.append(dict(method=k,score='empty_z',group='empty',**levels(values(rows,k,'empty_z'),empty)))
    for score in ('neck','body','sticker'):
        z=[float(np.mean(r[score])) for r in rows]
        for g,ix in part.items():rank.append(dict(method='rgb',score=score,group=g,**levels(z,ix)))
    table('rank.csv',rank)
    paired=[]
    for ka,kb in edges:
        for g in ('all','same','near'):
            ab=part[g]
            rr=sorted({x for p in ab for x in p})
            za,zb=values(rows,ka,'diff'),values(rows,kb,'diff')
            def d(sample):return levels(zb,sample)['auc']-levels(za,sample)['auc']
            loo=[d([(i,j) for i,j in ab if m!=i and m!=j]) for m in rr]
            flip=Counter((hit(rows[i],ka),hit(rows[i],kb)) for i in rr)
            paired.append(dict(a=ka,b=kb,group=g,n_images=len(rr),gain=flip[0,1],loss=flip[1,0],both=flip[1,1],
                pairs=len(ab),auc_change=d(ab),drop_one_min=min(loo),drop_one_max=max(loo)))
    table('paired.csv',paired)
    words=[dict(method=k,group=g,words=dict(Counter(r['answers'][k]['free'] for r in rows if r['fill']==g)))
                  for k in methods for g in ('high','low','empty')]
    print('ACTUAL',[(k,actual(rows,k)['joint']) for k in methods])
    print('SORT',[(r['method'],r['group'],round(r['auc'],3)) for r in rank if r['score']=='diff' and r['group'] in ('all','same','near')])
    return dict(words=dump('lexicon',words),items=dump('scored',rows),
                matching=dump('pairs',[dict(name=g,pairs=ix) for g,ix in part.items()]))

def main():
    ids=parents()
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_liquidqa.py'))
    tests=[k for k in suite if k.startswith('test_')]
    for k in tests:suite[k]()
    rows,checks=verify(ids)
    assert read(ids[2])["inputs"]==[ids[0]]
    for row,record in zip(rows,read_jsonl(parent_file(ids[2],"visual.jsonl")),strict=True):
        assert {k:v for k,v in row.items() if k!="answers"}==record
    edges=[('vertical','horizontal'),('top','left'),('mean2','horizontal'),('full','horizontal'),
           ('full','vertical'),('full','mean2'),('mean','mean2')]
    data=quality(rows,(*ARMS,'blind'),edges)
    save('summary.json',dict(inputs=ids,tests=tests,acceptance=checks,**data))
if __name__=='__main__':main()
