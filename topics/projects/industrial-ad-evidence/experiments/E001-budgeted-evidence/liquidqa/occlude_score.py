"""NP01. Analyse equal-area occlusion on exactly the same paired 12+12 images."""
from pathlib import Path
import runpy
from collections import Counter
from common import parent_file,read_jsonl,save
from locofields.freeze import dump
from liquidqa.measure import parse,levels
from liquidqa.protocol import ARMS
from liquidqa.occlude import REGIONS,AXES,subset
from scorecard import parents,table,read

def delta(items,arm):
    return [r['answers'][arm] for r in items]

def detail(rows,a,b,task):
    valid=[i for i,r in enumerate(rows) if r['fill']!='empty']
    def correct(i,k):return rows[i]['answers'][k][task]==rows[i]['fill']
    h=Counter((correct(i,a),correct(i,b)) for i in valid)
    return dict(a=a,b=b,task=task,images=len(valid),both=h[1,1],gain=h[0,1],loss=h[1,0],wrong=h[0,0])

def result(z,dist):
    s=levels(z,dist)
    s['avg_gap']=sum(z[i]-z[j] for i,j in dist)/len(dist)
    return s

def main():
    ids=parents()
    src,mask=ids[:2]
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_liquidqa.py'))
    tests=[k for k in suite if k.startswith('test_')]
    for k in tests:suite[k]()
    meta=read(mask)
    assert meta['inputs'][3]==src and meta['calls']==144
    scores=read_jsonl(parent_file(src,'scored.jsonl'))
    part={e['name']:e['pairs'] for e in read_jsonl(parent_file(src,'pairs.jsonl'))}
    keep=subset(src)
    selected=set(keep)
    vals=read_jsonl(parent_file(mask,'read.jsonl'))
    assert len(vals)==72 and len({(r['ticket'],r['zone']) for r in vals})==72
    v={(r['ticket'],r['zone']):r for r in vals}
    table('changed.csv',[detail(scores,a,b,t) for a,b in [('vertical','horizontal'),('top','left'),('mean2','horizontal'),
                          ('full','horizontal'),('full','vertical'),('mean','mean2')] for t in ('direction','free')])
    sensitivity=[]
    for g,pair in part.items():
        x=[[r['answers'][k]['free_z'] for r in scores] for k in AXES]
        def diff(z):return levels(x[0],z)['auc']-levels(x[1],z)['auc']
        loo=[diff([(i,j) for i,j in pair if r not in (i,j)]) for r in set(i for p in pair for i in p)]
        sensitivity.append(dict(group=g,change=diff(pair),drop_one_min=min(loo),drop_one_max=max(loo)))
    table('free_change.csv',sensitivity)
    out=[];raw=[]
    for k in AXES:
        base=delta(scores,k)
        for zone in REGIONS:
            cur=base.copy()
            for i in keep:
                rec=v[scores[i]['ticket'],zone]
                x=parse(rec['arms'][k]['answers'])
                if zone=='base':assert x==base[i]
                cur[i]=x
                raw.append(dict(ticket=scores[i]['ticket'],axis=k,zone=zone,**x))
            for t,s in [('direction','diff'),('free','free_z')]:
                h=Counter((base[i][t]==scores[i]['fill'],cur[i][t]==scores[i]['fill']) for i in keep)
                for g in ('near','same','all'):
                    p=[(i,j) for i,j in part[g] if i in selected and j in selected]
                    out.append(dict(axis=k,zone=zone,score=s,group=g,n=24,correct=h[0,1]+h[1,1],
                          gain=h[0,1],loss=h[1,0],pred_high=sum(cur[i][t]=='high' for i in keep),
                          pred_low=sum(cur[i][t]=='low' for i in keep),**result([r[s] for r in cur],p)))
    table('occlusion.csv',out)
    save('summary.json',dict(inputs=ids,tests=tests,digest=dump('intervention',raw),
         exact=len(keep)*len(AXES),repairs=sum(bool(r['meta']['repair']) for r in vals),
         top=sum(r['top_match'] for r in meta['checks']),checks=len(meta['checks'])))
if __name__=='__main__':main()
