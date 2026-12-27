"""Hold direction or length fixed. Two symmetric intervention paths, no threshold fitted."""
from collections import defaultdict,Counter
from statistics import mean,median
from pathlib import Path
import sys,runpy,math
import numpy as np
from common import parent_file,read_jsonl,save
from multitask.panel import panel
from multitask.grade import item,bootstrap,ALL,TASK
from multitask.release import SOURCES
from normqa.axes import ARMS
from scorecard import read,parents,table

M,B,U,V='mean','b32','m_len_b','b_len_m'
DIRECTIONS=((M,V),(U,B))
LENGTHS=((M,U),(V,B))
EDGES=[(M,B),*DIRECTIONS,*LENGTHS,(B,V),(B,'b_double'),('b_global_m','b_double'),
       (M,'m_global_b'),(B,'b_global_m'),(M,'m_wrong_b'),(B,'b_wrong_m'),
       ('m_global_b',U),('b_global_m',V),('m_wrong_b',U),('b_wrong_m',V)]
EDGES+= [(M,t) for t in ARMS if (M,t) not in EDGES and M!=t]
FIELDS=('ratio','row_lo','row_hi','row_sd','row_avg','cos','displace_m','displace_b','max_dir','max_len')

def checked(model):
    h=read(parents()[4])
    assert h['inputs'][:4]==parents()[:4] and h['model']==model and h['arms']==list(ARMS)
    assert h['queries']==119 and h['n']==24 and h['calls']==24*len(ARMS)
    z=read_jsonl(parent_file(parents()[4],'records.jsonl'))
    prior=read_jsonl(parent_file(parents()[2],'stage.jsonl'))
    qs=[];diag=[]
    for r,u,v in zip(panel(parents()[0],'pilot'),prior,z,strict=True):
        assert r['id']==u['id']==v['id'] and u['image']==v['image']==r['sha256']
        assert u['template']==v['template'] and u['questions']==v['questions']==[q['id'] for q in r['questions']]
        a=v['arms']
        assert list(a)==list(ARMS)
        assert all(a[k]==u['arms'][k] for k in (M,B))
        g=[28*i+2*j for i in range(7) for j in range(7)]
        assert all(arm['selected']==g and len(arm['answers'])==len(v['questions']) for arm in a.values())
        geo=v['meta']
        assert abs(u['geometry']['b32']['norm']-geo['ratio'])<1e-5
        assert abs(u['geometry']['b32']['cosine']-geo['cos'])<1e-5
        for key,val in geo['check'].items():
            target=2 if key=='b_double' else (geo['ratio'] if key.startswith('m_') else 1/geo['ratio'])
            assert abs(val['scale']/target-1)<.001
        geo.update(max_dir=max(w['dir_error'] for w in geo['check'].values()),
                   max_len=max(w['norm_error'] for w in geo['check'].values()))
        diag.append(dict(**{k:geo[k] for k in FIELDS},id=r['id'],source=r['source'],status=r['status']))
        for j,q in enumerate(r['questions']):
            by={}
            for k in ARMS:
                ans=a[k]['answers'][j]
                assert len(ans['scores'])==5 and all(map(math.isfinite,ans['scores']))
                by[k]=item(q,ans,h['tokens'])
            t=TASK[q['task']]
            if t=='ad':t+='.bad' if r['status']=='abnormal' else '.good'
            qs.append(dict(id=r['id'],qid=q['id'],task=t,source=r['source'],status=r['status'],by=by))
    assert len(qs)==len({q['qid'] for q in qs})==119
    return qs,diag

def image_groups(rows):
    d=defaultdict(list)
    for r in rows:d[r['id']].append(r)
    return list(d.values())

def summary(rows,k):
    q=[t['by'][k] for t in rows]
    per=image_groups(rows)
    return dict(arm=k,n=len(q),images=len(per),correct=sum(x['hit'] for x in q),
           complete=sum(all(r['by'][k]['hit'] for r in g) for g in per),
           macro=mean(mean(r['by'][k]['hit'] for r in g) for g in per),
           margin=mean(x['margin'] for x in q),**{t:sum(x[t] for x in q) for t in ('valid','tie','strict','limit')})

def switch(rows,a,b):
    pairs=[(t['by'][a],t['by'][b]) for t in rows]
    diff=[y['margin']-x['margin'] for x,y in pairs]
    im=[[r['by'][b]['hit']-r['by'][a]['hit'] for r in g] for g in image_groups(rows)]
    return dict(base=a,to=b,n=len(rows),changed=sum(x['resp']!=y['resp'] for x,y in pairs),
        gain=sum(y['hit']>x['hit'] for x,y in pairs),loss=sum(y['hit']<x['hit'] for x,y in pairs),
        plus=sum(sum(t)>0 for t in im),minus=sum(sum(t)<0 for t in im),mixed=sum(max(t)>0>min(t) for t in im),
        shift=mean(diff),magnitude=mean(map(abs,diff)))

def effects(v):
    out={}
    for axis,path in [('dir',DIRECTIONS),('len',LENGTHS)]:
        out[axis+'_changed']=mean(int(v[a]['resp']!=v[b]['resp']) for a,b in path)
        out[axis+'_abs']=mean(abs(v[b]['margin']-v[a]['margin']) for a,b in path)
        for k in ['margin','hit']:
            out[axis+'_'+k]=mean(v[b][k]-v[a][k] for a,b in path)
    out['int_abs']=abs(v[B]['margin']-v[V]['margin']-v[U]['margin']+v[M]['margin'])
    for k in ('margin','hit'):
        assert abs(out['dir_'+k]+out['len_'+k]-(v[B][k]-v[M][k]))<1e-6
    m,b=v[M]['resp'],v[B]['resp']
    out.update(diff=int(m!=b),follow_dir=int(m!=b)*((v[U]['resp']==m)+(v[V]['resp']==b)),
        follow_len=int(m!=b)*((v[U]['resp']==b)+(v[V]['resp']==m)),
        both_dir=int(m!=b and v[U]['resp']==m and v[V]['resp']==b),
        both_len=int(m!=b and v[U]['resp']==b and v[V]['resp']==m))
    return out

def axes(rows):
    vals=[effects(r['by']) for r in rows]
    avg={'dir_abs','len_abs','dir_margin','len_margin','int_abs'}
    z={k:(mean if k in avg else sum)(v[k] for v in vals) for k in vals[0]}
    z['other']=2*z['diff']-z['follow_dir']-z['follow_len']
    return dict(n=len(rows),**z)

def paired_ci(rows):
    per=image_groups(rows)
    ix=bootstrap([g[0]['source'] for g in per])
    den=np.asarray([len(g) for g in per])[ix].sum(1)
    out=[]
    for k in ('abs','changed','hit'):
        sums=np.asarray([sum(effects(r['by'])['dir_'+k]-effects(r['by'])['len_'+k] for r in g) for g in per])
        lo,hi=np.percentile(sums[ix].sum(1)/den,[2.5,97.5])
        out.append(dict(metric=k,estimate=sums.sum()/len(rows),lo=lo,hi=hi,images=len(per),n=len(rows)))
    return out

def main():
    test=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_normqa.py'))
    names=[k for k in test if k.startswith('test_')]
    for k in names:test[k]()
    model=sys.argv[1]
    qs,geo=checked(model)
    groups={'all':qs}
    for v in ('normal','abnormal',*ALL,*SOURCES):
        groups[v]=[r for r in qs if v in (r['status'],r['task'],r['source'])]
    for t in ('ad.bad','ad.good'):
        assert all(r['by'][k]['valid'] for r in groups[t] for k in ARMS)
    table('hits.csv',[dict(group=l,n=len(g),**{k:sum(r['by'][k]['hit'] for r in g) for k in ARMS}) for l,g in groups.items()])
    table('summary.csv',[dict(group=l,**summary(g,k)) for l,g in groups.items() for k in ARMS])
    table('switch.csv',[dict(group=l,**switch(g,a,b)) for l,g in groups.items() for a,b in EDGES])
    table('effects.csv',[dict(group=l,**axes(g)) for l,g in groups.items()])
    table('ci.csv',paired_ci(qs))
    table('geometry.csv',[dict(field=k,avg=mean(v[k] for v in geo),med=median(v[k] for v in geo),
                          lo=min(v[k] for v in geo),hi=max(v[k] for v in geo)) for k in FIELDS])
    table('by_question.csv',[dict(qid=r['qid'],task=r['task'],**effects(r['by'])) for r in qs])
    save('summary.json',dict(inputs=parents(),model=model,tests=names,effects=axes(qs),n=119,images=24))
if __name__=='__main__':main()
