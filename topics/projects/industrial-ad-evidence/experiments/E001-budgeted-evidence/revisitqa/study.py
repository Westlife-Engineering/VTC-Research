"""MK01. Replay individual questions and whole-query batches under matched refill quotas."""
from collections import Counter,defaultdict
import csv
from math import comb
import numpy as np
from common import expired,parent_file,read_jsonl,save,sha
from scorecard import read,table,parents
from multitask.prior_score import join
from multitask.grade import TASK,ALL
from multitask.release import SOURCES

RANK=('small','large','length','crowd','extrapolate','toward')
GATES=('gap05','disagree')
PAID=('extrapolate','toward','disagree')


def features(c,t,length,values,n,changed):
    # No labels, question-set labels, or high-budget outputs in this function.
    x,y=(np.asarray(a['scores'][:n]) for a in (c,t))
    i=np.argmax(x)
    def pressure(z):
        return np.delete(z,i).max()-z[i]
    runner=np.sort(np.asarray(values).reshape(7,2,7,2).transpose(0,2,1,3).reshape(49,4))[:,-2]
    return dict(small=pressure(x),large=-pressure(x),length=length,crowd=np.sort(runner)[-8:].mean(),
                extrapolate=pressure(2*x-y),toward=pressure(y),gap05=pressure(x)>=-.5,disagree=changed)


def load(rid):
    h=read(rid)
    inputs=h["inputs"]
    data,model=join(inputs)
    assert len(data)==144 and model==h['model']
    text={a['id']:a for a in read_jsonl(parent_file(inputs[-1],'answers.jsonl'))}
    with parent_file(rid,'tasks.csv').open() as f:
        old={(t['task'],t['arm']):t for t in csv.DictReader(f)}
    arms={}
    for arm in ('mean','local'):
        records=[]
        for i,(r,d,rows) in enumerate(data):
            for j,(task,a) in enumerate(rows):
                q=r['questions'][j]
                c=d['arms'][arm]['answers'][j]
                t=text[r['id']]['arms']['text'][j]
                xx=features(c,t,d['text'][j],d['values'],len(q['options']),a[arm]['resp']!=a['text']['resp'])
                records.append(dict(**xx,task=TASK[q['task']],stratum=task,src=r['source'],im=i,
                    tie=sha(('MK01/q/'+q['id']).encode()),it=sha(('MK01/im/'+r['id']).encode()),
                    high=a['full']['hit'],low=a[arm]['hit'],text=a['text']['hit'],
                    flip=int(a['full']['resp']!=a[arm]['resp']),
                    full_text=int(a['full']['resp']==a['text']['resp']),
                    chars=d['text'][j],low_tokens=len(c['tokens']),high_tokens=len(d['arms']['full']['answers'][j]['tokens']),
                    bare_tokens=len(t['tokens'])))
        assert len(records)==712
        for task in ALL:
            rows=[r for r in records if r['stratum']==task]
            for a,k in [(arm,'low'),('text','text'),('full','high')]:
                assert len(rows)==int(old[task,a]['n']) and sum(v[k] for v in rows)==int(old[task,a]['correct'])
            assert sum(r['flip'] for r in rows)==int(old[task,arm]['changed'])
        arms[arm]={k:np.asarray([r[k] for r in records]) for k in records[0]}
    return model,arms


def groups(keys):
    z=defaultdict(list)
    for i,k in enumerate(keys):
        z[k].append(i)
    return [np.array(v) for v in z.values()]


def probability(n,k,must,avoid):
    # Probability all 'must' and none of 'avoid' are selected from n units at quota k.
    if must>k or avoid>n-k:
        return 0.
    return comb(n-must-avoid,k-must)/comb(n,k)


def null_complete(group,quota,indices,low,high,im):
    if ((low[indices]==0)&(high[indices]==0)).any():
        return 0.
    hit=set(i for i in indices if low[i]<high[i])
    drop=set(i for i in indices if low[i]>high[i])
    if im:
        assert len(set(group[indices]))==1
        if hit and drop:
            return 0.
        i=group[indices[0]]
        return probability(*quota[i],int(bool(hit)),int(bool(drop)))
    ans=1.
    for i in set(group[indices]):
        ans*=probability(*quota[i],sum(group[k]==i for k in hit),sum(group[k]==i for k in drop))
    return ans


def transitions(meta,x,unit):
    lo,hi=x['low'],x['high']
    d=hi-lo
    a=[]
    for typ,vec in [('all',np.repeat('all',len(d))),('task',x['stratum']),('source',x['src']),
                    ('prior',x['disagree'].astype(str)),('gap05',x['gap05'].astype(str))]:
        for key in np.unique(vec):
            m=vec==key
            a.append(dict(**meta,kind=typ,level=key,n=int(m.sum()),low=lo[m].sum(),high=hi[m].sum(),
                text=x['text'][m].sum(),changed=x['flip'][m].sum(),gain=(d[m]>0).sum(),loss=(d[m]<0).sum(),
                gain_toward_text=((d[m]>0)&x['full_text'][m]).sum(),loss_toward_text=((d[m]<0)&x['full_text'][m]).sum(),
                gain_left_text=((d[m]>0)&~x['disagree'][m]).sum(),loss_left_text=((d[m]<0)&~x['disagree'][m]).sum()))
    cells=Counter((int((d[j]>0).sum()),int((d[j]<0).sum())) for j in unit)
    grid=[dict(**meta,gain=p,loss=q,images=v) for (p,q),v in sorted(cells.items())]
    return a,grid


def trial(meta,x,im,tot,detail):
    low,high=x['low'],x['high']
    d=high-low
    images=groups(x['im'])
    units=images if im else [np.array([i]) for i in range(len(d))]
    memberships=groups([(x['src'][j[0]],tuple(sorted(x['task'][j]))) for j in units])
    cost=np.array([len(j) for j in units])
    y=np.array([d[j].sum() for j in units])
    tie=(x['it'] if im else x['tie'])[[j[0] for j in units]]
    ident=np.zeros(len(d),dtype=int)
    for p,g in enumerate(memberships):
        assert len(set(cost[g]))==1
        ident[np.concatenate([units[i] for i in g])]=p
    for key in (*RANK,*GATES,'full','none'):
        expired()
        a=np.zeros(len(d),dtype=bool)
        null=np.zeros(len(d))
        upper=0
        variance=0.
        quotas={}
        if key in RANK or key in GATES:
            score=np.array([max(x[key][j]) for j in units])
        for p,g in enumerate(memberships):
            if key in RANK:
                k=(len(g)+2)//4
                picked=g[np.lexsort((tie[g],-score[g]))[:k]]
            elif key in GATES:
                picked=g[score[g]]
            else:
                picked=g if key=='full' else g[:0]
            n,k=len(g),len(picked)
            quotas[p]=n,k
            if k:
                a[np.concatenate([units[i] for i in picked])]=True
            null[ident==p]=k/n
            upper+=np.sort(y[g])[::-1][:k].sum()
            if n>1:
                variance+=k*(n-k)/n*np.var(y[g],ddof=1)
        assert np.isclose(a.sum(),null.sum())
        assert all(np.isclose(a[x['task']==t].sum(),null[x['task']==t].sum()) for t in set(x['task']))
        common=dict(**meta,unit='image' if im else 'question',rule=key)
        final=np.where(a,high,low)
        def count(m):
            ga=(d>0)&m
            ls=(d<0)&m
            return dict(n=m.sum(),cost=a[m].sum(),gain=a[ga].sum(),loss=a[ls].sum(),net=d[m&a].sum(),
                 changed=x['flip'][m&a].sum(),rand_changed=(x['flip'][m]*null[m]).sum(),
                 rand_gain=null[ga].sum(),rand_loss=null[ls].sum(),rand_net=(d[m]*null[m]).sum(),
                 start=low[m].sum(),end=final[m].sum())
        base=count(np.ones(len(d),dtype=bool))
        ready=lambda v:int(sum(v[j].all() for j in images))
        oracle=int(upper)
        assert oracle>=base['net'] and final.sum()==base['start']+base['net']
        if key=='none':
            assert not a.any()
        if key=='full':
            assert a.all()
        tot.append(dict(**common,**base,upper=oracle,null_sd=np.sqrt(variance),
                delta=base['net']-base['rand_net'],touched=sum(a[j].any() for j in images),
                switched=sum(a[j].all() for j in images),complete0=ready(low),complete=ready(final),
                rand_complete=sum(null_complete(ident,quotas,j,low,high,im) for j in images),
                prior_calls=len(d) if key in PAID else 0,reference=int(meta['arm']=='local' or key=='crowd'),
                image_tokens=49*len(d)+196*a.sum(),extra_text=x['chars'][a].sum(),extra_answer=x['high_tokens'][a].sum()))
        for kind,name in [('task','task'),('source','src')]:
            for v in sorted(set(x[name])):
                detail.append(dict(**common,kind=kind,level=v,**count(x[name]==v)))


def main():
    from pathlib import Path
    from runpy import run_path
    check=run_path(str(Path(__file__).resolve().parents[1]/'tests/test_revisitqa_probability.py'))
    check['test_quota']()
    check['test_joint']()
    trs,grid,tot,detail=[],[],[],[]
    for run in parents()[:2]:
        model,arms=load(run)
        for arm,x in arms.items():
            meta=dict(model=model,arm=arm)
            a,b=transitions(meta,x,groups(x['im']))
            trs+=a
            grid+=b
            trial(meta,x,False,tot,detail)
            trial(meta,x,True,tot,detail)
    for name,d in zip(['transitions','coexist','budget','breakout'],[trs,grid,tot,detail]):
        if len(parents())>2:
            with parent_file(parents()[2],name+'.csv').open() as f:
                for prior,row in zip(csv.DictReader(f),d,strict=True):
                    for k,v in row.items():
                        if k=='rand_complete' and row['unit']=='image':
                            assert v<=float(prior[k])+1e-10
                        else:
                            assert str(v)==prior[k],(name,k)
        table(name+'.csv',d)
    save('summary.json',dict(inputs=parents(),images=144,questions=712,rows=len(tot),checks=True))


if __name__=='__main__':
    main()
