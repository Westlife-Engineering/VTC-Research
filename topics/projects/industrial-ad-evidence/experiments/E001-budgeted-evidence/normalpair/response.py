"""MO02. AD scores have the same orientation for good and bad items."""
from statistics import mean,median
from collections import Counter
from common import parent_file,read_jsonl,save
from scorecard import parents,read,table
from multitask.panel import panel
from multitask.grade import TASK,item
from normalpair.score import totals,contrast

def observations():
    ref,_,_,_,_,pilot,_,run=parents()[:8]
    jobs=read_jsonl(parent_file(run,'answers.jsonl'))
    old=read_jsonl(parent_file(pilot,'answers.jsonl'))
    h=read(run)
    assert h['inputs'][:7]==parents()[:7]
    arms=h['arms']
    qs=[];quality=[];directions=[]
    for i,(r,u,v) in enumerate(zip(panel(ref,'pilot'),old,jobs,strict=True)):
        assert v['id']==u['id']==r['id'] and v['questions']==[q['id'] for q in r['questions']]
        assert v['right']==u['arms']['neutral.copy']['right'] and v['template']==u['arms']['neutral.copy']['template']
        a=v['arms']
        assert set(a)==set(arms) and len(a)==10 and len({x['pos'] for x in a.values()})==2
        assert all((z['pos']==a['mean.br']['pos'])==k.endswith('.br') for k,z in a.items())
        for k in ('mean','tl','br'):
            assert a[k+'.br']['left']==a[k+'.tl']['left']
        for k,past in [('match','match'),('wrong','wrong'),('mean.tl','copy')]:
            assert a[k]['answers']==u['arms']['neutral.'+past]['answers']
        for k,z in a.items():
            quality.append(dict(i=i,source=r['source'],arm=k,status=r['status'],cos=z['cos'],
                        mae=z['info'].get('mae',0),maximum=z['info'].get('maximum',0)))
        for j,q in enumerate(r['questions']):
            t=TASK[q['task']]
            bad=r['status']=='abnormal'
            if t=='ad':
                assert len(q['options'])==2
                text=q['options'][ord(q['answer'])-65].strip().lower()
                directions.append(dict(i=i,bad=bad,answer=text,options=q['options'],prompt=q['prompt'],
                             literal=text.startswith('yes' if bad else 'no')))
                t+='.'+('bad' if bad else 'good')
            by={}
            for k,z in a.items():
                w=z['answers'][j]
                k0=item(q,w,h['tokens'])
                by[k]=dict(**k0,text=u['arms']['neutral.copy']['text'][j],rows=98,generated=len(w['tokens']))
                if t.startswith('ad.'):
                    assert k0['valid']
                    by[k].update(signed=k0['margin']*(1 if bad else -1),alarm=int(bool(k0['hit'])==bad))
            qs.append(dict(i=i,source=r['source'],group=r['status'],task=t,by=by))
    assert len(qs)==119
    save('directions.json',directions)
    return qs,quality,arms

def main():
    qs,quality,arms=observations()
    groups={'all':qs,'other':[x for x in qs if not x['task'].startswith('ad.')]}
    for task in sorted({x['task'] for x in qs}):groups[task]=[x for x in qs if x['task']==task]
    assert len(groups['ad.bad'])==16 and len(groups['ad.good'])==8
    broad=[];summ=[];changes=[];ad=[];decomp=[];detail=[]
    base='mean.tl'
    pairs=[(base,k) for k in arms if k!=base]+[('tl.tl','tl.br'),('br.tl','br.br'),
          ('mean.br','br.br'),('mean.br','tl.br'),('tl.tl','br.br')]
    for arm in arms:
        ag=[v for v in quality if v['arm']==arm]
        broad.append(dict(arm=arm,cos=mean(t['cos'] for t in ag),
            mae=mean(t['mae'] for t in ag) if arm.startswith('gamma') else '',
            maxdiff=max(t['maximum'] for t in ag) if arm.startswith('gamma') else '',
            **{k:sum(x['by'][arm]['hit'] for x in g) for k,g in groups.items()}))
    for k,g in groups.items():
        for arm in arms:
            summ.append(dict(group=k,arm=arm,**totals(g,arm)))
        for b,a in pairs:
            changes.append(dict(group=k,**contrast(g,b,a)))
        if not k.startswith('ad.'):continue
        for x in g:
            detail.append(dict(group=k,i=x['i'],source=x['source'],**{a:x['by'][a]['signed'] for a in arms}))
        for b,a in [(base,base),*pairs]:
            y=[x['by'][a] for x in g]
            z=[x['by'][b] for x in g]
            diff=[p['signed']-q['signed'] for p,q in zip(y,z,strict=True)]
            ad.append(dict(group=k,base=b,arm=a,n=len(g),alarms=sum(r['alarm'] for r in y),
               add=sum(p['alarm']>q['alarm'] for p,q in zip(y,z)),remove=sum(p['alarm']<q['alarm'] for p,q in zip(y,z)),
               mean=mean(p['signed'] for p in y),dmean=mean(diff),median=median(diff),inc=sum(v>0 for v in diff),
               dec=sum(v<0 for v in diff),minimum=min(diff),maximum=max(diff)))
        for content in ('tl','br'):
            values=[]
            for x in g:
                def m(name):return x['by'][name]['signed']
                effect=m(content+'.br')-m(content+'.tl')-m('mean.br')+m('mean.tl')
                values.append(effect)
            decomp.append(dict(group=k,content=content,n=len(values),avg=mean(values),med=median(values),
                  positive=sum(v>0 for v in values),negative=sum(v<0 for v in values)))
    table('hits.csv',broad);table('by_task.csv',summ);table('moves.csv',changes)
    table('alerts.csv',ad);table('interactions.csv',decomp);table('details.csv',detail)
    save('summary.json',dict(inputs=parents(),n=len(qs),groups={k:len(g) for k,g in groups.items()},old=357,
        matched='neutral.match',copy=base))
if __name__=='__main__':main()
