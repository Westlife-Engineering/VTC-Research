"""Paired questions and image-level changes. A question variant is never a new observed item."""
from collections import Counter,defaultdict
from statistics import mean
from common import save,parent_file,read_jsonl
from scorecard import read,table,parents
from multitask.panel import panel
from multitask.grade import TASK,ALL,item
from multitask.release import SOURCES
from normalpair.design import CONTENTS,CUES,assign

def aligned():
    ref,_,mf,mk,lock,pair=parents()[:6]
    rows=panel(ref,'pilot')
    jobs=read_jsonl(parent_file(pair,'answers.jsonl'))
    prior=read_jsonl(parent_file(mf,'answers.jsonl'))
    mid={r['id']:r for r in read_jsonl(parent_file(mk,'answers.jsonl'))}
    h=read(pair)
    assert h['inputs'][:5]==parents()[:5] and h['n']==24 and h['questions']==119
    other=assign(rows)
    arms=['mean','mean2']+[cue+'.'+c for cue in CUES for c in CONTENTS]
    qs=[]
    for i,(r,z,d) in enumerate(zip(rows,prior,jobs,strict=True)):
        assert d['id']==r['id']==z['id'] and d['questions']==z['questions']==[q['id'] for q in r['questions']]
        assert rows[other[i]]['id']==d['wrong'] and set(d['arms'])==set(arms)
        old=mid[r['id']]
        m=d['arms']
        for a,v in [('mean',z),('mean2',old)]:
            assert m[a]['answers']==v['arms'][a]['answers'] and m[a]['text']==v['text']
        base=m['compare.match']
        for a in arms[2:]:
            cue,c=a.split('.')
            assert m[a]['rows']==98 and m[a]['text']==base['text']
            assert m[a]['right']==z['arms']['mean']['content']
            assert m[a]['template']==m[cue+'.match']['template']
            assert m[a]['left']==m['compare.'+c]['left']
        assert m['compare.copy']['left']==base['right']
        assert m['compare.wrong']['left']==jobs[other[i]]['arms']['compare.match']['left']
        assert len(set(m['compare.'+c]['left'] for c in CONTENTS))==3
        for j,q in enumerate(r['questions']):
            task=TASK[q['task']]
            if task=='ad':task+='.bad' if r['status']=='abnormal' else '.good'
            by={}
            for arm,u in m.items():
                v=u['answers'][j]
                by[arm]=dict(**item(q,v,h['tokens']),text=u['text'][j],rows=u['rows'],generated=len(v['tokens']))
            qs.append(dict(i=i,source=r['source'],group=r['status'],q=q['id'],task=task,by=by))
    assert len(qs)==119 and len({x['q'] for x in qs})==119
    return arms,qs

def byimg(qs):
    groups=defaultdict(list)
    for q in qs:groups[q['i']].append(q)
    return list(groups.values())

def totals(qs,a):
    vals=[q['by'][a] for q in qs]
    groups=byimg(qs)
    return dict(n=len(vals),images=len(groups),**{k:sum(z[k] for z in vals)
       for k in ('hit','strict','tie','valid','limit','rows','text','generated')},
       margin=mean(v['margin'] for v in vals),allhit=sum(all(v['by'][a]['hit'] for v in g) for g in groups),
       macro=mean(mean(x['by'][a]['hit'] for x in g) for g in groups))

def contrast(qs,b,a):
    pairs=[(q['by'][b],q['by'][a]) for q in qs]
    gg=byimg(qs)
    dm=[sum(q['by'][a]['hit']-q['by'][b]['hit'] for q in g) for g in gg]
    swing=[{q['by'][a]['hit']-q['by'][b]['hit'] for q in g} for g in gg]
    return dict(base=b,to=a,n=len(qs),images=len(dm),mixed=sum({-1,1}<=x for x in swing),
          change=sum(x['resp']!=y['resp'] for x,y in pairs),
          gain=sum(y['hit'] and not x['hit'] for x,y in pairs),
          loss=sum(x['hit'] and not y['hit'] for x,y in pairs),
          plus=sum(v>0 for v in dm),minus=sum(v<0 for v in dm),
          delta=mean(y['margin']-x['margin'] for x,y in pairs))

def main():
    arms,qs=aligned()
    groups={'all':qs}
    for k in ['abnormal','normal',*ALL]:
        groups[k]=[r for r in qs if k in (r['task'],r['group'])]
    assert all(groups.values())
    for source in SOURCES:groups[source]=[r for r in qs if r['source']==source]
    totals_by=[];wide=[];moves=[];cases=[];rescue=[]
    for arm in arms:
        wide.append(dict(arm=arm,**{k:sum(t['by'][arm]['hit'] for t in g) for k,g in groups.items()}))
    main='compare.match'
    steps=[(a,main) for a in ('mean','mean2','compare.copy','compare.wrong','neutral.copy')]
    for cue in CUES:
        steps.append((cue+'.wrong',cue+'.match'))
        steps.append((cue+'.copy',cue+'.match'))
    for t in CONTENTS:
        for b,a in [('neutral','show'),('neutral','othercmp'),('show','compare'),('othercmp','compare')]:
            steps.append((b+'.'+t,a+'.'+t))
    steps.extend([('mean','mean2'),('mean','neutral.copy'),('mean2','neutral.copy')])
    for k,g in groups.items():
        for a in arms:
            totals_by.append(dict(group=k,arm=a,**totals(g,a)))
        for b,a in dict.fromkeys(steps):
            moves.append(dict(group=k,**contrast(g,b,a)))
        for base in ('mean','mean2'):
            for comp in ('compare.copy','compare.wrong','neutral.copy'):
                dt=Counter((r['by'][base]['hit'],r['by'][main]['hit'],r['by'][comp]['hit']) for r in g)
                rescue.append(dict(group=k,base=base,control=comp,n=len(g),unique_gain=dt[0,1,0],
                   common_gain=dt[0,1,1],unique_loss=dt[1,0,1],common_loss=dt[1,0,0]))
    interactions=[]
    for k,g in groups.items():
        for comp in ('wrong','copy'):
            for base,enhanced in [('neutral','show'),('othercmp','compare'),('neutral','othercmp'),('show','compare')]:
                def effect(row):
                    u=row['by']
                    def diff(cue):
                        return u[cue+'.match']['hit']-u[cue+'.'+comp]['hit']
                    return diff(enhanced)-diff(base)
                v=[effect(row) for row in g]
                im=[sum(map(effect,gg)) for gg in byimg(g)]
                interactions.append(dict(group=k,control=comp,base=base,enhanced=enhanced,
                    n=len(g),images=len(im),interaction=sum(v),
                    positive=sum(x>0 for x in v),negative=sum(x<0 for x in v),
                    plus=sum(x>0 for x in im),minus=sum(x<0 for x in im)))
    table('interaction.csv',interactions)
    for r in qs:
        cases.append(dict(**{k:r[k] for k in ['i','source','group','q','task']},**{a:r['by'][a]['hit'] for a in arms}))
    table('totals.csv',totals_by);table('summary.csv',wide);table('changes.csv',moves)
    table('cases.csv',cases);table('rescue.csv',rescue)
    save('summary.json',dict(inputs=parents(),arms=arms,n=24,questions=len(qs),matched=wide[2],groups={k:len(v) for k,v in groups.items()}))
if __name__=='__main__':main()
