"""MP01 preflight: independent initial turns already generated, no new model calls."""
from collections import Counter
import re
from common import save
from multitask.grade import collect
from scorecard import read,parents,table

TASKS=('class','loc','describe')
PAIRS=(('class','describe'),('class','loc'),('loc','class'))


def inputs(run):
    h=read(run)
    data,model=collect(h['inputs'][:-1])
    rows=[(r,d,{k:(i,v) for i,(k,v) in enumerate(q)}) for r,d,q in data if 'ad.bad' in dict(q)]
    assert len(rows)==96 and model==h['model']
    assert all(set(g)=={'ad.bad','reason',*TASKS} for _,_,g in rows)
    return rows,model


def main():
    tab,shapes=[],Counter()
    for rid in parents()[:2]:
        rows,model=inputs(rid)
        for arm in ('mean','local'):
            for first in TASKS:
                c=Counter()
                for r,d,g in rows:
                    i,v=g[first]
                    high,low=[v[a] for a in ('full',arm)]
                    valid=high['valid'] and low['valid']
                    diff=valid and high['resp']!=low['resp']
                    flip=high['hit']!=low['hit']
                    raws=[d['arms'][a]['answers'][i]['raw'] for a in ('full',arm)]
                    fmt=[re.sub(r'\b[A-E]\b','@',z) for z in raws]
                    c.update(n=1,valid=int(valid),different=int(diff),flip=int(flip),
                             loss=high['hit']*(1-low['hit']),gain=low['hit']*(1-high['hit']),
                             rawdiff=int(raws[0]!=raws[1]),formatdiff=int(fmt[0]!=fmt[1]),
                             changed_format=int(diff and fmt[0]!=fmt[1]),pilot=int(diff and r is not None and d['id'] in pilot_ids(rows)))
                    for j,s in enumerate(fmt):
                        shapes[model,arm,first,('full',arm)[j],repr(s)] += 1
                tab.append(dict(model=model,arm=arm,task=first,**c))
    table('opportunity.csv',tab)
    table('format.csv',[dict(model=m,arm=a,task=t,read=h,pattern=f,count=n) for (m,a,t,h,f),n in shapes.items()])
    save('summary.json',dict(inputs=parents(),n=96,table=tab))


def pilot_ids(rows):
    return {r['id'] for r,d,g in rows[:16]}


if __name__=='__main__':
    main()
