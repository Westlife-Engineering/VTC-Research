"""Predeclared development and confirmation decisions. No ranking of ablation controls."""
from __future__ import annotations

from signalops.statistics import EPSILON

H='Harmonic'
SHIFT=H+'Shift'
WEIGHT=H+'Weight'
Q='Q11'
SPATIAL='Q19'
GRAD='Q01'
STRENGTH=[GRAD,'Q02','Q03','Q04',WEIGHT]


def lookup(rows):
    index={}
    for row in rows:
        k=(row['db'],row['arm'],row['metric'],row['method'],row['control'])
        if k in index:
            raise ValueError('duplicate comparison')
        index[k]=row

    def select(m,c,metric='coverage',db='real',arm='M'):
        r=index[db,arm,metric,m,c]
        if r['delta'] is None or not r['paired_groups']:
            raise ValueError('no support for required comparison')
        return r
    return select


def triggers(rows):
    get=lookup(rows)
    better=get(H,SHIFT,'top01')['delta']>EPSILON
    deficits=[c for c in [SPATIAL,WEIGHT] if get(H,c)['delta']<=EPSILON or get(H,c,'miss')['delta']>EPSILON]
    beaten=[[m,c] for m in (H,Q) for c in [SPATIAL,*STRENGTH] if get(m,c)['delta'] < -EPSILON]
    return dict(trigger_a1=better and bool(deficits),trigger_a2=bool(beaten),
                top01_above_shift=better,coverage_or_miss_deficits=deficits,negative_pairs=beaten)


def screen(rows,candidates,stage):
    if stage not in ('A','B') or (stage=='B' and len(candidates)>1):
        raise ValueError('not a development screen')
    get=lookup(rows)
    scored=[]
    for candidate in candidates:
        m,parent=candidate['method'],candidate['parent']
        test=get(m,parent)
        checks=dict(gain=test['delta']>=.01-EPSILON,groups=test['change_groups']>=5,
                    miss=get(m,parent,'miss')['delta']<=EPSILON)
        if stage=='A':
            checks['leave_one']=test['worst_omission'] is not None and test['worst_omission']>EPSILON
        else:
            checks['spatial']=get(m,SPATIAL)['delta']>EPSILON
        scored.append(dict(candidate=candidate,checks=checks,passes=all(checks.values()),
                           worst=test['worst_omission'],delta=test['delta'],
                           miss=get(m,parent,'miss')['delta'],changed=test['change_groups']))
    passed=sorted([r for r in scored if r['passes']],key=lambda r:(-(r['worst'] or 0),r['candidate']['method']))
    return dict(selected=passed[0]['candidate'] if passed else None,screen=scored)


def family(candidate):
    pairs=[(Q,GRAD),(H,SPATIAL)]
    if candidate is not None:
        m=candidate['method']
        pairs.append((m,SPATIAL))
        if candidate['parent']!=SPATIAL:
            pairs.append((m,candidate['parent']))
    return pairs


def final(rows,candidate):
    out=[]
    get=lookup(rows)
    for m,c in family(candidate):
        coverage=get(m,c,db='main')
        miss=get(m,c,'miss',db='main')
        by={db:get(m,c,db=db)['delta'] for db in ['real','visa']}
        assert coverage['bonferroni_m']==4 and coverage['expected_dbs']==2
        assert abs(coverage['delta']-sum(by.values())/2)<=EPSILON
        checks=dict(lower=coverage['status']=='eligible' and coverage['simultaneous_low'] is not None
                    and coverage['simultaneous_low']>EPSILON,
                    gain=coverage['delta']>=.01-EPSILON,real=by['real']>EPSILON,visa=by['visa']>EPSILON,
                    miss=miss['delta']<=EPSILON,leave_one=coverage['worst_omission'] is not None
                    and coverage['worst_omission']>EPSILON)
        out.append(dict(method=m,control=c,delta=coverage['delta'],real=by['real'],visa=by['visa'],
                        lower=coverage['simultaneous_low'],upper=coverage['simultaneous_high'],
                        worst=coverage['worst_omission'],miss=miss['delta'],checks=checks,passes=all(checks.values())))
    return dict(selected=candidate,confirm=out,family=4,unused=4-len(out))
