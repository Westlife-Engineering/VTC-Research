"""P12. Actual sampled answer metrics, signed contrasts, moment and analytic probability audits."""
from collections import defaultdict
import argparse
import sys

from common6 import DS,require
import replay_moments as study
import decision_assessment as stats
import expectation

p=study.design
NAME='moment-assess-'


def families():
    actual=p.PATHS[1:]
    opposing=[(p.arm(g,u,True,b,s),p.arm(g,u,False,b,s)) for g,u,b in p.PAIRS for s in p.SEEDS]
    return dict(AP192=[(a,'AP192') for a in actual],expert=[(a,'AnomalyDINO672') for a in actual],
        previous=[(a,p.P3) for a in actual],offset=[(a,'ONLY_'+a) for a in actual],
        removed=[('REM_'+a,'AP192') for a in actual],opposed=opposing)


def side(g,u,b,d,scale=1.,prefix=''):
    return [(prefix+p.arm(g,u,d,b,s),scale/len(p.SEEDS)) for s in p.SEEDS]


def effect(g,u,b,scale=1.,prefix=''):
    return side(g,u,b,True,scale,prefix)+side(g,u,b,False,-scale,prefix)


def contrasts():
    output=defaultdict(list)
    for g,u,b in p.PAIRS:
        a=p.arm(g,u,True,b)
        for k,prefix in [('mean_direction',''),('mean_only','ONLY_'),('mean_removed','REM_')]:
            output[k].append((a,effect(g,u,b,prefix=prefix)))
        for d in (True,False):
            output['mean_parent'].append((p.arm(g,u,d,b),side(g,u,b,d)+[('AP192',-1.)]))
        if b:
            output['risk_control'].append((a,effect(g,u,True)+effect(g,u,False,-1.)))
        elif g!='count':
            old=p.GROUP[p.GROUP.index(g)-1]
            output['constraint'].append((a,effect(g,u,b)+effect(old,u,b,-1.)))
    require([len(output[k]) for k in ('mean_direction','mean_parent','mean_removed','mean_only',
            'constraint','risk_control')]==[252,504,252,252,177,16],'contrast grid')
    return dict(output)


def diagnostics(ds,q,x,meta,est):
    return expectation.analytic(ds,q,x,meta)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--mode',choices=('run','tables','audit'),default='run')
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    stats.run(sys.modules[__name__],a.dataset,a.mode,a.workers,a.verify)
