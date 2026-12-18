"""P15 estimates with the original stratified paired resampling."""
from collections import defaultdict
import argparse
import sys

from common6 import DS,require
import equal_replay as study
import decision_assessment as stats
import analytic

p=study
NAME='equal-assess-'


def side(g,s,d):
    return [p.POS[g,s,d,i] for i in p.SEEDS]


def families():
    actual=p.PATHS[1:]
    opposing=[(p.POS[g,s,d,i],p.POS[g,s,e,i])
              for g,s in p.GRID for d,e in zip(p.SIDE[::2],p.SIDE[1::2],strict=True) for i in p.SEEDS]
    return dict(AP192=[(a,'AP192') for a in actual],expert=[(a,'AnomalyDINO672') for a in actual],
        previous=[(a,p.P3) for a in actual],offset=[(a,'ONLY_'+a) for a in actual],
        removed=[('REM_'+a,'AP192') for a in actual],opposed=opposing)


def effect(g,s,d,e,scale=1.,prefix=''):
    return [(prefix+a,sign*scale/len(p.SEEDS)) for name,sign in [(d,1.),(e,-1.)] for a in side(g,s,name)]


def contrasts():
    tables=defaultdict(list)
    for g,s in p.GRID:
        for d,e in zip(p.SIDE[::2],p.SIDE[1::2],strict=True):
            label=side(g,s,d)[0]
            terms=effect(g,s,d,e)
            for key,pre in [('direction',''),('removed_gap','REM_'),('offset_gap','ONLY_')]:
                tables[key].append((label,effect(g,s,d,e,prefix=pre)))
            for z in (d,e):
                path=side(g,s,z)
                tables['vs_ap'].append((path[0],[(a,1./len(path)) for a in path]+[('AP192',-1.)]))
            if g!=p.GROUP[0]:
                old=p.GROUP[p.GROUP.index(g)-1]
                tables['tighter'].append((label,terms+effect(old,s,d,e,-1.)))
            if g==p.GROUP[-1]:
                tables['strongest'].append((label,terms+effect(p.GROUP[0],s,d,e,-1.)))
            if s:
                old=p.DOSES[p.DOSES.index(s)-1]
                tables['increment'].append((label,terms+effect(g,old,d,e,-1.)))
            if d=='rise':
                tables['interaction'].append((label,terms+effect(g,s,'high','low',-1.)))
    require({k:len(v) for k,v in tables.items()}==dict(direction=56,removed_gap=56,offset_gap=56,
            vs_ap=112,tighter=42,strongest=14,increment=48,interaction=28),'family design')
    return dict(tables)


def diagnostics(ds,q,x,meta,est):
    return analytic.analytic(ds,q,x,meta)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--mode',choices=('run','tables','audit'),default='run')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    stats.run(sys.modules[__name__],a.dataset,a.mode,a.workers,a.verify)
