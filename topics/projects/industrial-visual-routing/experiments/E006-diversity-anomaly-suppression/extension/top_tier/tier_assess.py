"""P20b. Which ordinal band changes precision, coverage and false alarms?"""
import argparse
from collections import defaultdict
from itertools import product
import sys

import numpy as np
from common6 import ALL,DS,require,run_dir
from statistics6 import read_calibration
import tier_replay as study
import control_bands as cb
import decision_assessment as stats
from width_analysis import ap_parts

p=study.design
NAME='tier-assess-'
DEV=('TT2647','TT2494')
ORIGIN=p.key('MS1339','Min4',2.)
FOCUS=(*DEV,ORIGIN,p.key('MS1339','Min4',2.,'top'),p.key('MS1339','Min4',2.,'cap',0.),
        p.key('mean','Min4',1.125,'top'),p.key('mean','Min4',1.125,'cap',0.))


def families():
    a=p.PATHS[1:]
    out=dict(focus=[(k,b) for k in FOCUS for b in ('AP192',p.P3,'PC_MAP_1')],
             AP192=[(k,'AP192') for k in a],previous=[(k,p.P3) for k in a],
             offset=[(k,'ONLY_'+k) for k in a],removed=[('REM_'+k,'AP192') for k in a],
             top=[],lower=[],minimum=[],matched=[],cap=[],vs_cap=[],endpoint=[])
    for s,k,t in product(p.SOURCE,p.L4,p.T):
        base=p.key(s,k,t)
        for rule in ('top','lower'):
            out[rule].append((p.key(s,k,t,rule),base))
        out['vs_cap'].append((p.key(s,k,t,'top'),p.key(s,k,t,'cap',0.)))
        out['minimum'].append((p.key('minimum',k,t),base))
        for g in p.GAP:
            cap=p.key(s,k,t,'cap',g)
            out['cap'].append((cap,base))
            out['matched'].append((cap,p.key(s,k,t,'matched',g)))
    for s,k,t,r,g in p.SEEN:
        if k=='Min4':
            out['endpoint'].append((p.key(s,k,t,r,g),p.key(s,'U4',t,r,g)))
    return out


def contrasts():
    central=tuple(t for t in p.T if 1<=t<=3)
    out=dict(interaction=[],central=[],central_only=[],central_removed=[])
    for s,k in product(p.SOURCE,p.L4):
        for t in p.T:
            joint=[(p.key('minimum',k,t),1.),(p.key(s,k,t),1.),
                   (p.key(s,k,t,'top'),-1.),(p.key(s,k,t,'lower'),-1.)]
            out['interaction'].append((f'{s}_{k}_{t}',joint))
        for name in ('top','lower','cap','matched','cap_vs_match'):
            key=f'{s}_{k}_{name}'
            for f,prefix in [('central',''),('central_only','ONLY_'),('central_removed','REM_')]:
                terms=[]
                for t in central:
                    base=p.key(s,k,t)
                    rule=name
                    if rule=='cap_vs_match':
                        base=p.key(s,k,t,'matched',0.)
                        rule='cap'
                    a=p.key(s,k,t,rule,0. if rule in ('cap','matched') else '')
                    terms.extend([(prefix+a,1./len(central)),(prefix+base,-1./len(central))])
                out[f].append((key,terms))
    return out


def treatment(ds,q,x,meta,est,cal):
    maps=study.prior.prior.prior.maps
    z=maps.fields('test',ds,maps.check())[:,study.INDEX]
    out=defaultdict(list)
    groups=defaultdict(list)
    for j,(s,k,t,r,g) in enumerate(p.SEEN,1):
        groups[s,t].append((j,k,r,g))
    cats=sorted({r['category'] for r in q})
    count=len(p.PATHS)
    totals=np.zeros((2,count))
    for c in cats:
        idx=np.flatnonzero([r['category']==c for r in q])
        y=np.array([bool(q[i]['gold']) for i in idx])
        micro=np.array([bool(q[i].get('micro')) for i in idx])
        choices=meta['choices'][idx]
        refs=study.normal_features(ds,c)
        book=p.old.prior.endpoints(study.normal_response(ds,c))[0]
        b,lev=p.interventions(z[idx],refs)
        flags=x[idx,len(ALL):len(ALL)+count]>np.array([cal.cuts[c][a] for a in p.PATHS])
        for (s,t,g),r in lev.items():
            cap=b[s,t,'cap',g]==3
            match=b[s,t,'matched',g]==3
            out['frequency'].append(dict(dataset=ds,category=c,signal=s,threshold=t,gap=g,**r,
                  test_n=len(y),test_top=int((b[s,t,'base','']==3).sum()),
                  cap=int(cap.sum()),matched=int(match.sum()),disagree=int((cap!=match).sum()),
                  cap_only_pos=int((cap&~match&y).sum()),cap_only_neg=int((cap&~match&~y).sum()),
                  match_only_pos=int((match&~cap&y).sum()),match_only_neg=int((match&~cap&~y).sum())))
        for (s,t),lst in groups.items():
            src=b[s,t,'base','']
            high=src==3
            js=np.array([r[0] for r in lst])
            score=x[np.ix_(idx,len(ALL)+js)]
            low_part,high_part=ap_parts(y,score,high)
            totals[0,js]+=low_part
            totals[1,js]+=high_part
            for l,(j,k,r,g) in enumerate(lst):
                before=p.PATHS.index(p.key(s,k,t))
                now=b[s,t,r,g]
                require(np.array_equal(p.HOST[book[k][now]],choices[:,j]),'incorrect endpoint')
                down=(now<3)&high
                change=choices[:,j]!=choices[:,before]
                recover=flags[:,j]&~flags[:,before]
                loss=~flags[:,j]&flags[:,before]
                out['transfers'].append(dict(dataset=ds,category=c,arm=p.PATHS[j],base=p.PATHS[before],
                        top_n=int(high.sum()),top_pos=int((high&y).sum()),top_micro=int((high&micro).sum()),
                        drop=int(down.sum()),drop_pos=int((down&y).sum()),drop_micro=int((down&micro).sum()),
                        level_change=int((now!=src).sum()),endpoint_change=int(change.sum()),
                        gain=int((recover&micro).sum()),loss=int((loss&micro).sum()),
                        gained_below=int((recover&micro&~high).sum()),lost_below=int((loss&micro&~high).sum()),
                        removed_fp=int((loss&~y).sum()),new_fp=int((recover&~y).sum()),
                        low_ap=low_part[l],high_ap=high_part[l]))
    totals/=len(cats)
    np.testing.assert_allclose(totals[:,1:].sum(0),est['ap'][0,len(ALL)+1:len(ALL)+count],rtol=0,atol=1.e-12)
    require(len(out['transfers'])==len(cats)*(count-1) and
            len(out['frequency'])==len(cats)*len(p.SOURCE)*len(p.T)*len(p.GAP),'treatment accounting')
    return dict(out)


def diagnostics(ds,q,x,meta,est):
    cuts=run_dir(study.tag('cal',ds))/'cuts.json'
    out=treatment(ds,q,x,meta,est,read_calibration(cuts))
    out['screens']=cb.screen(ds,p.ARMS,p.PATHS,est,cuts,q,x)
    out['limits']=cb.radii(ds,p.ARMS,p.PATHS,est)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--mode',choices=('run','tables','audit'),default='run')
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    stats.run(sys.modules[__name__],a.dataset,a.mode,a.workers,a.verify)
