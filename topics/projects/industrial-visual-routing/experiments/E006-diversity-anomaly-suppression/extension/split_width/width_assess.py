"""P20. Paired widths, treatment interactions, decomposition by risk band and joint controls."""
import argparse
import sys

from common6 import DS,require
import width_replay as study
import width_analysis as diag
import decision_assessment as stats

p=study.design
NAME='width-assess-'
DEV=p.SEEN[3,1.,4.]
FOCUS=(p.SEEN[2,16.,4.],p.SEEN[4,16.,4.],DEV)


def families():
    out=dict(focus=[(a,b) for a in FOCUS for b in ('AP192',p.P3,p.ORIGINS[p.DESIGN[a]['context']],
             p.SEEN[p.DESIGN[a]['context'],p.DESIGN[a]['high'],p.DESIGN[a]['low']])],
             AP192=[(a,'AP192') for a in p.PATHS],
             previous=[(a,p.P3) for a in p.PATHS if a!=p.P3],
             offset=[(a,'ONLY_'+a) for a in p.PATHS],
             removed=[('REM_'+a,'AP192') for a in p.PATHS],
             origin=[],opposite=[],low_only=[],high_only=[])
    for i,(*_,ref) in enumerate(p.SETTINGS):
        for low,high in p.WIDTHS:
            a=p.SEEN[i,low,high]
            if a!=p.ORIGINS[i]:
                out['origin'].append((a,p.ORIGINS[i]))
            if p.W.index(low)>p.W.index(high):
                out['opposite'].append((a,p.SEEN[i,high,low]))
            if high!=ref:
                out['low_only'].append((a,p.SEEN[i,low,ref]))
            if low!=ref:
                out['high_only'].append((a,p.SEEN[i,ref,high]))
    return out


def contrasts():
    out=dict(interactions=[],shift_interactions=[],residual_interactions=[])
    for i in range(len(p.SETTINGS)):
        for a,b in [(16,4),(4,1),(1,0),('flat',0)]:
            label=f'ctx{i}_wide{a}_narrow{b}'
            terms=[(p.SEEN[i,a,a],1.),(p.SEEN[i,b,b],1.),(p.SEEN[i,a,b],-1.),(p.SEEN[i,b,a],-1.)]
            for k,prefix in zip(out,('','ONLY_','REM_'),strict=True):
                out[k].append((label,[(prefix+id,w) for id,w in terms]))
    return out


def diagnostics(ds,q,x,meta,est):
    maps=study.prior.maps
    z=p.fields(maps.fields('test',ds,maps.check()))
    out=diag.response(ds,q,x,meta,est,z)
    out['screens']=diag.control_limits(ds,q,x,est,study.tag('cal',ds))
    out['limits']=list(diag.radii(ds,est))
    require(len(out['limits'])==len(est)*(len(p.SETTINGS)+1),'control family')
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--mode',choices=('run','tables','audit'),default='run')
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    stats.run(sys.modules[__name__],a.dataset,a.mode,a.workers,a.verify)
