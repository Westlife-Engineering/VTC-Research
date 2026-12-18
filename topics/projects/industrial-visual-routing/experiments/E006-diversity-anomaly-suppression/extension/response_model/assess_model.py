"""P7 matched baselines and response prediction transfer. Diagnostics never enter a selector."""
import argparse
import sys
import numpy as np

from common6 import DS, require
import replay_model as study
from profiles import accuracy, normal_response
import decision_assessment as stats

NAME='model-assess-'
p=study.design


def families():
    return dict(primary=[(a,'AP192') for a in p.PRIMARY],
            AP192=[(a,'AP192') for a in p.PATHS],
            expert=[(a,'AnomalyDINO672') for a in p.PATHS],
            previous=[(a,p.P3) for a in p.PATHS if a!=p.P3],
            matched=[(a,p.matched(a)) for a in p.PATHS if p.DESIGN[a]['mode']!='global'],
            offset=[(a,'ONLY_'+a) for a in p.PATHS],
            removed=[('REM_'+a,'AP192') for a in p.PATHS],
            restricted=[(a,p.change(a,menu='all')) for a,v in p.DESIGN.items() if v['group']=='restricted'],
            reverse=[(a,p.change(a,mode='anti' if v['mode']=='relative' else 'adaptive_anti'))
                     for a,v in p.DESIGN.items() if v['group']=='core' and v['mode'] in ('relative','adaptive')])


def contrasts():
    base=[a for a,r in p.DESIGN.items() if r['group']=='core' and r['mode']=='global']
    w=1./len(base)
    interaction=[]
    for a in base:
        for sign,u,v in (('plus','joint','common'),('minus','reverse_joint','reverse')):
            interaction.append((a+'_'+sign,[(p.change(a,mode=u),1.),(p.change(a,mode=v),-1.),
                                             (p.change(a,mode='relative'),-1.),(a,1.)]))
    avg=[(mode,[(p.change(a,mode=mode),w) for a in base]+[(a,-w) for a in base])
         for mode in p.MODES if mode!='global']
    return dict(interactions=interaction,average=avg)


def diagnostics(ds,q,x,meta,est):
    observed=x[:,p.HOST]
    aux=meta['features']
    b=aux[:,[0]]
    e=aux[:,1+len(p.SIG):]
    require(e.shape==observed.shape and np.abs(e.sum(1)).max()<=1.e-12,'residual shape')
    cat=np.array([s['category'] for s in q])
    normal=np.array([not s['gold'] for s in q])
    results=[]
    for k in sorted(set(cat)):
        mu=normal_response(ds,k).mean(0)
        for label,use in (('normal',normal&(cat==k)),('defect',~normal&(cat==k))):
            true=observed[use]-mu
            shared=true.mean(1,keepdims=True)
            resid=true-shared
            def corr(u,v):
                u=u-u.mean()
                v=v-v.mean()
                return (u*v).sum()/max(1.e-12,np.linalg.norm(u)*np.linalg.norm(v))
            base=np.broadcast_to(mu,true.shape)
            for mode,values in (('global',base),('predicted',base+b[use]+e[use])):
                metrics=accuracy(values,observed[use])
                results.append(dict(dataset=ds,category=k,subset=label,mode=mode,
                    common_corr=corr(b[use],shared),residual_corr=corr(e[use],resid),**metrics))
    return dict(diagnostics=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--mode',choices=('run','tables','audit'),default='run')
    parser.add_argument('--verify',action='store_true')
    a=parser.parse_args()
    stats.run(sys.modules[__name__],a.dataset,a.mode,a.workers,a.verify)
