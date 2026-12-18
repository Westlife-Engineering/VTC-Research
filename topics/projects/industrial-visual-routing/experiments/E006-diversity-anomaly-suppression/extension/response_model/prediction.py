"""Use only moments of the leave-image-out normal library to interpolate route-specific readout."""
import argparse
import time
import numpy as np

from analysis6 import checked_csv
from common6 import cohort, keyset, require
from stage6 import load_scores
from verification.archived import install
import appearance
from profiles import accuracy
from summary_fields import HOST, records, summarize

METHODS=(.01,.1,1.,10.)
RES={'layout':('shape','grid'),'shape':('shape',),'grid':('grid',),'color':('color',),
     'signal':('anomaly','tail'),'anomaly':('anomaly',),'tail':('tail',),
     'image':('shape','grid','color'),'support':('shape','grid','anomaly','tail'),
     'all':('shape','grid','color','anomaly','tail')}
GLOBAL={'bright':('bright',),'scene':('scene',),'field':('field',),'coverage':('coverage',),
        'rgb':('bright','scene'),'all':('bright','scene','field','coverage')}


def parts(y):
    mu=y.mean(0)
    delta=y-mu
    common=delta.mean(1,keepdims=True)
    return mu,common,delta-common


def double_center(x,n):
    centered=x-x.mean(1,keepdims=True)
    return centered-centered[:n].mean(0,keepdims=True)


def standardized(raw,n,conditional):
    z=double_center(raw,n) if conditional else raw-raw[:n].mean(0,keepdims=True)
    sample=z[:n].reshape(-1,z.shape[-1])
    scale=np.sqrt(np.square(sample).mean(0))
    low=max(1.e-8,np.median(scale)*1.e-4)
    y=np.clip(z/np.maximum(low,scale),-5.,5.)
    y=double_center(y,n) if conditional else y-y[:n].mean(0,keepdims=True)
    return y/np.sqrt(y.shape[-1])


def cross_moment(x,y,ridge):
    """Reference row Gram matrix has mean diagonal near one. No iterative updates."""
    require(x.ndim==2 and x.shape[0]>len(y)>0 and y.ndim==1 and np.isfinite(y).all()
            and np.isfinite(x).all() and ridge>0,'normal response interpolation')
    r=x[:len(y)]
    if r.shape[1]<=r.shape[0]:
        gram=r.T@r
        rhs=r.T@y
        result=np.linalg.solve(gram+np.eye(len(gram))*ridge,rhs)
    else:
        gram=r@r.T
        result=r.T@np.linalg.solve(gram+np.eye(len(gram))*ridge,y)
    return x[len(y):]@result


def estimate(dataset,observed,spec,conditional):
    n,m=observed.shape
    mu,b,e=parts(observed)
    y=(e if conditional else b).ravel()
    combinations=RES if conditional else GLOBAL
    fields={k:standardized(v,n,conditional) for k,v in dataset.items()}
    for key,alpha in spec:
        keys=combinations[key]
        x=np.concatenate([fields[k] for k in keys],axis=-1)/np.sqrt(len(keys))
        value=cross_moment(x.reshape(-1,x.shape[-1]),y,alpha)
        result=value.reshape(len(x)-n,-1)
        if conditional:
            require(result.shape[1]==m,'wrong residual dimensions')
            result-=result.mean(1,keepdims=True)
        else:
            require(result.shape[1]==1,'wrong common dimensions')
        yield (key,alpha),result


def predict(maps,pixels,orders,observed,spec_res,spec_global):
    n,m=observed.shape
    require(n<len(maps) and m==orders.shape[1] and n>=12,'bad bank size')
    selected,scene=summarize(maps,pixels,orders)
    return (dict(estimate(selected,observed,spec_res,True)),
            dict(estimate(scene,observed,spec_global,False)))


def validate(verify):
    start=time.time()
    parent=install()
    ds='KSDD2'
    q,values=load_scores('dev',parent)
    require(keyset(cohort(ds,'dev')[1])==keyset(q),'dev identities')
    cat,ids,maps,pixels,orders,y=next(records('dev',ds))
    require(len(q)==len(ids)==631 and ids==list(range(len(q))) and cat=='surface','dev count')
    e,b=predict(maps,pixels,orders,y,[(k,a) for k in RES for a in METHODS],
                [(k,a) for k in GLOBAL for a in METHODS])
    mu=y.mean(0)
    baseline=np.broadcast_to(mu,(len(q),len(mu)))
    actual=values[:,HOST]
    normal=np.array([not s['gold'] for s in q])
    require(normal.sum()==385,'dev normal count')
    out=[]
    for tag,use in (('normal',normal),('defect',~normal)):
        for family,variants in (('global',{('all',0.):0.}),('route',e),('common',b)):
            for (key,alpha),offset in variants.items():
                p=(baseline+offset)[use]
                stats=accuracy(p,actual[use])
                h=actual[use]-mu
                f=p-mu
                true=h-h.mean(1,keepdims=True)
                est=f-f.mean(1,keepdims=True)
                high=np.argmax(p,axis=1)
                low=np.argmin(p,axis=1)
                row=np.arange(len(p))
                out.append(dict(split=tag,family=family,name=key,ridge=alpha,
                      partial_corr=(true*est).sum()/max(1.e-15,np.linalg.norm(true)*np.linalg.norm(est)),
                      residual_spread=(true[row,high]-true[row,low]).mean(),**stats))
    print('prediction',checked_csv(appearance.OUT/'prediction.csv',out,verify),flush=True)
    for typ in ('normal','defect'):
        table=[r for r in out if r['split']==typ]
        for k in ('centered_rmse','common_rmse','spread','partial_corr'):
            best=sorted(table,key=lambda v:v[k],reverse=k in ('spread','partial_corr'))[:4]
            print(typ,k,round(table[0][k],5),[(r['name'],r['ridge'],round(r[k],5)) for r in best])
    print('verified',len(out),'wall',time.time()-start,'cpu',time.process_time())


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--verify',action='store_true')
    validate(arg.parse_args().verify)
