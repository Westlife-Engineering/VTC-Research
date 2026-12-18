"""Normal-only prediction of response variation among five-term formula endpoints."""
from pathlib import Path
import sys
import numpy as np

from common6 import ALL, R, require

DIR=Path(__file__).resolve().parent
RUN=R/'extension/local_reference'
OUT=DIR/'results'
for part in (DIR.parent,DIR.parent/'severity'):
    sys.path.insert(0,str(part))
import risk
from response_audit import responses
from response_plan import ARMS as NORMAL
from normal_support import reference
from cache_maps import open_column

FORMULA=risk.FORMULA
BASE=np.array([NORMAL.index(a) for a in FORMULA])
HOST=np.array([ALL.index(a) for a in FORMULA])
ANCHOR=FORMULA.index('AP192')
KNN=(1,3,6,12)
DESCRIPTION=('quantiles','spatial','tail','joined')


def normal_response(ds,cat):
    return np.ascontiguousarray(responses(ds,cat)[:,BASE])


def descriptor(query,normal):
    """Features of the cell distance fields. Never access query LM logits."""
    n=len(normal)
    require(query.shape[1:]==normal.shape[1:]==(4,576) and n>=12,'wrong normal fields')
    maps=np.concatenate((normal,query)).astype(np.float64)
    q=np.quantile(maps,[.1,.25,.5,.75,.9],axis=2,method='linear')
    feature={
        'quantiles':np.moveaxis(q,0,1),
        'spatial':np.minimum(maps,q[-1,:,:,None]).reshape(len(maps),4,6,4,6,4).mean((3,5)),
        'tail':np.stack([np.sort(maps,axis=2)[:,:,-k:].mean(2) for k in (1,3,6)],axis=-1)
    }
    norm={}
    for key,raw in feature.items():
        values=raw.reshape(len(maps),-1)
        mu=values[:n].mean(0)
        sd=values[:n].std(0)
        norm[key]=np.clip((values-mu)/np.maximum(1.e-8,sd),-4.,4.)
    norm['joined']=np.column_stack([norm[f]/np.sqrt(norm[f].shape[1])
                                    for f in ('quantiles','spatial')])
    return norm


def retrieval(query,normal):
    n=len(normal)
    for key,maps in descriptor(query,normal).items():
        x,y=maps[n:],maps[:n]
        sq=np.empty((len(query),n))
        for j,p in enumerate(y):
            sq[:,j]=np.square(x-p).sum(1)
        require(np.isfinite(sq).all(),'bad normal descriptor')
        yield key,np.argsort(sq,axis=1,kind='stable')[:,:max(KNN)]


def centers(ids,scores,k,shrink=0.):
    """Mixture moments use the same weights in the first and second moment."""
    local=scores[ids[:,:k]]
    avg=(1.-shrink)*local.mean(1)+shrink*scores.mean(0)
    # Center directly to keep tied variances exact even for nearly constant scores.
    variance=(1.-shrink)*np.square(local-avg[:,None]).mean(1)
    if shrink:
        var=np.square(scores[None]-avg[:,None]).mean(1)
        variance+=shrink*var
    return avg,np.sqrt(variance)


def regress(query,normal,reference_scores):
    n=len(query)
    require(reference_scores.shape==(len(normal),len(FORMULA)),'wrong response profile')
    yield 'global',0,0.,np.tile(reference_scores.mean(0),(n,1)),np.tile(reference_scores.std(0),(n,1))
    for label,near in retrieval(query,normal):
        for k in KNN:
            for reg in (0.,.5):
                yield label,k,reg,*centers(near,reference_scores,k,reg)


def accuracy(pred,observed):
    def center(x):
        return x-x.mean(1,keepdims=True)
    def rmse(x):
        return np.sqrt(np.mean(np.square(x)))
    n,m=pred.shape
    low=np.argmin(pred,axis=1)
    high=np.argmax(pred,axis=1)
    j=np.arange(n)
    a=observed[j,low]
    b=observed[j,high]
    corr=np.sum(center(pred)*center(observed),axis=1)/m
    denom=np.sqrt(np.square(center(pred)).mean(1)*np.square(center(observed)).mean(1))
    return dict(images=n,arms=m,rmse=rmse(pred-observed),common_rmse=rmse((pred-observed).mean(1)),
             centered_rmse=rmse(center(pred-observed)),low=a.mean(),high=b.mean(),spread=(b-a).mean(),
             correlation=np.mean(corr/np.maximum(1.e-12,denom)),possible=np.ptp(observed,axis=1).mean(),
             closest_to_min=(a==observed.min(1)).sum(),closest_to_max=(b==observed.max(1)).sum())


def verify_prediction(verify):
    from analysis6 import checked_csv
    from common6 import cohort, run_dir, load
    from stage6 import load_scores
    from verification.archived import install
    prior=install()
    ds,category='KSDD2','surface'
    q,s=load_scores('dev',prior)
    ref=cohort(ds,'dev')[0][category]
    norm=reference(ds,category)
    require(len(ref)==len(norm)==32 and not {v['group_id'] for v in ref}&{v['group_id'] for v in q},
            'overlapping query and normal groups')
    keep=np.flatnonzero([not v['gold'] for v in q])
    require(len(keep)==385,'development normals')
    x=open_column(ds,'dev','input')[keep,:4]
    responses0=normal_response(ds,category)
    actual=s[keep,:][:,HOST]
    table=[]
    for mode,k,shrink,mu,sd in regress(x,norm,responses0):
        table.append(dict(dataset=ds,feature=mode,k=k,shrink=shrink,**accuracy(mu,actual)))
    print('normal dev',checked_csv(OUT/'prediction.csv',table,verify),flush=True)
    for field in ('rmse','common_rmse','centered_rmse','spread','correlation'):
        best=sorted(table,key=lambda t:t[field],reverse=field in ('spread','correlation'))[:3]
        print(field,round(table[0][field],6),[(v['feature'],v['k'],v['shrink'],round(v[field],6)) for v in best])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    verify_prediction(parser.parse_args().verify)
