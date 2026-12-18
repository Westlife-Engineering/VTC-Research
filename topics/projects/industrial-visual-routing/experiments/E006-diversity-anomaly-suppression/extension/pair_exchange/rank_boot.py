"""Conditional uncertainty for the KSDD2 exchanges. Only the test ranking is resampled."""
from itertools import product
import argparse
import multiprocessing as mp
import time
import numpy as np
import stats_bootstrap6 as bs
from analysis6 import checked_csv
from common6 import cohort, hashfile, keyset, load, require, run_dir
from examine import NAME, KINDS, KEEP, EPS, FOCUS, check, group, install, p, prev, ref, rs, swap, subname

DS='KSDD2'
TAG='specific-exchange-bootstrap'
DATA=None


def estimate(task):
    start=time.time()
    begin,end=task
    values,y,ids=DATA
    layout=bs.groups_for(ids,y)
    rt=np.random.default_rng(np.random.SeedSequence(bs.SEED).spawn(2)[1])
    out=np.empty((2,bs.REPS+1,end-begin))
    # No trigger or calibration enters these pair and precision metrics.
    for i in range(0,bs.REPS+1,bs.BATCH):
        j=min(i+bs.BATCH,bs.REPS+1)
        wt=bs.row_weights(layout,rt,i,j)
        count_p=wt[:,y>0].sum(1)
        count_n=wt[:,y==0].sum(1)
        for t,score in enumerate(values[begin:end]):
            idx=score.argsort(kind='stable')[::-1]
            ordered=score[idx]
            blocks=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1]
            w=np.take(wt,idx,axis=1)
            pos=np.add.reduceat(w*(y[idx]>0),blocks,axis=1,dtype=np.int32)
            neg=np.add.reduceat(w,blocks,axis=1,dtype=np.int32)-pos
            c=pos.cumsum(1,dtype=np.int32)
            b=neg.cumsum(1,dtype=np.int32)
            out[0,i:j,t]=(pos*(2*(count_n[:,None]-b)+neg)).sum(1,dtype=np.int64)/(2.*count_p*count_n)
            out[1,i:j,t]=np.nansum(pos*bs.ratio(c,c+b),axis=1)/count_p
    require(np.isfinite(out).all(),'nonfinite resampled statistic')
    print('tile',begin,end,time.time()-start,flush=True)
    return out


def inputs():
    folder=run_dir(NAME+DS)
    r=load(folder/'accepted.json')
    require(r['stamp']==check() and r['run']==folder.name and
            all(hashfile(run_dir(k)/'accepted.json')==v for k,v in r['inputs'].items()),'stale test')
    q,old,_=prev.study.data('test',DS,prev.study.check())
    require(r['order']==keyset(q),'changed split')
    data=prev.study.from_file(folder,'scores',r['arrays'])
    require(data.shape==(29,4,KEEP,len(q)),'bootstrap input')
    arms=[]
    marks=[]
    controls=[]
    for j,kind in enumerate(KINDS):
        controls.append(old[:,p.ARMS.index(ref(kind))])
        arms.append(('base',kind,-1))
    for t,key in enumerate(r['bootstrap']):
        mode,size,target=key.split('_')
        raw=prev.study.from_file(folder,'metrics-surface-'+mode+'-'+f'{int(size):02}',r['metrics'])
        for j,kind in enumerate(KINDS):
            for i in range(KEEP):
                arms.append((key,kind,i))
                marks.append(raw[swap.TARGETS.index(target),0,j,i])
    v=np.concatenate([np.asarray(controls),data.reshape(-1,len(q))])
    y=np.asarray([0 if not s['gold'] else 1 if s.get('micro') else 2 for s in q])
    require(len(set(arms))==len(arms)==len(v),'overlap')
    return q,arms,(v,y,[s['group_id'] for s in q]),np.asarray(marks),r['bootstrap']


def audit():
    from sklearn import __version__ as version
    from sklearn.metrics import average_precision_score,roc_auc_score
    where=run_dir(TAG)
    done=load(where/'accepted.json')
    require(done['stamp']==check() and done['inputs'][NAME+DS]==hashfile(run_dir(NAME+DS)/'accepted.json'),
            'bootstrap not verified')
    q,arms,(values,y,_),marks,_=inputs()
    draws=prev.study.from_file(where,'draws',done['arrays'])
    require(draws.shape==(2,bs.REPS+1,len(arms)) and len(q)==len(y),'replay')
    raw=np.array([[roc_auc_score(y>0,x),average_precision_score(y>0,x)] for x in values])
    error=np.max(abs(raw-draws[:,0].T))
    require(error<EPS and np.max(abs(raw[4:]-marks))<EPS,'sklearn check')
    print('scikit_learn',version,len(values),error,flush=True)


def bands(arms,keys,x):
    values=[]
    def group_terms(label,kind):
        return [((label,kind,j),1./KEEP) for j in range(KEEP)]
    for kind in KINDS:
        native=[(key,[*group_terms(key,kind),(('base',kind,-1),-1.)]) for key in keys]
        other=[]
        for method,n in product(swap.SELECTION,FOCUS[:-1]):
            v,z=(subname(method,n,t) for t in swap.TARGETS)
            other.append((method+'_'+str(n),[*group_terms(v,kind),*((a,-w) for a,w in group_terms(z,kind))]))
        require(len(native)==29 and len(other)==14,'population')
        for name,items in [('exchange',native),('V_minus_X',other)]:
            for row in rs.higher_order(DS,arms,x,items,name,metrics=swap.STAT):
                values.append(dict(kind=kind,**row))
    return values


def study(stamp,workers,verify):
    global DATA
    start=time.time()
    where,spec=group(TAG,DS,stamp,verify,(NAME+DS,prev.NAME+DS))
    q,arms,DATA,marks,keys=inputs()
    require(1<=workers<=12,'worker count')
    jobs=[(i,min(i+64,len(arms))) for i in range(0,len(arms),64)]
    with mp.get_context('fork').Pool(workers) as pool:
        raw=np.concatenate(pool.map(estimate,jobs,chunksize=1),axis=2)
    DATA=None
    require(np.max(np.abs(raw[:,0,4:].T-marks))<EPS,'all selected replays')
    prior,_,_=rs.read_draws(prev.NAME+DS,DS,p.ARMS,prev.study.check(),[p.tag(k,DS) for k in ('cal','test')])
    checks=[]
    for i,j in product(range(2),range(4)):
        k=swap.STAT[i]
        col=p.ARMS.index(ref(KINDS[j]))
        err=float(np.max(np.abs(raw[i,:,j]-prior[k][:,col])))
        checks.append(dict(metric=k,kind=KINDS[j],rows=bs.REPS+1,error=err))
        require(err<EPS,'old bootstrap mismatch')
    table=bands(arms,keys,dict(zip(swap.STAT,raw,strict=True)))
    files={k:checked_csv(where/(k+'.csv'),v,verify) for k,v in [('checks',checks),('intervals',table)]}
    rec=p.stable_array(where/'draws.npy',raw,verify)
    require(check()==stamp,'version')
    p.fixed(where/'accepted.json',dict(**spec,order=keyset(q),run=where.name,files=files,
        arms=[list(a) for a in arms],arrays={'draws':rec}),verify)
    print('accepted',TAG,where.name,len(arms),len(table),time.time()-start,time.process_time(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--audit',action='store_true')
    args=parser.parse_args()
    install()
    if args.audit:
        audit()
    else:
        study(check(),args.workers,args.verify)
