"""P28b. Compare W to the same pair's gate before concentration, Bm and all controls."""
from argparse import ArgumentParser
from collections import defaultdict
import time
import numpy as np
from st_run import (cp,summary,rf,ra,HERE,ROOT,OUT,MODES,ROLES,REF,DS,V,M,K,REPS,METRICS,
        check,header,blocks,read,load,require,hashfile,run_dir,tag,columns,p,s,checked_csv,install)

DEST=ROOT/'pairs'
BASE=OUT/'pairs'
GROUPS=('all','same_fp','same_all','AP192')
DIRECT=('G','Bm','L','U')
EFFECTS=('original','calibration','test','interaction','joint')
TOL=1.e-14
BATCH=72
KEYS=('micro_tp','fp','auroc','ap')


def inputs(d,stamp,spec):
    where,h=header(d,stamp,spec)
    y=np.empty((4,6,REPS+1,len(spec['columns'])))
    for a,b in blocks(spec):
        with read(where,h,a,b)as f:
            y[:,:,:,a:b]=f['values']
    require((y[0]==y[0,:,:1]).all()and (y[:,:,0]==y[0,:,0]).all(),'replication')
    return y


def rule(delta,k):
    if k:
        return delta[:,4]>0
    return (delta[:,0]>0)&(delta[:,1]<=0)&(delta[:,3]>=-TOL)


def decision(d,y):
    n=y.shape[-1]
    z=np.empty((len(GROUPS),len(MODES),REPS+1,n),bool)
    for a in range(0,n,BATCH):
        b=min(a+BATCH,n)
        q=np.concatenate((y[:,:,:,:24],y[:,:,:,a:b]),3)
        (x,u,v),_=ra.rules(q,d==K)
        for j,results in enumerate([x,u,v]):
            z[j,:,1:,a:b]=results[:,:,24:]
            z[j,:,0,a:b]=results[0,0,24:]
        z[3,:,:,a:b]=rule(q[:,:,:,24:]-q[:,:,:,[REF.index('AP192')]],d==K)
    require(np.all(z[0]<=z[1])and np.all(z[1]<=z[2])and np.all(z[0]<=z[3]),'control subsets')
    require((z[:,:,0]==z[:,0,0][:,None]).all(),'observed row')
    return z


def direct_output(d,cases,ix,y):
    n=len(cases)
    flags=np.empty((len(DIRECT),4,REPS+1,n),bool)
    delta=np.empty((len(DIRECT),4,6,n,3))
    for a in range(0,n,BATCH):
        stop=min(n,a+BATCH)
        rows=slice(a,stop)
        v=y[:,:,:,ix['W'][rows]]
        for j,k in enumerate(DIRECT):
            diff=v-y[:,:,:,ix[k][rows]]
            flags[j,:,:,rows]=rule(diff,d==K)
            means=diff[:,:,1:].mean(2)
            lower,upper=np.quantile(diff[:,:,1:],[.025,.975],axis=2)
            delta[j,:,:,rows]=np.stack([means,lower,upper],-1)
    return flags,delta


def attribution(contrast):
    z=contrast[:,:,:,:,0]
    e=z[:,0]
    cal=z[:,1]-e
    test=z[:,2]-e
    total=z[:,3]
    remainder=total-e-cal-test
    result=np.stack((e,cal,test,remainder,total),1)
    require(np.allclose(result[:,:4].sum(1),total,rtol=0,atol=1.e-12),'joint change')
    return result


def verify_prior(d,names,cases,ix,z,direct):
    source=load(summary.RW/(d+'.json'))
    for key in ('summary','quality'):
        require(source['files'][key]['sha256']==hashfile(cp.LOC/d/(key+'.csv')),'P28 file')
    prev={row['arm']:row for row in cp.csv_rows(cp.LOC/d/'quality.csv')}
    prior=cp.csv_rows(cp.LOC/d/'summary.csv')
    for j,name in enumerate(names):
        row=prev[name]
        require(int(row['raw'])==int(z[0,0,0,j])and int(row['best24'])==z[0,3,1:,j].sum()
           and int(row['AP192'])==z[3,3,1:,j].sum(),'P28 column match')
    for i,row in enumerate(prior):
        require(row['case']==cases[i]['case'] and row['arm']==names[ix['W'][i]],'P28 location')
        for j,k in enumerate(DIRECT):
            require(int(row['beats_'+k])==direct[j,3,1:,i].sum(),'P28 pairing '+k)


def produce(d,stamp,spec,verify):
    t=time.time()
    y=inputs(d,stamp,spec)
    names=spec['columns']
    cases,ix=columns(spec)
    z=decision(d,y)
    direct,delta=direct_output(d,cases,ix,y)
    effects=attribution(delta)
    verify_prior(d,names,cases,ix,z,direct)
    print(d,'comparison verified',time.time()-t,flush=True)
    digest=p.compress(DEST/(d+'.npz'),dict(control=np.packbits(z,axis=2,bitorder='little'),
          direct=np.packbits(direct,axis=2,bitorder='little'),delta=delta,effects=effects),verify)
    tables={}
    def save(key,rows):
        tables[key]=checked_csv(BASE/d/(key+'.csv'),rows,verify)
        require(tables[key]['bytes']<4800000,'oversize '+key)
    for m,desc in enumerate(MODES):
        flags=z[:,m,1:]
        avg=y[m,:,1:].mean(1)
        raw=[]
        for j,name in enumerate(names):
            raw.append(dict(arm=name,**{u:int(flag[:,j].sum()) for u,flag in zip(GROUPS,flags,strict=True)},
                    **dict(zip(METRICS,avg[:,j],strict=True))))
        save(desc+'_columns',raw)
        wins=[]
        for i,row in enumerate(cases):
            a,b=ix['W'][i],ix['G'][i]
            before=flags[0,:,b]
            after=flags[0,:,a]
            outcomes=dict(gain=int((after&~before).sum()),lost=int((before&~after).sum()),
                       both=int((before&after).sum()),neither=int((~before&~after).sum()))
            require(sum(outcomes.values())==REPS and after.sum()-before.sum()==outcomes['gain']-outcomes['lost'],
                 'matched results')
            r=dict(case=row['case'],**outcomes)
            r.update({k+'_all':int(flags[0,:,ii[i]].sum())for k,ii in ix.items()})
            r.update({k:int(f[:,a].sum()) for k,f in zip(GROUPS,flags,strict=True)})
            r.update({'beats_'+k:int(direct[j,m,1:,i].sum()) for j,k in enumerate(DIRECT)})
            for j,k in enumerate(('G','Bm')):
                for t1,metric in enumerate(METRICS):
                    r[k+'_'+metric]=delta[j,m,t1,i,0]
            wins.append(r)
        save(desc+'_cases',wins)
    changes=[]
    for i,row in enumerate(cases):
        for j,k in enumerate(('G','Bm')):
            for l,metric in enumerate(METRICS):
                values=effects[j,:,l,i].copy()
                if metric in ('micro_tp','fp','tp'):
                    values[0]=round(values[0])
                changes.append(dict(case=row['case'],reference=k,metric=metric,
                    **dict(zip(EFFECTS,values,strict=True)),q025=delta[j,3,l,i,1],q975=delta[j,3,l,i,2]))
    save('effects',changes)
    receipt=dict(stamp=stamp,archive=digest,files=tables,prior=hashfile(run_dir(tag(d))/'accepted.json'),
           refs=list(GROUPS),direct=list(DIRECT),effects=list(EFFECTS),code=hashfile(__file__),
           metrics=list(METRICS),modes=list(MODES))
    s.rs.fixed(DEST/(d+'.json'),receipt,verify)
    print('tables',d,round(time.time()-t,2),{k:v['rows']for k,v in tables.items()},flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('dataset',choices=DS)
    cli.add_argument('--verify',action='store_true')
    args=cli.parse_args()
    install()
    stamp,spec=check()
    produce(args.dataset,stamp,spec,args.verify)
