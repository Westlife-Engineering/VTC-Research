"""P21d. Retain paired directional effects without treating directions as independent samples."""
from argparse import ArgumentParser
import itertools
import numpy as np

import ts_compute as ts
from ts_compute import hc,s,F,P,I,TOL,GATES,STAGES,LEVELS,METRICS,MODES,SIDES,require

OUT=ts.HERE/'results'
N=ts.ASSIGNMENTS-1
CUTOFF=s.REF.index('AP192')


def publish(name,rows,verify):
    v=s.checked_csv(OUT/(name+'.csv'),rows,verify)
    require(v['bytes']<5_000_000,'chunk '+name)


def support(e,verify):
    groups=[]
    publish('cells',e.cells,verify)
    for g,gate in enumerate(GATES):
        for j,l in enumerate(LEVELS):
            rows=[r for r in e.cells if r['gate']==gate and str(r['level'])==str(l)]
            for label in (*ts.TRUTH,'all'):
                rr=[r for r in rows if r['truth']==label or label=='all']
                v=e.changed[g,j,1:]
                move=v.sum(1) if label=='all' else v[:,ts.TRUTH.index(label)]
                payload=dict(gate=gate,level=l,truth=label,cells=len(rr))
                for field in ('rows','high','low','exchangeable','exchangeable_high',
                              'exchangeable_low','expected_changed','sampled_changed'):
                    payload[field]=sum(u[field] for u in rr)
                require(abs(payload['sampled_changed']-move.mean())<1.e-10,'coverage')
                payload.update(changed_min=int(move.min()),changed_max=int(move.max()),
                             unchanged=int((move==0).sum()))
                groups.append(payload)
    publish('support',groups,verify)


def summaries(e,r,tail,verify):
    passed=e.stage[:,-1]
    groups=e.families.copy()
    groups['AP192']=np.flatnonzero(e.p22_joint[:,CUTOFF])
    groups['previous']=np.flatnonzero(e.p22_joint[:,:12].all(1))
    groups['passed']=np.flatnonzero(passed)
    groups['passed.AP192']=np.flatnonzero(passed&e.p22_joint[:,CUTOFF])
    for j,gate in enumerate(GATES):
        groups[gate]=np.flatnonzero(e.gate_index==j)
        groups[gate+'.passed']=np.flatnonzero((e.gate_index==j)&passed)
    top=[]
    perm=[]
    flags=(r>TOL).all((2,3,4))
    for key,ix in groups.items():
        if not len(ix):
            continue
        record=dict(group=key,n=len(ix),joint_AP192=int(e.p22_joint[ix,CUTOFF].sum()),
          passed_joint=int((e.p22_joint[ix,CUTOFF]&passed[ix]).sum()),
          positive_every_level=int(flags[ix].all(1).sum()),
          passed_every_level=int((flags[ix].all(1)&passed[ix]).sum()))
        record.update(zip(STAGES,e.stage[ix].sum(0),strict=True))
        cumulative=np.logical_and.accumulate(e.stage[ix],axis=1)
        record.update(zip(('cumulative_'+k for k in STAGES),cumulative.sum(0),strict=True))
        top.append(record)
        for j,name in enumerate(LEVELS):
            m=r[ix,j]
            row=dict(group=key,n=len(ix),level=name,high_above_mean=(m[:,0]>TOL).all((1,2)).sum(),
                low_above_mean=(m[:,1]>TOL).all((1,2)).sum(),all_above_mean=flags[ix,j].sum(),
                max_tail_min=tail[ix,j].max((1,2,3)).min(),random_all_mean=e.random_all[ix,j].mean(),
                random_all_min=e.random_all[ix,j].min(),random_all_max=e.random_all[ix,j].max())
            for h,side in enumerate(SIDES):
                for k,metric in enumerate(METRICS):
                    row[side+'_'+metric+'_centered']=m[:,h,0,k].mean()
                    row[side+'_'+metric+'_tail']=tail[ix,j,h,0,k].mean()/N
            perm.append(row)
    publish('summary',top,verify)
    publish('levels',perm,verify)


def individual(e,r,tail,verify):
    core=[]
    detail=[]
    pairs=[]
    all_ok=(r>TOL).all((1,2,3,4))
    weights=np.arange(3)
    pair=e.pair_transitions
    cnt=pair.sum((-1,-2,-3))
    contrib=(pair*(weights[None,:]-weights[:,None])).sum((-1,-2))/(2.*cnt[...,None])
    for j,(a,b) in enumerate(((1,0),(2,0),(2,1))):
        diff=e.full[:,:,a,1]-e.full[:,:,b,1]
        require(np.allclose(contrib[:,:,j].sum(-1),diff,rtol=0,atol=TOL),'all pairs')
    marked=set(e.focus)|{'CT4064','CT4055','CT4411','SC1769','CT8797','CT6535'}
    for i,k in enumerate(F):
        record=dict(**P[k],wins=int(e.p22_joint[i].sum()),AP192=int(e.p22_joint[i,CUTOFF]),
                above_means=int(all_ok[i]),levels=int((r[i]>TOL).all((1,2,3)).sum()))
        record.update(zip(STAGES,e.stage[i].astype(int),strict=True))
        for j,name in enumerate(LEVELS):
            prefix=str(name)+'_'
            record[prefix+'margin']=float(r[i,j].min())
            record[prefix+'max_tail']=int(tail[i,j].max())
            record[prefix+'all']=int(e.random_all[i,j])
        for h,side in enumerate(SIDES):
            for col,metric in enumerate(METRICS):
                record[side+'_'+metric]=e.preference[i,h,0,col]
                record[side+'_'+metric+'_min']=e.extrema[i,h,0,col,0]
                record[side+'_'+metric+'_min_both']=e.extrema[i,h,:,col,0].min()
        for a,who in enumerate(ts.FULL):
            record[who+'_ap']=e.full[i,0,a,0]
        core.append(record)
        line=dict(arm=k)
        for z,name in enumerate(ts.COMPARISONS):
            line.update(zip((name+'_'+u for u in ts.REGIONS),contrib[i,0,z],strict=True))
        pairs.append(line)
        if k in marked or e.stage[i,-1]:
            for j,level in enumerate(LEVELS):
                for m,mode in enumerate(MODES):
                    row=dict(arm=k,level=level,mode=mode,all_count=int(e.random_all[i,j]))
                    for side,who in enumerate(SIDES):
                        for z,label in enumerate(METRICS):
                            tag=who+'_'+label
                            row[tag]=e.preference[i,side,m,z]
                            row[tag+'_random']=e.random_mean[i,j,side,m,z]
                            row[tag+'_excess']=r[i,j,side,m,z]
                            row[tag+'_tail']=int(tail[i,j,side,m,z])
                    for z,label in enumerate(METRICS):
                        row[label+'_both']=int(e.random_both[i,j,m,z])
                        row[label+'_both_tail']=int(e.random_both_tail[i,j,m,z])
                    detail.append(row)
    for start in range(0,len(core),3700):
        publish('direction_'+str(start//3700),core[start:start+3700],verify)
    publish('pairs',pairs,verify)
    publish('focus',detail,verify)


def main(verify):
    e=ts.open_results()
    r=e.preference[:,None]-e.random_mean
    tail=e.random_tied.astype(np.int32)+e.random_exceed
    require((tail<=N).all() and len(e.arms)==len(F) and len(F)==11186,'orientation')
    support(e,verify)
    summaries(e,r,tail,verify)
    individual(e,r,tail,verify)
    print('passed',e.stage[:,-1].sum(),verify,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--verify',action='store_true')
    main(p.parse_args().verify)
