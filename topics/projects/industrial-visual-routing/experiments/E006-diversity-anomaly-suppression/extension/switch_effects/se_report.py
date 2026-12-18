"""All P24 outcomes from signed product panels. The original W alone enters method comparisons."""
from argparse import ArgumentParser
from collections import Counter
import itertools
import numpy as np

import se_read as sr
from se_read import (se,sm,DS,SIGNALS,REF,install,require,checked_csv,V,M,K,HERE,OUT,TOL,
    REPS,DIRECTIONS,L,U,W,AP,Bm,Rm,Am,Bq,Rq,Aq,CL,CT,ev,groups)

METHODS=sm.METHODS
METRICS=sm.METRICS


def table(name,rows,verify):
    v=checked_csv(OUT/(name+'.csv'),rows,verify)
    require(v['bytes']<5_000_000,'oversize '+name)
    return v


def key(row,direction,mode):
    return dict(case=row['case'],arm=row['arm'],signal=row['signal'],t=row['t'],
          direction=DIRECTIONS[direction],precision=sm.PRECISION[mode])


def coords(rows):
    for i,r in enumerate(rows):
        for a,h in itertools.product(range(2),repeat=2):
            yield i,a,h,key(r,a,h)


def features(data):
    local=data['raw']
    # Each within-gate score is over one product, and the positive/negative pairs
    # on a given gate in that product have identical denominators on both endpoints.
    p=local['pair']
    shape=p.shape[:-4]
    votes=np.arange(3)
    diff=(p*(votes[None,:]-votes[:,None])).sum((-1,-2))
    n=p.sum((-4,-3,-2,-1))
    contr=diff/(2*n[...,None,None])
    effect=contr.mean(0)
    score=data['observed']
    require(np.allclose(score[...,W,3]-score[...,L,3],effect.sum((-1,-2)),atol=TOL,rtol=0)
            and not effect[...,0,0].any(),'same and cross-gate pair closure')
    pre=local['within'][...,U,:]-local['within'][...,L,:]
    pre[...,0,:]*=-1.
    valid=np.isfinite(pre[...,0])
    count=valid.sum(0)
    tot=np.nansum(pre,axis=0)
    mean=np.divide(tot,count[...,None],out=np.full(tot.shape,np.nan),where=count[...,None]>0)
    return dict(impact=effect,valid=count,pref=mean,choice=pre,macro=contr)


def number(v):
    return v if np.isfinite(v) else None


def metric_rows(rows,data,info,mask,verify):
    pooled=data['observed']
    sh=data['shuffled']
    raw=data['raw']
    ds=data['ds']
    deltas=[sm.calibration_effect(pooled)]+[
       sm.factorial(pooled[...,L,:],pooled[...,j,:],pooled[...,j+1,:],pooled[...,W,:])for j in (Bm,Bq)]
    primary=[]
    geometry=[]
    estimands=[]
    quality=[]
    for i,a,h,k in coords(rows):
        base=pooled[i,a,h]
        rank=dict(**k)
        for name,v in zip(('ll','lh','hl','hh'),info['impact'][i,a,h].ravel(),strict=True):
            rank[name]=v
        rank['cross']=rank['lh']+rank['hl']
        rank['total']=base[W,3]-base[L,3]
        rank['all_ap']=base[W,4]-base[L,4]
        for j,side in enumerate(('low','high')):
            rank[side+'_products']=int(info['valid'][i,a,h,j])
            for r,label in enumerate(('auroc','ap')):
                rank[side+'_'+label]=number(info['pref'][i,a,h,j,r])
            rank[side+'_all_positive']=int((info['choice'][:,i,a,h,j]>TOL).all(-1).sum())
            counts=raw['counts'][:,i,a,j].sum(0)
            for label,val in zip(('cal',*sm.TYPES),counts,strict=True):
                rank[side+'_'+label]=int(val)
        geometry.append(rank)
        # Compressed product panels keep the other cells, including the full transition matrices.
        q=raw['alarms'][:,i,a,h,W].sum(0)
        effects=dict(**k)
        for cmp,c in enumerate(sm.REFERENCE):
            for j,gate in enumerate(('low','high')):
                for t,truth in enumerate(sm.TYPES):
                    for col,z in enumerate(sm.ALERT):
                        effects[f'{c}_{gate}_{truth}_{z}']=int(q[cmp,j,t,col])
        primary.append(effects)
        for col,name in enumerate(METRICS):
            est=dict(**k,metric=name,difference=base[W,col]-base[L,col])
            for label,m in zip(('calibration','mean','q95'),deltas,strict=True):
                for desc,number0 in zip(('first','second','interaction'),m[i,a,h,:,col],strict=True):
                    est[f'{label}_{desc}']=number0
            estimands.append(est)
        for j,name in enumerate(METHODS):
            v=dict(**k,method=name,mask=ev.string(mask[i,a,h,j]),wins=int(mask[i,a,h,j]).bit_count())
            if ds!=K:
                v['removed']=int(data['omit_ok'][:,i,a,h,j].sum())
            v.update(zip(METRICS,base[j],strict=True))
            quality.append(v)
    for name,rr in [('alerts',primary),('pairs',geometry),('factorial',estimands),
                    ('quality0',quality[:len(quality)//2]),('quality1',quality[len(quality)//2:])]:
        table(f'{ds}/{name}',rr,verify)
    for j,what in enumerate(sm.SWAPS):
        table_rows=[]
        for i,a,h,k in coords(rows):
            base=pooled[i,a,h,W]
            v=sh[i,a,h,j]
            u=dict(**k,shuffle=what)
            for col,name in enumerate(METRICS):
                q=v[:,col]
                x=base[col]
                u[name]=x
                u[name+'_mean']=q.mean()
                u[name+'_min']=q.min()
                u[name+'_max']=q.max()
                u[name+'_above']=int((q>x+TOL).sum())
                u[name+'_equal']=int((abs(q-x)<=TOL).sum())
            table_rows.append(u)
        table(f'{ds}/shuffle_{what}',table_rows,verify)


def restrictions(rows,d,data,verify):
    observations=data['observed']
    omitted=data['omit']
    for a,way in enumerate(DIRECTIONS):
        out=[]
        for j,product in enumerate(data['products']):
            local=data['raw']
            for i,r in enumerate(rows):
                for h,pres in enumerate(sm.PRECISION):
                    idx=j,i,a,h
                    gain=local['alarms'][idx][W,0].sum(0)
                    low=local['observed'][idx][L]
                    high=local['observed'][idx][W]
                    mc,fc,ac=omitted[idx][W]
                    out.append(dict(product=product,case=r['case'],precision=pres,micro_margin=mc,
                           fp_margin=fc,auc_margin=ac,passing=int(data['omit_ok'][idx][W]),
                           micro=high[0],fp=high[1],micro_gain=gain[1,1],micro_lost=gain[1,2],
                           new_fp=gain[0,1],cleared_fp=gain[0,2],delta_auc=high[3]-low[3],
                           cut_W=local['cut'][idx][W],cut_L=local['cut'][idx][L],
                           normal_mean=local['shift'][j,i,a,0],normal_q95=local['shift'][j,i,a,1]))
        table(f'{d}/omit_{way}',out,verify)


def joint(rows,data,verify):
    matches=sr.quality(data)
    methods=matches@ev.BITS
    rank_cols=matches.sum(-1)
    # Same-draw, same-product scores and cutoffs. Use the original assignment as the reference.
    stats=[]
    mixed=[]
    for a,h in itertools.product(range(2),repeat=2):
        base=np.ones((len(rows),len(sm.SWAPS),REPS),bool)
        for d in DS:
            obs=data[d]['shuffled'][:,a,h]
            ref=data[d]['controls'][h]
            if d==K:
                diff=obs[...,4]-ref[:,4].max()
                require((np.abs(diff)>ev.EPS).all(),'K shuffle requires tie check')
                base&=diff>0
            else:
                base&=(obs[...,0]>ref[:,0].max())&(obs[...,1]<=ref[:,1].min())&(
                     obs[...,3]>=ref[:,3].max()-TOL)
        for i,r in enumerate(rows):
            q=key(r,a,h)
            for j,v in enumerate(sm.SWAPS):
                q[v+'_pass']=int(base[i,j].sum())
            for k,name in enumerate(METHODS):
                q[name]=int(rank_cols[i,a,h,k])
                q[name+'_mask']=ev.string(methods[i,a,h,k])
            mixed.append(q)
    table('all_controls',mixed,verify)
    return matches,methods


def summaries(rows,links,data,ranks,matches,verify):
    idx=groups(rows,links)
    prefs=ranks[K]['pref']
    k=data[K]['observed']
    stats=[]
    results=[]
    weights=[]
    frontier=[]
    for group,ix in idx.items():
        for a,h in itertools.product(range(2),repeat=2):
            shared=dict(group=group,direction=DIRECTIONS[a],precision=sm.PRECISION[h],n=len(ix))
            core=matches[ix,a,h]
            for d in DS:
                v=data[d]
                obs=v['observed'][ix,a,h]
                components=ranks[d]['impact'][ix,a,h].mean(0)
                average=ranks[d]['pref'][ix,a,h]
                rr=dict(**shared,dataset=d)
                for side,g in enumerate(('low','high')):
                    for c,label in enumerate(('auc','ap')):
                        x=average[:,side,c]
                        rr[g+'_'+label+'_up']=int((x>TOL).sum())
                        rr[g+'_'+label+'_valid']=int(np.isfinite(x).sum())
                        rr[g+'_'+label]=number(float(np.nanmean(x))) if np.isfinite(x).any() else None
                rr['two_sides']=int((average>TOL).all((1,2)).sum())
                rr['two_precisions']=int((ranks[d]['pref'][ix,a]>TOL).all((1,2,3)).sum())
                rr.update(zip(('ll','lh','hl','hh'),components.ravel(),strict=True))
                rr['cross']=components[1,0]+components[0,1]
                rr['delta']=components.sum()
                rr['all_ap']=(obs[:,W,4]-obs[:,L,4]).mean()
                rr['all_auroc']=(obs[:,W,3]-obs[:,L,3]).mean()
                rr['over_endpoints']=int((obs[:,W,4]>np.maximum(obs[:,L,4],obs[:,U,4])+TOL).sum())
                stats.append(rr)
                for j,method in enumerate(METHODS):
                    q=v['wins'][ix,a,h,j]
                    record=dict(**shared,dataset=d,method=method,
                       AP192=int(q[:,REF.index('AP192')].sum()),previous=int(q[:,:12].all(1).sum()),
                       expanded=int(q.all(1).sum()))
                    record.update(zip(METRICS,obs[:,j].mean(0),strict=True))
                    if d!=K:
                        record['omit_all']=int(v['omit_ok'][:,ix,a,h,j].all(0).sum())
                    results.append(record)
                x=v['shuffled'][ix,a,h]
                for j,name in enumerate(sm.SWAPS):
                    y=x[:,j]
                    rec=dict(**shared,dataset=d,assignment=name)
                    for c,label in enumerate(METRICS):
                        diff=obs[:,W,c,None]-y[...,c]
                        rec[label+'_delta']=diff.mean()
                        rec[label+'_above']=int((diff.mean(1)>TOL).sum())
                        rec[label+'_below']=int((diff.mean(1)<-TOL).sum())
                        rec[label+'_above_all']=int((diff.min(1)>TOL).sum())
                        rec[label+'_below_all']=int((diff.max(1)<-TOL).sum())
                        rec[label+'_equal_all']=int((abs(diff).max(1)<=TOL).sum())
                    weights.append(rec)
            for j,method in enumerate(METHODS):
                q=core[:,j]
                rec=dict(**shared,method=method,AP192=int(q[:,REF.index('AP192')].sum()),
                    previous=int(q[:,:12].all(1).sum()),expanded=int(q.all(1).sum()),
                    up_both_K=int(((prefs[ix,a,h]>TOL).all((1,2))&q.all(1)).sum()) if j==W else None)
                rec.update(zip(('won_'+r for r in REF),q.sum(0),strict=True))
                frontier.append(rec)
    for key,v in [('ranking',stats),('group_metrics',results),('permutations',weights),('wins',frontier)]:
        table(key,v,verify)


def main(verify):
    install()
    rows,links,data=sr.read()
    matches,methods=joint(rows,data,verify)
    require(matches[:,0,0,W].all(),'directional raw readout')
    ranks={}
    for d,v in data.items():
        v['ds']=d
        ranks[d]=features(v)
        metric_rows(rows,v,ranks[d],v['wins']@ev.BITS,verify)
        if d!=K:
            restrictions(rows,d,v,verify)
        print('saved',d,verify,flush=True)
    summaries(rows,links,data,ranks,matches,verify)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)

