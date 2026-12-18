"""Publish the complete decomposition with raw units, not rescaled scores."""
from argparse import ArgumentParser
from collections import Counter
import numpy as np
from cs_summary import (DS,s,hd,require,run_dir,checked_csv,pi,REF,METRICS,REPS,ROOT,OUT,MODES,
   prior,pr,cf,tag,check,load,panel,FOCUS,M,COMPARE,EST,SPREAD)


def write(k,r,verify):
    meta=checked_csv(OUT/(k+'.csv'),r,verify)
    require(meta['bytes']<4900000,'partition '+k)
    print(k,meta['rows'],meta['bytes'],flush=True)


def describe(z):
    return dict(n=len(z),negative=int((z<-1.e-12).sum()),near=int((abs(z)<=1.e-12).sum()),
      positive=int((z>1.e-12).sum()),minimum=z.min(),q25=np.quantile(z,.25),mean=z.mean(),
      median=np.median(z),q75=np.quantile(z,.75),maximum=z.max())


def fields(v,labels=METRICS):
    return dict(zip(labels,v,strict=True))


def effects(d,x,cases,verify):
    stats=[]
    for j,name in enumerate(COMPARE):
        sel=np.flatnonzero(x['passed'][:,j,0]>=0)
        require(len(sel)==(1488 if name=='Bm'else 1506),'case support')
        rec=[]
        for a,kind in enumerate(MODES):
            part=[]
            for i in sel:
                rec.append(dict(case=cases[i]['case'],mode=kind,passed=x['passed'][i,j,a],den=REPS))
                for k,metric in enumerate(METRICS):
                    vals=x['effects'][i,j,a,k]
                    part.append(dict(case=cases[i]['case'],metric=metric,
                                    **fields(vals[:5],EST[:5]),**fields(vals[5:].astype(int),EST[5:])))
            write(d+'/'+name+'_'+kind,part,verify)
            z=x['passed'][sel,j,a]/REPS
            stats.append(dict(dataset=d,against=name,mode=kind,target='passes',**describe(z)))
            for k,metric in enumerate(METRICS):
                for u in ('std','pass','reverse','zero','tie_break'):
                    v=x['effects'][sel,j,a,k,EST.index(u)]
                    stats.append(dict(dataset=d,against=name,mode=kind,target=metric+'_'+u,
                         **describe(v if u=='std'else v/REPS)))
        write(d+'/'+name+'_joint',rec,verify)
        rec=[]
        for i in sel:
            for k,met in enumerate(METRICS[:3]):
                rec.append(dict(case=cases[i]['case'],metric=met,**fields(x['spread'][i,j,:,k],SPREAD)))
        write(d+'/'+name+'_spread',rec,verify)
    return stats


def breakdown(d,x,cases,groups,verify):
    idx=x['eligible']
    select=[i for i,r in enumerate(cases)if r['case']in FOCUS]
    cats=load(run_dir(tag(d))/'accepted.json')['products']
    rows=[cases[i]['case']for i in idx]
    size=len(rows)
    out=[]
    for slot,name in [('hybrid','sources'),('attribution','shapley')]:
        col=x[slot]
        labels=cf.BLOCKS if slot=='attribution'else range(16)
        data=[dict(case=rows[i],block=label,**fields(col[i,j]))
              for i in range(size)for j,label in enumerate(labels)]
        write(d+'/'+name,data,verify)
    # The held-out rows always use a new product denominator.
    allsets=[('all',x['attribution'])]
    if len(cats)>1:
        omit=[]
        for j,cat in enumerate(cats):
            allsets.append((cat,x['omitted_attribution'][j]))
            for i,key in enumerate(rows):
                omit.append(dict(case=key,excluded=cat,**fields(x['omitted'][j,i])))
        write(d+'/omissions',omit,verify)
    for cat,group in allsets:
        for label,sel in groups.items():
            if label=='M33' and d!=M:
                continue
            q=group[sel]
            for h,block in enumerate((*cf.BLOCKS,'total')):
                delta=q[:,h] if h<4 else q.sum(1)
                for k,metric in enumerate(METRICS):
                    out.append(dict(dataset=d,group=label,excluded=cat if cat!='all'else '',
                                    source=block,metric=metric,**describe(delta[:,k])))
    write(d+'/groups',out,verify)
    brief=[]
    ties=[]
    actual=[]
    for j,cat in enumerate(cats):
        path=run_dir(tag(d))/'hybrid'/f'{j:04d}.npz'
        with np.load(path,allow_pickle=False)as f:
            for i,key in enumerate(rows):
                if key not in FOCUS and not(d==M and groups['M33'][i]):
                    continue
                n,normal,micro,other=map(int,f['counts'])
                rec=dict(case=key,category=cat,n_cal=n,n_normal=normal,n_micro=micro,n_other=other)
                for b,arm in [(0,'Bm'),(1,'W')]:
                    ct=f['scenarios'][i,b*15]
                    same=f['ties'][i,b*15]
                    below,at=f['reference'][i,b]
                    ties.append(dict(**rec,method=arm,threshold=f['thresholds'][i,b],cal_below=below,
                          cal_equal=at,test_equal_normal=same[0],test_equal_micro=same[1],
                          test_equal_other=same[2],fpr=ct[1]/normal,**fields(ct)))
                for k,label in enumerate((*cf.BLOCKS,'total')):
                    z=x['product_delta'][j,i]if k==4 else x['product_attribution'][j,i,k]
                    brief.append(dict(**rec,block=label,**fields(z)))
        for i,key in enumerate(rows):
            z=x['product_delta'][j,i]
            actual.append(dict(case=key,category=cat,**fields(z)))
    write(d+'/threshold_examples',ties,verify)
    write(d+'/contribution_examples',brief,verify)
    write(d+'/product_delta',actual,verify)
    require(len(select)==len(FOCUS),'missing witness')


def main(verify):
    stamp=check()
    cases=pi.rows()
    data=[panel(d,stamp)for d in DS]
    idx=data[0]['eligible']
    require(all(np.array_equal(q['eligible'],idx)for q in data),'order')
    e=np.stack([a['effects'][idx,0,-1]for a in data])
    subset=(e[1,:,3,2]<0)&(e[1,:,5,1]>0)
    overlap=((e[:2,:,3,0]<0)&(e[:2,:,5,0]>0)).all(0)
    require(subset.sum()==33 and overlap.sum()==1319,'P26c cohorts')
    groups=dict(all=np.ones(len(idx),bool),cross=overlap,M33=subset)
    keep=('case','arm','signal','t','low','high')
    write('cohorts',[dict(**{k:cases[i][k]for k in keep},cross=int(overlap[j]),M33=int(subset[j]),
             focus=int(cases[i]['case']in FOCUS))for j,i in enumerate(idx)],verify)
    totals=[]
    for d,x in zip(DS,data,strict=True):
        totals.extend(effects(d,x,cases,verify))
        breakdown(d,x,cases,groups,verify)
    write('draws',totals,verify)
    require(check()==stamp,'source change')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(parser.parse_args().verify)
