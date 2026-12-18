"""All fixed controls, thresholds, relative changes and joint bootstrap margins."""
from argparse import ArgumentParser
import numpy as np
from pr_stats import (DS,REF,OUT,check,pi,require,hd,COMP,FAMILY,BANDS,METRICS,
                     STRATA,REPS,checked_csv,run_dir,source,tag,panel,load)
from pr_run import FOCUS

DISPLAY=(*FOCUS,'HP00308','HP00558','HP01387')
FIELDS=('case','signal','t','arm','low','high','rules','held','spare')


def dump(name,records,verify):
    status=checked_csv(OUT/(name+'.csv'),records,verify)
    require(status['bytes']<5_000_000,'partition '+name)
    print(name,len(records),flush=True)


def cardinal(d):
    return ('ap',)if d==hd.K else ('micro_tp','fp','auroc')


def characterize(x):
    return dict(zip(('minimum','q025','q25','median','mean','q75','q975','maximum'),
           (*np.quantile(x,[0,.025,.25,.5]),x.mean(),*np.quantile(x,[.75,.975,1])),strict=True))


def packet(d,t,cases,verify):
    rec=load(run_dir(source(d))/'accepted.json')
    names=rec['columns']
    q=t['values']
    dump(d+'/quality',[dict(arm=k,**dict(zip(METRICS,q[j],strict=True)))for j,k in enumerate(names)],verify)
    score=t['estimate']
    widths=t['common']
    passed=t['wins']
    transition=t['transitions'].sum(0)
    summaries=[]
    counts=[]
    for i,r in enumerate(cases):
        worst=passed[i,:len(REF),0].min()
        limits=','.join(k for j,k in enumerate(REF)if passed[i,j,0]==worst)
        rows=dict(case=r['case'],hardest=limits,hardest_fraction=worst/REPS)
        for j,key in enumerate(COMP):
            if passed[i,j,0]<0:
                require(key=='Bm','bad missing arm')
                continue
            rows[key]=passed[i,j,0]/REPS
        counts.append(rows)
    dump(d+'/retention',counts,verify)
    for j,key in enumerate(COMP):
        hit=passed[:,j,0]>=0
        readings=passed[hit,j]
        summaries.append(dict(dataset=d,against=key,n=int(hit.sum()),
                 sensitive=int((readings[:,1]!=readings[:,2]).sum()),
                 **characterize(readings[:,0]/REPS)))
    dump(d+'/distribution',summaries,verify)
    bands=[]
    for j,k in enumerate(METRICS):
        for h,label in enumerate(FAMILY):
            x=t['band'][j,h]
            bands.append(dict(dataset=d,metric=k,family=label,primary=int(k in cardinal(d)),
                   two_sided=x[0],oriented=x[1]))
    dump(d+'/bands',bands,verify)
    changes=[]
    comparators=('L','U','Bm','AP192')
    for j in (COMP.index(c)for c in comparators):
        for i,r in enumerate(cases):
            if passed[i,j,0]<0:
                continue
            for u,k in enumerate(STRATA):
                z=transition[i,j,u]
                changes.append(dict(case=r['case'],against=COMP[j],true_group=k,n=int(z.sum()),
                   quiet=z[0],on=z[1],off=z[2],both=z[3],change=z[1]-z[2]))
    dump(d+'/alarms',changes,verify)
    for label in (*comparators,'best24'):
        j=COMP.index(label)
        out=[]
        for i,r in enumerate(cases):
            if passed[i,j,0]<0:
                continue
            for z,k in enumerate(METRICS):
                est,lo,hi,favor,tied=score[i,j,z]
                half,limit,oriented=widths[i,j,z]
                out.append(dict(case=r['case'],metric=k,difference=est,lower=lo,upper=hi,
                         favorable=favor,near=tied,half95=half,lower_oriented=oriented))
        dump(d+'/pair_'+label,out,verify)


def aggregate(cases,tables,verify):
    groups=dict(all=np.ones(len(cases),bool),stable=np.array([r['rules']==12 for r in cases]),
        spare=np.array([bool(r['spare'])for r in cases]),
        stable26=np.array([r['rules']==12 and r['held']>=26 for r in cases]),
        deletion27=np.array([r['held']==27 for r in cases]))
    all24=np.stack([q['wins'][:,-1,0]for q in tables])/REPS
    require(np.all(all24>=0),'missing fixed controls')
    selected=set(DISPLAY)
    selected.update(cases[i]['case']for i in np.argmax(all24,axis=1))
    for take in (groups['all'],groups['stable']):
        selected.add(cases[np.argmax(all24.min(0)*take)]['case'])
    margins=[]
    reduced=[]
    thresholds=[]
    checks=[]
    for name,mask in groups.items():
        for d,x in zip(DS,tables,strict=True):
            for key in ('best24','AP192','L','U','Bm'):
                j=COMP.index(key)
                valid=mask&(x['wins'][:,j,0]>=0)
                if not valid.any():
                    continue
                frac=x['wins'][valid,j,0]/REPS
                thresholds.append(dict(group=name,dataset=d,against=key,n=int(valid.sum()),
                   ge50=int((frac>=.5).sum()),ge90=int((frac>=.90).sum()),**characterize(frac)))
                for z,k in enumerate(METRICS):
                    gaps=x['estimate'][valid,j,z]
                    bound=x['common'][valid,j,z]
                    signed=gaps[:,1]if k!='fp' else -gaps[:,2]
                    obs=gaps[:,0]if k!='fp'else -gaps[:,0]
                    inclusive=k in ('fp','auroc')
                    checks.append(dict(group=name,dataset=d,against=key,n=len(obs),metric=k,
                              primary=int(k in cardinal(d)),median_gain=np.median(obs),
                              positive=int((signed>0).sum()),zero_or_better=int((signed>=0).sum()),
                              half_positive=int((obs>bound[:,0]).sum()),seven_positive=int((bound[:,2]>0).sum()),
                              meets_rule=int(((signed>=0)if inclusive else(signed>0)).sum()),
                              seven_meets=int(((bound[:,2]>=0)if inclusive else(bound[:,2]>0)).sum())))
    for i,r in enumerate(cases):
        summary={k:r[k]for k in FIELDS}
        summary['focus']=int(r['case']in selected)
        for d,x in zip(DS,tables,strict=True):
            for k in ('AP192','best24','L','U','Bm'):
                j=COMP.index(k)
                if x['wins'][i,j,0]>=0:
                    summary[d+'_'+k]=x['wins'][i,j,0]/REPS
            if r['case']not in selected:
                continue
            for j,k in enumerate(COMP):
                if x['wins'][i,j,0]<0:
                    continue
                for l,metric in enumerate(METRICS):
                    a=x['estimate'][i,j,l]
                    b=x['common'][i,j,l]
                    margins.append(dict(case=r['case'],dataset=d,comparison=k,metric=metric,
                          difference=a[0],lower=a[1],upper=a[2],better=a[3],near=a[4],
                          half95=b[0],oriented_lower=b[2],retention=x['wins'][i,j,0]/REPS))
        reduced.append(summary)
    dump('cases',reduced,verify)
    dump('witness',margins,verify)
    dump('group',thresholds,verify)
    dump('interval_counts',checks,verify)
    print('focus',sorted(selected),flush=True)


def run(verify):
    stamp=check()
    cases=pi.rows()
    tables=[]
    for d in DS:
        t=panel(d,stamp)
        packet(d,t,cases,verify)
        tables.append(t)
    aggregate(cases,tables,verify)
    require(stamp==check(),'source drift')


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    run(ap.parse_args().verify)
