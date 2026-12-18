"""Post-hoc diagnostics. Never called from image routing or mixed with competitive scores.

Partition the rank statistic into four gate combinations of (positive,normal).
Counterfactuals use the frozen reference score means and a fresh calibration of
each modified score. The 14 preplanned controls are checked element for element.
"""
import os
import sys

import numpy as np

from analysis6 import checked_csv, keyed
from common6 import ALL, DS, require
from cache_maps import open_column, ORDERS
from normal_support import reference
from policy_run import OUT, data, install
import policy
from public_tables import read_table
from response_audit import responses

SIDE=('low_low','low_high','high_low','high_high')


def auc_parts(scores,positive,flags):
    """Contributions (including ties) each normalized by all positive-normal pairs."""
    n=int(positive.sum())*int((~positive).sum())
    assert n>0
    out=[]
    for side in (~flags,flags):
        a=scores[positive&side]
        for other in (~flags,flags):
            b=np.sort(scores[~positive&other])
            w=np.searchsorted(b,a,'left').sum()+np.searchsorted(b,a,'right').sum()
            out.append(w/(2.*n))
    return np.array(out)


def ap(y,s):
    order=np.argsort(-s,kind='stable')
    end=np.flatnonzero(np.r_[s[order][:-1]!=s[order][1:],True])
    c=np.cumsum(y[order])[end]
    return float(np.sum(np.diff(np.r_[0,c])*c/(end+1))/c[-1])


def cutoff(c):
    i=(95*len(c)+99)//100-1
    return np.partition(c,i)[i]


def parts_for(ds,phase):
    q,s,c=data(phase,ds)
    maps=open_column(ds,phase,'input')
    labels=np.array([bool(r['gold']) for r in q])
    micro=np.array([bool(r.get('micro')) for r in q])
    cat=np.array([r['category'] for r in q])
    # One per-image table across only the 20 eligible endpoints. Keep the
    # unnormalized area mass so equality of areas is not affected by rounding.
    mass=np.full((len(q),len(ALL)),np.nan)
    if phase=='test':
        orders=open_column(ds,phase,'order')
        for i in np.flatnonzero(micro):
            ids,weights=q[i]['target']
            full=np.zeros(576,dtype=np.float64)
            full[ids]=weights
            for a in policy.FORMULA:
                mass[i,ALL.index(a)]=full[np.sort(orders[i,ORDERS.index(a)])].sum()
    out={}
    for name in sorted(set(cat)):
        i=np.where(cat==name)[0]
        ref=reference(ds,name)
        means=responses(ds,name).mean(axis=0)
        choice,_,gates,actual=policy.dispatch(maps[i,:4],ref,means,[q[u]['sha256'] for u in i])
        require(np.array_equal(choice,c[i]),'routing reconstruction')
        out[name]=dict(y=labels[i],m=micro[i],a=mass[i],actual=actual,score=s[i],gates=gates,
                       means={ALL.index(k):float(v) for k,v in zip(policy.ARMS,means,strict=True)})
    return out


def breakdown(observed,g,y,m,base,cut,cut0):
    alarm=observed>cut
    alarm0=base>cut0
    d={}
    raw=auc_parts(observed,y,g)
    ref=auc_parts(base,y,g)
    d['auroc']=raw.sum()
    d['ap']=ap(y,observed)
    d['auc_gap']=raw.sum()-ref.sum()
    for k,v in zip(SIDE,raw-ref,strict=True):
        d['auc_gap_'+k]=v
    for k,use in (('micro_tp',m),('fp',~y),('tp',y)):
        own=int((use&alarm).sum())
        old=int((use&alarm0).sum())
        diff_own=int((use&(observed>cut0)).sum())-old
        diff_new=own-int((use&(base>cut)).sum())
        score=(diff_own+diff_new)*.5
        d[k]=own
        d[k+'_score']=score
        d[k+'_threshold']=own-old-score
        d[k+'_high_net']=int((use&g&alarm).sum())-int((use&g&alarm0).sum())
    return d


def analyze(ds):
    fields=keyed(read_table(ds,'quality'),'arm')
    cp=parts_for(ds,'cal')
    tp=parts_for(ds,'test')
    require(cp.keys()==tp.keys(),'split')
    ap_col=policy.ALL_IDS.index('AP192')
    summaries=[]
    for j,(arm,(lo,hi,sig,q)) in enumerate(policy.ROUTES.items()):
        all_rows=[]
        offsets=[]
        for name in tp:
            c,t=cp[name],tp[name]
            a,b=t['actual'][lo],t['actual'][hi]
            require(c['actual']==t['actual'] and c['means']==t['means'],'normal endpoints')
            bias=t['means'][b]-t['means'][a]
            offsets.append(bias)
            def scores(x):
                flag=x['gates'][sig,q]
                s=x['score']
                u=s[:,a]
                w=np.where(flag,s[:,b],u)
                require(np.array_equal(w,s[:,len(ALL)+j]),'observed branch')
                out={'raw':w,'only':u+flag*bias,'removed':w-flag*bias}
                if (lo,hi) in policy.DIAG_PAIRS and (sig,q)==(policy.GATE,policy.LEVEL):
                    for k in ('only','removed'):
                        key='DIAG_shift_'+k+'_'+lo+'_to_'+hi
                        require(np.array_equal(out[k],s[:,policy.ALL_IDS.index(key)]),'control mismatch')
                return out
            c_s,t_s=scores(c),scores(t)
            y,m,g=t['y'],t['m'],t['gates'][sig,q]
            base=t['score'][:,ap_col]
            cut0=cutoff(c['score'][:,ap_col])
            alarms0=base>cut0
            raw=t_s['raw']>cutoff(c_s['raw'])
            delta=np.where(g,t['a'][:,b],t['a'][:,a])-t['a'][:,ap_col]
            require(np.isfinite(delta[m]).all(),'mass')
            row={}
            for k,flip in (('saved',m&~alarms0&raw),('lost',m&alarms0&~raw)):
                for v,where in (('less',delta<0),('same',delta==0),('more',delta>0)):
                    row[k+'_'+v]=int((flip&where).sum())
                row[k]=int(flip.sum())
            for variant,v in t_s.items():
                k=cutoff(c_s[variant])
                metrics=breakdown(v,g,y,m,base,k,cut0)
                for key,value in metrics.items():
                    if variant!='raw' and key not in ('auroc','ap','micro_tp','fp','tp'):
                        continue
                    row[variant+'_'+key]=value
            all_rows.append(row)
        score=dict(dataset=ds,arm=arm,mean_high_minus_low=np.mean(offsets),
                   min_high_minus_low=min(offsets),max_high_minus_low=max(offsets))
        for k in all_rows[0]:
            series=[r[k] for r in all_rows]
            score[k]=np.mean(series) if '_auc_gap' in k or k.endswith(('_auroc','_ap')) else sum(series)
        score['auc_gap_within']=score['raw_auc_gap_high_high']+score['raw_auc_gap_low_low']
        score['auc_gap_across']=score['raw_auc_gap_low_high']+score['raw_auc_gap_high_low']
        require(abs(score['auc_gap_within']+score['auc_gap_across']-score['raw_auc_gap'])<1.e-12,
                'AUC accounting')
        for k in ('auroc','ap','micro_tp','fp','tp'):
            require(abs(score['raw_'+k]-float(fields[arm][k]))<1.e-12,'raw observation mismatch')
            if k not in ('auroc','ap'):
                gain=int(fields[arm][k])-int(fields['AP192'][k])
                require(gain==score['raw_'+k+'_score']+score['raw_'+k+'_threshold'],'threshold accounting')
                if k=='micro_tp':
                    require(gain==score['saved']-score['lost'],'net gain')
        for k in ('raw','only','removed'):
            score[k+'_strict']=int(score[k+'_micro_tp']>int(fields['AP192']['micro_tp']) and
                    score[k+'_fp']<=int(fields['AP192']['fp']) and
                    score[k+'_auroc']>=float(fields['AP192']['auroc'])-1e-14)
        require(score['raw_strict']==int(fields[arm]['AP192_strict']),'strict criterion mismatch')
        summaries.append(score)
    return summaries


def self_test():
    rng=np.random.default_rng(33)
    for n in [5,8,21,102]:
        y=np.arange(n)%3==0
        for g in [np.ones(n,bool),np.zeros(n,bool),rng.uniform(size=n)>.4]:
            v=rng.integers(0,4,size=n)
            brute=np.zeros(4)
            for i in np.where(y)[0]:
                for j in np.where(~y)[0]:
                    brute[2*int(g[i])+int(g[j])]+=float(v[i]>v[j])+.5*float(v[i]==v[j])
            np.testing.assert_allclose(auc_parts(v,y,g),brute/(int(y.sum())*int((~y).sum())),rtol=0,atol=0)
    y=np.array([False,True,True,False,True])
    assert abs(ap(y,np.ones(5))-.6)<1.e-14


if __name__=='__main__':
    require(sys.argv[1:] in ([],['--verify']) and os.environ['CUDA_VISIBLE_DEVICES']=='','usage [--verify]')
    install()
    self_test()
    rows=[]
    for dataset in DS:
        x=analyze(dataset)
        print(dataset,len(x),sum(v['raw_strict'] for v in x),sum(v['removed_strict'] for v in x),
              sum(v['raw_strict']*v['removed_strict'] for v in x),flush=True)
        rows.extend(x)
    print(checked_csv(OUT/'offsets.csv',rows,bool(sys.argv[1:])))
