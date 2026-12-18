"""Paired conditional contrasts and nonadditivity, with a fixed-risk AUROC partition."""
import argparse
from collections import defaultdict
import os
import time

import numpy as np

from analysis6 import checked_csv
from common6 import DS, csv_rows, hashfile, load, put, require, run_dir
import grid as g
from prepare import check, fixed, get, install, state, tag
from resample import METRICS, matrix, name
from statistics6 import read_calibration
from stats_bootstrap6 import intervals
from contrasts import _inventory, _metrics_tables

INDEX={a:i for i,a in enumerate(g.ARMS)}
ROWS=np.arange(len(g.CONTROLS),len(g.ARMS))
PAIR_COLS={k:np.asarray([INDEX[p[k]] for p in g.PROBES.values()]) for k in ('low','high')}
GRID_POS=np.asarray([INDEX[a] for a in g.GRID])
OBS=('micro_tp','fp','tp','auroc','ap','micro_at_05')


def quantity(ds,reference,metric,diff):
    """Max-centered simultaneous bound for the supplied family within one metric."""
    require(diff.ndim==2 and np.isfinite(diff).all(),'undefined paired family')
    point=diff[0]
    lo,hi,valid=intervals(diff)
    radius=float(np.quantile(np.abs(diff[1:]-point).max(axis=1),.95,method='linear'))
    summary=dict(dataset=ds,reference=reference,metric=metric,n=len(point),
                 radius=radius,valid=int(min(valid)),larger=int((point>0).sum()),smaller=int((point<0).sum()),
                 positive_bound=int((point>radius).sum()),negative_bound=int((point< -radius).sum()))
    return summary,np.column_stack((point,lo,hi,point-radius,point+radius))


def differences(ds,est):
    """All choices against the common anchors and the two static constituents."""
    summaries=[]
    for ref in (*g.TARGETS,'low','high'):
        j=PAIR_COLS[ref] if ref in PAIR_COLS else [INDEX[ref]]
        results=[dict(dataset=ds,arm=a,reference=ref) for a in g.PATHS]
        for metric in OBS:
            array=est[metric]
            info,limits=quantity(ds,ref,metric,array[:,ROWS]-array[:,j])
            summaries.append(info)
            for row,v in zip(results,limits,strict=True):
                for k,x in zip(('delta','low','high','joint_low','joint_high'),v,strict=True):
                    row[metric+'_'+k]=float(x)
        yield 'vs_'+ref,results
    yield 'families',summaries


def changes(a,b):
    """Scores measured when moving one coordinate at a time away from (a,a)."""
    ids=[INDEX[g.NAMES[a,x]] for _,x in g.neighboring(a,b)]
    return INDEX[g.NAMES[a,b]],INDEX[a],ids


ADDITIVITY=tuple(changes(v['low'],v['high']) for v in g.PROBES.values()
                if v['group']=='grid' and v['n_changed']>=2)


def interaction_dense(metric,terms):
    """M(a,b) - M(a,a) minus the sum of conditional single changes at a."""
    end,base,singles=zip(*terms,strict=True)
    base=np.asarray(base)
    out=metric[:,list(end)]-metric[:,base]
    for j in range(max(map(len,singles))):
        columns=[x[j] if len(x)>j else i for i,x in zip(base,singles,strict=True)]
        out-=metric[:,columns]-metric[:,base]
    return out


def nonadditive(ds,est):
    rows=[dict(dataset=ds,arm=g.ARMS[end],single_count=len(items)) for end,_,items in ADDITIVITY]
    summaries=[]
    require(len(rows)==7272,'multi-factor paths')
    for metric in ('micro_tp','fp','tp','auroc','ap'):
        diff=interaction_dense(est[metric],ADDITIVITY)
        info,values=quantity(ds,'additive_high',metric,diff)
        summaries.append(info)
        for row,z in zip(rows,values,strict=True):
            for k,x in zip(('delta','low','high','joint_low','joint_high'),z,strict=True):
                row[metric+'_'+k]=float(x)
    return rows,summaries


def contexts(ds,est):
    """Identify responses to the same 93 contrasts on each side of the gate."""
    design={v:i for i,v in enumerate(g.COORD.values())}
    inventory=tuple(_inventory(design))
    fields=('micro_tp','fp','tp','auroc','ap')
    require(len(inventory)==93 and len(design)==90,'factor inventory')
    out=[]
    for mode in ('fixed','high_mean','low_mean','high_given_AP','high_given_low','low_given_AP','low_given_high'):
        if mode in ('high_mean','low_mean'):
            # In the 90x90 row=low, column=high. Average the 90 possible other branches.
            axis=1 if mode=='high_mean' else 2
            values={k:est[k][:,g.TABLE].mean(axis=axis) for k in fields}
        else:
            if mode=='fixed':
                ix=GRID_POS
            elif mode.startswith('high'):
                a=g.AP if mode.endswith('AP') else g.LOW
                ix=[INDEX[g.NAMES[a,b]] for b in g.GRID]
            else:
                b=g.AP if mode.endswith('AP') else g.HIGH
                ix=[INDEX[g.NAMES[a,b]] for a in g.GRID]
            values={k:est[k][:,ix] for k in fields}
        rows,backgrounds=_metrics_tables(ds,values,inventory)
        require(len(rows)==465 and len(backgrounds)==927,'missing stratified effects')
        out.extend(dict(context=mode,**v) for v in rows)
    return out


def intra_partitions(q,matrix,flags):
    """Within-branch ROC contributions. Normalize by all pairs of each product.

    For each column and product the within-low and within-high terms only
    depend on the fixed endpoints on the corresponding side. Translating a
    branch by a constant cannot change these terms in exact arithmetic.
    """
    label=np.array([bool(s['gold']) for s in q])
    cats=np.asarray([s['category'] for s in q])
    products=np.unique(cats)
    out=np.zeros((2,matrix.shape[1]))
    mass=np.zeros(2)
    for c in products:
        cat=cats==c
        denom=int((label&cat).sum())*int((~label&cat).sum())
        require(denom>0,'product has one class')
        for i,s in enumerate((~flags,flags)):
            pos=matrix[label&cat&s].T
            neg=matrix[~label&cat&s].T
            n=len(products)*denom
            mass[i]+=pos.shape[1]*neg.shape[1]/n
            for j,(a,b) in enumerate(zip(pos,neg,strict=True)):
                v=np.sort(b)
                score=np.searchsorted(v,a,'left').sum()+np.searchsorted(v,a,'right').sum()
                out[i,j]+=score/(2*n)
    return out,mass


def partition(ds,q,scores,gate,area):
    """All transported and comparator scores use the same positive-negative pairs."""
    flags=gate[:,0].astype(bool)
    exact,mass=intra_partitions(q,scores[:,:len(g.CONTROLS)],flags)
    # P2 and P3 are nonconstant inside the binary partition and count as comparators.
    left=np.r_[np.arange(len(g.CONTROLS)),PAIR_COLS['low']]
    right=np.r_[np.arange(len(g.CONTROLS)),PAIR_COLS['high']]
    lo,hi=exact[0,left],exact[1,right]
    cross=area-lo-hi
    require(min(cross)>=-1.e-12 and max(cross)<=1.-mass.sum()+1.e-12,'negative rank component')
    ref=INDEX[g.AP]
    result=[]
    for j,a in enumerate(g.ARMS):
        same=(lo[j]-lo[ref])+(hi[j]-hi[ref])
        between=cross[j]-cross[ref]
        require(abs(same+between-area[j]+area[ref])<1.e-12,'rank partition')
        result.append(dict(dataset=ds,arm=a,mass_low=mass[0],mass_high=mass[1],
                   low=lo[j],high=hi[j],cross=cross[j],same_delta=same,cross_delta=between))
    return result


def screen(v,j,relaxed=False):
    return ((v['micro_tp']>v['micro_tp'][j])&(v['fp']<=v['fp'][j]+9*relaxed)&
            (v['auroc']>=v['auroc'][j]-.005*relaxed-4*np.finfo(float).eps))


def observed(ds,q,scores,cal,est,products,categories):
    """Cross-check raw alarms and threshold perturbations; omit each product in turn."""
    point={k:v[0] for k,v in est.items()}
    normal=np.array([not s['gold'] for s in q])
    micro=np.array([bool(s.get('micro')) for s in q])
    cat=np.array([s['category'] for s in q])
    require(categories==sorted(set(cat)),'product order')
    base=INDEX[g.AP]
    n=len(g.ARMS)
    flags=np.zeros_like(scores,dtype=bool)
    lower=np.zeros((2,n),dtype=np.int64)
    upper=lower.copy()
    by_product=[]
    texture=np.array([s.get('texture')=='high' for s in q])&normal
    for i,c in enumerate(categories):
        use=cat==c
        cut=np.array([cal.cuts[c][a] for a in g.ARMS])
        flags[use]=scores[use]>cut
        for total,eps in ((lower,-1.e-6),(upper,1.e-6)):
            alarms=scores[use]>cut+eps
            total[0]+=alarms[micro[use]].sum(0)
            total[1]+=alarms[normal[use]].sum(0)
        for j,a in enumerate(g.ARMS):
            by_product.append(dict(dataset=ds,category=c,arm=a,**{k:float(v[i,j]) for k,v in products.items()}))
    for k,ix in [('micro_tp',micro),('fp',normal),('tp',~normal)]:
        require(np.array_equal(flags[ix].sum(0),point[k]) and np.array_equal(
                products[k].sum(0),point[k]),'replay mismatch '+k)
    same=np.zeros(n,dtype=np.int64)
    for alarms in (lower,[point['micro_tp'],point['fp']],upper):
        same+=((alarms[0]>alarms[0][base])&(alarms[1]<=alarms[1][base])&(point['auroc']>=point['auroc'][base]))
    indicators={}
    for anchor in (*g.TARGETS,'ST','AN'):
        for soft in (False,True):
            indicators[anchor+('_passes' if soft else '_strict')]=screen(point,INDEX[anchor],soft)
    for side,cols in PAIR_COLS.items():
        passable=(
             (point['micro_tp'][ROWS]>point['micro_tp'][cols])&(point['fp'][ROWS]<=point['fp'][cols])&
             (point['auroc'][ROWS]>=point['auroc'][cols]))
        indicators[side+'_strict']=np.r_[np.zeros(len(g.CONTROLS),dtype=bool),passable]
    omitted=[]
    alarms={}
    for i in range(len(categories)) if len(categories)>1 else ():
        reduced={k:(np.delete(products[k],i,axis=0).mean(0) if k=='auroc' else point[k]-products[k][i])
                 for k in ('micro_tp','fp','auroc')}
        omitted.append(screen(reduced,base))
    if omitted:
        alarms['omitted_strict']=np.sum(omitted,axis=0)
    for metric,idx in (('micro',micro),('normal',normal),('positive',~normal)):
        z=flags[idx]
        alarms[metric+'_plus']=(z&~z[:,[base]]).sum(0)
        alarms[metric+'_minus']=(~z&z[:,[base]]).sum(0)
    alarms.update(high_texture_fp=flags[texture].sum(0),micro_lower=lower[0],micro_upper=upper[0],
                  fp_lower=lower[1],fp_upper=upper[1],same_epsilon_strict=same)
    require(not np.any(normal&micro),'invalid label')
    summary=[dict(dataset=ds,category='ALL',arm=a,normal=int(normal.sum()),micro=int(micro.sum()),
                 positive=int((~normal).sum()),**{k:v[j] for k,v in point.items()},
                 micro_tp_at_05=point['micro_at_05'][j]*micro.sum(),
                 **{k:int(v[j]) for k,v in {**indicators,**alarms}.items()})
            for j,a in enumerate(g.ARMS)]
    return summary,by_product


def read(ds,key):
    folder=run_dir(name(ds))/'analysis'
    rec=load(folder/'accepted.json')
    path=folder/(key+'.csv')
    require(rec['statistics']==hashfile(folder.parent/'accepted.json')
            and rec['files'][key]['sha256']==hashfile(path),'conditional records')
    return csv_rows(path)


def run(ds,verify):
    install()
    stamp=check()
    start=time.time()
    where=run_dir(name(ds))
    dest=where/'analysis'
    cal=read_calibration(run_dir(tag('cal',ds))/'cuts.json')
    q,scores=get('test',ds,stamp)
    gate=state('test',ds,stamp)
    est,products,categories=matrix(ds,stamp)
    tables={}
    def save(key,rows):
        require(key not in tables,'duplicate key')
        tables[key]=checked_csv(dest/(key+'.csv'),rows,verify)
    quality,by_product=observed(ds,q,scores,cal,est,products,categories)
    save('quality',quality)
    save('by_product',by_product)
    save('thresholds',cal.rows)
    save('partition',partition(ds,q,scores,gate,est['auroc'][0]))
    for key,rows in differences(ds,est):
        save(key,rows)
    rows,summaries=nonadditive(ds,est)
    save('nonadditivity',rows)
    save('nonadditive_families',summaries)
    save('contexts',contexts(ds,est))
    require(stamp==check(),'conditional protocol drift')
    fixed(dest/'accepted.json',dict(stamp=stamp,files=tables,statistics=hashfile(where/'accepted.json')),verify)
    print('verified conditional analysis',ds,len(g.ARMS),len(tables),time.time()-start,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--audit',action='store_true')
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    if args.audit:
        from cross_audit import audit
        install()
        stamp=check()
        ds=args.dataset
        audit(ds,g.ARMS,*get('cal',ds,stamp),*get('test',ds,stamp),lambda k:read(ds,k))
    else:
        run(args.dataset,args.verify)
