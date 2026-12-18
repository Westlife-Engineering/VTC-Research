"""Sensitivity of a numerical scale versus interaction with other factors and scene changes."""
import argparse
import time
import numpy as np
from common6 import DS, hashfile, load, require, run_dir
from statistics6 import read_calibration
from verification.archived import install
import axes as a
import scale_run as run
import route_statistics as rs
from draw_run import registered

NAME='scales-assess-'
OBJECTIVES=('auroc','ap','micro_tp','fp','tp','micro_at_05')
NEAR=(.005,.01,.02)


def families():
    ans={k:[(arm,k) for arm in a.PATHS] for k in ('AP192','ST','AN','AnomalyDINO672')}
    for side in ('low','high'):
        ans[side]=[(arm,v[side+'_arm']) for arm,v in a.SWITCHES.items()]
    return ans


def max_range(draws):
    # Simultaneous radius for *every* difference within one axis, including the sample's best level.
    require(draws.ndim==2 and min(draws.shape)>=2 and np.isfinite(draws).all(),'draws')
    errors=draws[1:]-draws[0]
    return float(np.quantile(np.ptp(errors,axis=1),.95,method='linear'))


def local_choices(data,eps):
    """Per-product upper diagnostic. No level chosen by this function is used for another run."""
    require(data.ndim==2 and np.isfinite(data).all(),'heterogeneity')
    oracle=data.max(1)
    gap=oracle[:,None]-data
    global_index=int(data.mean(0).argmax())
    winners=(gap==0).sum(0)
    close=(gap<=eps+1.e-14).sum(0)
    if len(data)==1:
        return winners,close,None,global_index,oracle.mean(),None
    remaining=data.sum(0)-data
    keep=remaining.argmax(1)
    # A tie is resolved by the first (numeric ascending or named) level.
    return winners,close,keep,global_index,oracle.mean(),float(data[np.arange(len(data)),keep].mean())


def sensitivity(ds,est,products,categories):
    labels=a.ARMS
    results=[]
    ablation=[]
    scene=[]
    for axis,settings in a.AXES.items():
        arms=tuple(settings.values())
        values=tuple(settings)
        indexes=[labels.index(k) for k in arms]
        for metric in OBJECTIVES:
            sign=-1. if metric=='fp' else 1.
            draws=est[metric][:,indexes]*sign
            point=draws[0]
            peak=int(np.argmax(point))
            low=int(np.argmin(point))
            width=max_range(draws)
            size=len(arms)
            freq=(draws[1:]==draws[1:].max(1,keepdims=True)).mean(0)
            prefix=dict(dataset=ds,axis=axis,component=a.PART[axis],background=a.WITNESS.get(axis,''),
                        metric=metric)
            agg=dict(**prefix,n_levels=size,best=arms[peak],best_level=values[peak],best_value=sign*point[peak],
                 worst=arms[low],range=float(np.ptp(point)),radius=width,
                 range_lower=max(0.,float(np.ptp(point))-width),indistinct=int((point>=point[peak]-width).sum()),
                 close_005='',close_01='',close_02='',low_end_005='',high_end_005='',
                 oracle_product='',oracle_gap='',heldout_other='',heldout_gap='',heldout_products='')
            gap=point[peak]-point
            level=[dict(**prefix,index=j,value=v,arm=arms[j],score=sign*point[j],
                    regret=gap[j],joint_min=gap[j]-width,joint_max=gap[j]+width,
                    draw_best_all_ties=freq[j],top_products='',within_005_products='',other_product_pick='')
                    for j,v in enumerate(values)]
            if metric in ('ap','auroc'):
                block=products[metric][:,indexes]
                require(np.allclose(point,block.mean(0),atol=1.e-12,rtol=0.),'not product balanced')
                number,near,keep,idx,oracle,held=local_choices(block,.005)
                require(np.isclose(point[idx],point[peak],rtol=0.,atol=1.e-12),'peak tie or macro')
                flags=gap<=.005+1.e-14
                agg.update(close_005=int(flags.sum()),close_01=int((gap<=.01+1.e-14).sum()),
                    close_02=int((gap<=.02+1.e-14).sum()),low_end_005=int(flags[0]),high_end_005=int(flags[-1]),
                    oracle_product=oracle,oracle_gap=oracle-point[peak],heldout_products=len(block))
                if held is not None:
                    agg.update(heldout_other=held,heldout_gap=point[peak]-held)
                for j,v in enumerate(level):
                    v.update(top_products=number[j],within_005_products=near[j],
                             other_product_pick=int((keep==j).sum()) if keep is not None else '')
                for i,cat in enumerate(categories):
                    best=int(block[i].argmax())
                    scene.append(dict(**prefix,category=cat,peak=values[best],
                         best=block[i,best],global_level=values[peak],global_score=block[i,peak],
                         selected_without_product=values[keep[i]] if keep is not None else '',
                         score_without_product=block[i,keep[i]] if keep is not None else '',
                         levels_within_005=int((block[i]>=block[i,best]-.005-1.e-14).sum())))
            ablation.extend(level)
            results.append(agg)
    return dict(ranges=results,levels=ablation,scene=scene)


def switches(ds,q,x,est,product,categories,cal,quality):
    labels=a.ARMS
    offset=len(a.ext.COMBINED)
    ids=np.arange(offset,len(labels))
    point={k:m[0] for k,m in est.items()}
    summary={v['arm']:v for v in quality}
    rows=[]
    for j,(arm,spec) in enumerate(a.SWITCHES.items()):
        row=dict(dataset=ds,**spec,strict_both=int(all(
                point['micro_tp'][ids[j]]>point['micro_tp'][k] and
                point['fp'][ids[j]]<=point['fp'][k] and
                point['auroc'][ids[j]]>=point['auroc'][k]-4*np.finfo(float).eps
                for k in (a.LO[j],a.HI[j]))))
        for metric,y in point.items():
            vals=y[a.LO[j]],y[a.HI[j]]
            target=min(vals) if metric=='fp' else max(vals)
            row[metric+'_vs_better_endpoint']=y[ids[j]]-target
        row['strict_AP192']=summary[arm]['AP192_strict']
        rows.append(row)
    flags=rs.alarms(q,x,labels,cal.cuts)
    micro=np.asarray([bool(s.get('micro')) for s in q])
    normal=np.asarray([not s['gold'] for s in q])
    transfers=[]
    for side,idx in [('low',a.LO),('high',a.HI)]:
        for label,select,metric in (('micro',micro,'micro_tp'),('normal',normal,'fp'),('positive',~normal,'tp')):
            test=flags[select][:,ids]
            ref=flags[select][:,idx]
            gain=(test&~ref).sum(0)
            loss=(ref&~test).sum(0)
            require(np.array_equal(gain-loss,point[metric][ids]-point[metric][idx]),'switch net')
            transfers.extend(dict(dataset=ds,arm=k,reference=labels[idx[j]],side=side,subset=label,
                 positive_change=gain[j],negative_change=loss[j],net=gain[j]-loss[j])
                 for j,k in enumerate(a.PATHS))
    return dict(switch_gain=rows,switch_transfers=transfers)


def tables(ds,q,x,cal,est,product,categories):
    tables=rs.tables(ds,a.ARMS,q,x,cal,est,product,categories)
    rs.parent_check(ds,tables['quality'])
    tables.update(sensitivity(ds,est,product,categories))
    tables.update(switches(ds,q,x,est,product,categories,cal,tables['quality']))
    tables['intervals']=list(rs.comparisons(ds,a.ARMS,est,families()))
    return tables


def execute(ds,workers,mode,verify):
    start=time.time()
    install()
    stamp=run.check()
    name=NAME+ds
    parents=run.tag('cal',ds),run.tag('test',ds)
    path=run_dir(parents[0])/'cuts.json'
    require(hashfile(path)==load(run_dir(parents[1])/'accepted.json')['cuts'],'cutoff digest')
    cal=read_calibration(path)
    cq,cx=run.data('cal',ds,stamp)
    q,x=run.data('test',ds,stamp)
    if mode=='audit':
        from cross_audit import audit
        return audit(ds,a.ARMS,cq,cx,q,x,lambda k:rs.read(name,k,stamp))
    if mode=='run':
        registered(name,ds,a.ARMS,(cq,cx),(q,x),cal,stamp,parents,workers,verify)
    estimate=rs.read_draws(name,ds,a.ARMS,stamp,parents)
    result=tables(ds,q,x,cal,*estimate)
    require(stamp==run.check(),'scale experiment changed')
    rs.save(name,result,stamp,verify)
    print('accepted',name,len(result),'elapsed',time.time()-start,'cpu',time.process_time(),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--mode',choices=('run','tables','audit'),default='run')
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--verify',action='store_true')
    opts=ap.parse_args()
    execute(opts.dataset,opts.workers,opts.mode,opts.verify)
