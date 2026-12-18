"""Measure the realized development range, including old levels and deterministic limits."""
import argparse
import sys
import time

import numpy as np

from common6 import ALL, csv_rows, hashfile, load, require, run_dir
from analysis6 import checked_csv
from contract6 import read_row
import wide_plan as w
from authority import allocate
import wide_accept as accept
import stages
import challenger_plan as challenge
import confirm
from design import COMBINED
from dev_contrasts import draws
from development import collection
sys.path.insert(0,str(w.DIR.parent/'scales'))
import axes
from scale_run import stable_array, fixed
from cache_maps import open_column, ORDERS

AX={'D1':'D1_k','A1':'A1_k','lambda':'lambda','fixed':'beta_fixed','linear':'beta_linear'}
OUT=w.DIR/'results'
NAME='wide-assessment'


def axes_for(spec):
    result={k:dict(axes.AXES[v]) for k,v in AX.items()}
    for arm,(axis,x) in spec.items():
        require(x not in result[axis],'repeated operating level')
        result[axis][x]=arm
    result={k:dict(sorted(group.items())) for k,group in result.items()}
    result['lambda']['pure_A']='AN'
    result['D1']['global_mean']='G_1'
    return result


def summary(groups,arms,stats,order=None):
    for metric,matrix in stats.items():
        for axis,levels in groups.items():
            scores=matrix[:,[arms.index(a) for a in levels.values()]]
            point=scores[0]
            err=scores[1:]-point
            rad=float(np.quantile(np.ptp(err,axis=1),.95))
            peak=point.max()
            ref=arms.index('ST')
            for j,(x,a) in enumerate(levels.items()):
                gap=peak-point[j]
                d=scores[:,j]-matrix[:,ref]
                lo,hi=np.quantile(d[1:],[.025,.975])
                prev=j-1 if j else j
                entry=dict(axis=axis,metric=metric,arm=a,index=j,value=x,source='old' if a in COMBINED else 'new',
                        observed=point[j],gap=gap,joint_low=gap-rad,joint_high=gap+rad,radius=rad,
                        within_005=int(gap<=.005+1.e-12),within_01=int(gap<=.01+1.e-12),
                        vs_ST=d[0],vs_ST_low=lo,vs_ST_high=hi,delta_previous=point[j]-point[prev],
                        peak_fraction=float(np.mean(scores[1:,j]==scores[1:].max(1))))
                if order is not None:
                    y=order[a]
                    prev=order[list(levels.values())[prev]]
                    end=order[list(levels.values())[-1]]
                    for label,other in (('previous',prev),('last',end),('ST',order['ST'])):
                        matches=overlap(y,other)
                        entry['equal_set_'+label]=int((matches==192).sum())
                        entry['equal_order_'+label]=int((y==other).all(1).sum())
                        entry['changed_cells_'+label]=float((192-matches).mean())
                yield entry


def overlap(y,z):
    mask=np.zeros((len(y),576),bool)
    np.put_along_axis(mask,z,True,axis=1)
    return np.take_along_axis(mask,y,axis=1).sum(1)


def orders_for(q,groups,idx):
    collect=tuple(dict.fromkeys(a for v in groups.values() for a in v.values()))
    parent=open_column(w.DS,'dev','order')
    lookup=stages.read_index('dev',w.DS,w.main_check())
    full={a:np.full((len(q),192),-1,dtype=np.int16) for a in collect}
    for j,s in enumerate(q):
        before=read_row(lookup[s['id']])
        after=read_row(idx[s['id']])
        require(after['extended_row']==lookup[s['id']]['sha'] and s['sha256']==after['image'],
                'order binding')
        added={**before['outputs'],**after['outputs']}
        for a in collect:
            full[a][j]=parent[j,ORDERS.index(a)] if a in ORDERS else added[a]['selection_order']
    for z in full.values():
        require(z.min()>=0 and z.max()<576 and (np.diff(np.sort(z),axis=1)>0).all(),'bad order')
    return full


def run(verify):
    start,cpu=time.time(),time.process_time()
    w.install()
    spec=w.specification()
    stamp=w.check()
    q,y,idx=accept.bound('dev',stamp)
    pq,px=stages.load_scores('dev',w.DS,w.main_check())
    cq,cx=confirm.scores('dev',w.DS,challenge.check())
    require(pq==q==cq and np.array_equal(px[:,:len(ALL)],cx[:,:len(ALL)]),'unaligned controls')
    arms=tuple((*COMBINED,*challenge.ARMS,*spec))
    scores=np.column_stack((px,cx[:,len(ALL):],y))
    require(len(set(arms))==231+len(spec) and scores.shape==(631,len(arms)),'missing scores')
    refs=('wide-dev','extra-dev',challenge.tag('dev',w.DS))
    meta=dict(protocol=stamp,version=hashfile(__file__),seal=hashfile(w.LOCK),arms=list(arms),
          inputs={p:hashfile(run_dir(p)/'accepted.json') for p in refs},seed=42,draws=2000)
    folder=run_dir(NAME) if verify else allocate(NAME,[run_dir(k).name for k in refs],design=meta)
    require(load(folder/'config.json')['scope']==dict(design=meta),'assessment drift')
    dev=list(collection(q,scores,arms))
    from sklearn.metrics import average_precision_score,roc_auc_score
    labels=[s['gold'] for s in q]
    for j,v in enumerate(dev):
        require(abs(v['ap']-average_precision_score(labels,scores[:,j]))<1.e-12
            and abs(v['auroc']-roc_auc_score(labels,scores[:,j]))<1.e-12,'independent check')
    stats=draws(q,scores)
    for k,x in stats.items():
        np.testing.assert_allclose(x[0],[v[k] for v in dev],rtol=0.,atol=2.e-14)
    groups=axes_for(spec)
    data=list(summary(groups,arms,stats,orders_for(q,groups,idx)))
    refs=csv_rows(w.DIR.parent/'scales/results/dev_levels.csv')
    known={(v['arm'],v['metric']):float(v['score']) for v in refs}
    require(all((v['arm'],v['metric']) not in known or
               abs(known[v['arm'],v['metric']]-v['observed'])<1.e-12 for v in data),'old estimates')
    tables={k:checked_csv(OUT/(k+'.csv'),v,verify) for k,v in (('development',dev),('curves',data))}
    files={k:stable_array(folder/(k+'.npy'),x,verify) for k,x in stats.items()}
    fixed(folder/'accepted.json',dict(design=meta,tables=tables,files=files),verify)
    print('verified',folder.name,tables,'wall',time.time()-start,'cpu',time.process_time()-cpu,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    run(ap.parse_args().verify)
