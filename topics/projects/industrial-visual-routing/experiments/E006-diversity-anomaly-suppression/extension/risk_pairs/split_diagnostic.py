"""P15b. Split an observed risk rule into within-stratum and cross-stratum effects."""
import argparse
from collections import Counter,defaultdict
import io
from pathlib import Path
import sys
import time
import unittest
import os

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score,roc_auc_score
from common6 import R, PLAN, ALL, csv_rows, keyset, put, sha, load, require, digest, hashfile, run_dir
from analysis6 import checked_csv
from verification.archived import install

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE.parent/'equal_support')]
from authority import AUTH, GUARD, END, allocate
import equal_replay as p
from equal_support.analytic import variants,labels
from decomposition import ProductAUROC
from sampled_ap import ROUTES,curves,differences

OUT=HERE/'results'
BASE=R/'extension/risk_pairs'
LOCK=BASE/'protocol.json'
DS=('VisA','MVTec','KSDD2')
FILES=('PLAN.md','MATH.md','decomposition.py','sampled_ap.py','split_diagnostic.py',
       'test_decomposition.py','test_sampled_ap.py','../authority.py')
REP,AP_REP=4095,511
NAME='risk-pair-'
PRE=dict(actual='',removed='REM_',only='ONLY_')
OLD=dict(center=(0.,'high'),static_plus=(1.,'high'),static_minus=(1.,'low'),
         forward=(1.,'rise'),reverse=(1.,'fall'))


def parents(ds):
    return p.tag('test',ds),'equal-assess-'+ds


def inputs(ds):
    t,a=parents(ds)
    return {k:hashfile(run_dir(k)/v) for k,v in ((t,'accepted.json'),(a,'report/accepted.json'))}


def form():
    return dict(source={f:hashfile(HERE/f) for f in FILES},authorization=AUTH,prior=p.check(),
                parents={d:inputs(d) for d in DS},versions=[sys.version,np.__version__,sklearn.__version__],
                spec=dict(groups=list(p.GROUP),kinds=list(PRE),sides=['high','low'],paths=list(ROUTES),
                          choices=list(OLD),seeds=list(p.SEEDS),datasets=list(DS),rep=REP,ap_rep=AP_REP))


def check():
    v=load(LOCK)
    require(v['spec']==form() and digest(v['spec'])==v['stamp'],'P15b dependency drift')
    return v


def seal():
    require(not LOCK.exists() and time.time()<END,'sealing scope')
    body=form()
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_decomposition','test_sampled_ap'])
    tst=unittest.TextTestRunner(verbosity=2).run(suite)
    require(tst.wasSuccessful() and not tst.skipped and tst.testsRun>=7 and body==form(),'preflight')
    put(LOCK,dict(spec=body,stamp=digest(body),sealed=time.time(),tests=tst.testsRun),pretty=True)
    print('sealed',check()['stamp'])


def previous(ds):
    folder=run_dir(parents(ds)[1])/'report'
    evidence=load(folder/'accepted.json')
    for tab in ('by_law','by_product'):
        require(hashfile(folder/(tab+'.csv'))==evidence['files'][tab]['sha256'],'parent CSV drift')
    rates={(r['category'],r['kind'],r['group'],float(r['dose']),r['direction']):float(r['auroc'])
           for r in csv_rows(folder/'by_law.csv')}
    metrics={(r['category'],r['arm']):(float(r['auroc']),float(r['ap']))
             for r in csv_rows(folder/'by_product.csv')}
    return rates,metrics


def save(path,x,verify):
    buf=io.BytesIO()
    np.save(buf,x,allow_pickle=False)
    raw=buf.getvalue()
    if not verify and not path.exists():
        with path.open('xb') as f:
            f.write(raw)
    require(hashfile(path)==sha(raw),'array drift '+path.name)
    return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=sha(raw))


def shuffle(ds,j,high,allow):
    trial=np.broadcast_to(high,(REP+1,len(high))).copy()
    rng=np.random.default_rng([42,DS.index(ds),j])
    ix=np.flatnonzero(allow)
    for z in trial[1:]:
        z[ix]=rng.permutation(high[ix])
    require(np.all(trial[:,~allow]==high[~allow]) and np.all(trial.sum(1)==high.sum()),'bad masks')
    return trial


def replay_ap(x,y,kind,masks,cat,metrics):
    def column(arm):
        return x[:,p.ARMS.index(PRE[kind]+arm)]
    out=[]
    data=[]
    for seed in p.SEEDS:
        keys={name:p.POS['cdf',dose,side,seed] for name,(dose,side) in OLD.items()}
        values=np.column_stack([column(keys[z]) for z in ('center','static_plus','static_minus')])
        result=curves(y,values,masks[:AP_REP+1],average_precision_score)
        for key,arm in keys.items():
            h,l=ROUTES[key]
            require(np.array_equal(column(arm),np.where(masks[0],values[:,h],values[:,l])) and
                    abs(result[key][0]-metrics[cat,PRE[kind]+arm][1])<1.e-12,'P15 sampled AP drift')
        out.append(dict(seed=seed,**{k:v[0] for k,v in result.items()}))
        data.append(differences(result))
    return out,np.stack(data)


def risk_table(ds,cat,metric,items):
    rec=[]
    data=[]
    for (kind,g),raw in items.items():
        high,low=raw.T
        for name,v in zip(('high','low','difference'),(high,low,high-low),strict=True):
            values=v[1:]
            data.append(v)
            rec.append(dict(dataset=ds,category=cat,metric=metric,kind=kind,group=g,side=name,observed=v[0],
                  mean=values.mean(),q025=np.quantile(values,.025),q975=np.quantile(values,.975),
                  excess=v[0]-values.mean(),left=int((v<=v[0]+1.e-12).sum()),
                  right=int((v>=v[0]-1.e-12).sum()),trials=len(values)))
    a=np.stack(data)
    deviation=np.abs(a-a.mean(1,keepdims=True))
    largest=deviation.max(0)
    for row,v in zip(rec,deviation,strict=True):
        row.update(abs_tail=float(np.mean(v>=v[0]-1.e-12)),joint_tail=float(np.mean(largest>=v[0]-1.e-12)),
                   family=len(rec),joint_radius=float(np.quantile(largest,.95,method='higher')))
    return rec

def compute(ds,folder,stamp,verify):
    rates,metrics=previous(ds)
    q,x,meta=p.data('test',ds,stamp)
    labels_all=labels(q)>0
    count=Counter(r['group_id'] for r in q)
    tables=defaultdict(list)
    pool=defaultdict(lambda:defaultdict(list))
    files={}
    cats=sorted({r['category'] for r in q})
    for j,cat in enumerate(cats):
        ti=np.flatnonzero([r['category']==cat for r in q])
        y=labels_all[ti]
        high=meta['risk'][ti]>=2.
        allow=np.array([count[q[i]['group_id']]==1 for i in ti])
        masks=shuffle(ds,j,high,allow)
        base=dict(dataset=ds,category=cat)
        record=dict(**base,images=len(ti),positive=int(y.sum()),high=int(high.sum()),
                    high_positive=int((y&high).sum()),fixed=int((~allow).sum()),keyset=keyset([q[i] for i in ti]))
        for name,arm in (('ap192','AP192'),('p3',p.P3)):
            ref=metrics[cat,arm]
            obs=x[ti,p.ARMS.index(arm)]
            require(np.allclose(ref,(roc_auc_score(y,obs),average_precision_score(y,obs)),atol=1.e-12,rtol=0.),
                    'anchor metrics')
            record.update({name+'_auroc':ref[0],name+'_ap':ref[1]})
        tables['products'].append(record)
        rule={}
        sampled=[]
        product=defaultdict(dict)
        mu=p.normal_response(ds,cat).mean(0)
        for kind,score in variants(x,ti,mu).items():
            m=ProductAUROC(score,y)
            for u,g in enumerate(p.GROUP):
                prob=meta['probability'][ti,u,-1]
                law=m.law(prob[:,0],prob[:,1])
                key=(kind,g)
                rule[key]=law.image_delta
                r=law.decompose(high)
                for k,(dose,side) in OLD.items():
                    require(abs(r.total[k]-rates[cat,kind,g,dose,side])<1.e-11,'P15 AUROC drift')
                core=dict(**base,kind=kind,group=g)
                tables['routes'].append(dict(**core,**r.total))
                for a,b in np.ndindex((2,2)):
                    size=r.pair_count[a,b]
                    cell=dict(**core,positive_high=a,negative_high=b,pairs=size,
                              all_pairs=r.total_pair_count,mass=size/r.total_pair_count)
                    for k in ROUTES:
                        cell[k+'_auc']=r.pair_auc[k][a,b] if size else ''
                        cell[k+'_contrib']=r.contribution[k][a,b]
                    for k in ('high','low'):
                        cell[k+'_effect']=r.single_sided_contribution[k][a,b]
                        cell[k+'_within']=r.single_sided_delta[k][a,b] if size else ''
                    tables['cells'].append(cell)
                h,l=[r.single_sided_contribution[k].sum() for k in ('high','low')]
                require(abs(h+l-r.total['static_plus']+r.total['static_minus'])<1.e-11 and
                        abs(h-l-r.total['forward']+r.total['reverse'])<1.e-11 and
                        np.max(abs(law.contributions(high)-[h,l]))<1.e-11,'direction drift')
            obs,raw=replay_ap(x[ti],y,kind,masks,cat,metrics)
            tables['ap'].extend(dict(**base,kind=kind,group='cdf',**v) for v in obs)
            sampled.append(raw)
            product['ap'][kind,'cdf']=raw.mean(0)
        from decomposition import risk_contributions
        require(list(rule)==[(k,g) for k in PRE for g in p.GROUP],'axes')
        coefs=np.column_stack(list(rule.values()))
        roc=risk_contributions(masks,coefs)
        require(roc.shape==(REP+1,12,2),'contribution shape')
        product['auroc']={key:roc[:,i] for i,key in enumerate(rule)}
        for metric,items in product.items():
            tables['reference'].extend(risk_table(ds,cat,metric,items))
            for k,x0 in items.items():
                pool[metric][k].append(x0)
        for typ,tensor in [('masks',masks),('influence',coefs),('auroc',roc),('ap',np.stack(sampled))]:
            f=folder/(typ+'-'+cat+'.npy')
            files[f.name]=save(f,tensor,verify)
    for metric,items in pool.items():
        tables['reference'].extend(risk_table(ds,'ALL',metric,{k:np.mean(v,axis=0) for k,v in items.items()}))
    require(len(tables['reference'])==(len(cats)+1)*45 and len(tables['cells'])==48*len(cats),
            'coverage')
    return tables,files


def run(verify):
    ctrl=check()
    all_rows=defaultdict(list)
    stamp=ctrl['spec']['prior']
    for ds in DS:
        src=[run_dir(n).name for n in parents(ds)]
        tag=NAME+ds
        spec=dict(stamp=ctrl['stamp'],dataset=ds,receipts=inputs(ds))
        start,cpu=time.time(),time.process_time()
        if not verify:
            require(start<END,'execution target elapsed')
        folder=run_dir(tag) if verify else allocate(tag,src,**spec)
        cfg=load(folder/'config.json')
        require(cfg['scope']==spec and cfg['run']==folder.name and cfg['parents']==src and
                cfg['plan']==PLAN and cfg['authorization']==AUTH and cfg['budgets']==GUARD and
                ctrl['sealed']<=cfg['created']<END,'registration')
        tables,files=compute(ds,folder,stamp,verify)
        for name,data in tables.items():
            files[name+'.csv']=checked_csv(folder/(name+'.csv'),data,verify)
            all_rows[name].extend(data)
        meta=dict(files=files,scope=spec,configuration=hashfile(folder/'config.json'),run=folder.name)
        require(inputs(ds)==spec['receipts'],'changed input')
        dest=folder/'accepted.json'
        if not dest.exists() and not verify:
            put(dest,dict(**meta,start=start,sealed=time.time(),cpu_seconds=time.process_time()-cpu),pretty=True)
        require(all(load(dest)[k]==v for k,v in meta.items()),'accepted drift')
        all_rows['receipts'].append(dict(dataset=ds,run=folder.name,stamp=ctrl['stamp'],
                                         evidence=hashfile(dest),files=len(files)))
        print('verified',ds,folder.name,len(files),round(time.time()-start,2),flush=True)
    require(check()==ctrl,'drift')
    for name,data in all_rows.items():
        print(name,checked_csv(OUT/(name+'.csv'),data,verify))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['seal','run'])
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    require(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    install()
    if args.mode=='seal':
        seal()
    else:
        run(args.verify)
