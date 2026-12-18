"""Compare all P18b endpoints under exactly matched offsets, with fixed risk masks."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import argparse
import sys
import time
import unittest

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score,roc_auc_score

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'high_endpoint'),str(HERE.parent)]
import endpoint as ep
from common6 import DS, PLAN, R, csv_rows, digest, hashfile, keyset, load, put, require, run_dir
from analysis6 import checked_csv
from authority import allocate, AUTH
from offset_sweep import sweep

DEN=1<<36
UNIT=96*DEN
LOW=ep.LOW
HIGH=ep.HIGH
ARMS=ep.NAMES
NAMES=('ap','auroc','micro_tp','fp','tp')
TYPES=('actual','zero','aligned','B1','ST')
GROUPS=('zero','aligned')
REFERENCE=('AP192','Z4_post_three_1_0_above','AnomalyDINO672')
GRID=(-16,-8,-4,-2,-1,-.5,-.25,-.125,-.0625,0,.0625,.125,.25,.5,1,2,4,8,16)
SIGNAL=tuple(ep.SIGNAL)
TAG='offset-sweep-'
LOCK=R/'extension/matched_offset/protocol.json'
OUT=HERE/'results'
FILES=('common_shift.py','test_common_shift.py','PLAN.md','offset_sweep.py','test_offset_sweep.py',
       'KERNEL.md','../authority.py','../high_endpoint/endpoint.py','../high_endpoint/fast_pairs.py',
       '../high_endpoint/fast_pairs.cpp','../risk_proxy/proxy_assess.py','../severity/results/comparison.csv',
       '../rank_match/position.py','../../results/quality.csv')
B=4096
TOL=1.e-12


def parents(ds):
    return (ep.LABEL+'test-'+ds,ep.prior.tag('cal',ds),ep.prior.tag('test',ds),
            ep.MAP.tag('cal',ds),ep.MAP.tag('test',ds),ep.prior.TAG)


def definition():
    old=ep.check()
    return dict(endpoint=old['stamp'],risk=old['spec']['prior'],hardware='CPU',code={
        k:hashfile(HERE/k) for k in FILES},inputs={k:hashfile(run_dir(k)/'accepted.json')
        for ds in DS for k in parents(ds)},authorization=AUTH,unit=UNIT,seed=[42,18,3],draws=B,
        metrics=list(NAMES),comparisons=list(TYPES),sources=list(SIGNAL),candidates=list(ARMS),
        low=ARMS[LOW],signal_threshold=ep.T,scale=list(GRID),python=sys.version,numpy=np.__version__,
        sklearn=sklearn.__version__)


def check():
    rec=load(LOCK)
    require(rec['definition']==definition() and digest(rec['definition'])==rec['stamp'],'offset protocol drift')
    return rec


def lattice(scores):
    raw=np.asarray(scores)
    require(raw.dtype==np.float64 and np.isfinite(raw).all() and np.abs(raw).max()<64,
            'finite, original binary64 response')
    v=(raw*DEN).astype(np.int64)
    require(np.array_equal(v/DEN,raw),'loss of archived precision')
    return 96*v


def offsets(normal):
    scores=lattice(normal)
    require(len(scores) in (12,32) and scores.shape[1]==len(ARMS),'normal references')
    totals=scores.sum(0)
    require(not (totals%len(scores)).any(),'non-integral reference')
    mu=totals//len(scores)
    return mu-mu[LOW]


def strata(labels,baseline):
    """P15e midpoint rule with equal responses constrained to the same half."""
    group=np.empty(len(labels),np.int8)
    for k in range(3):
        at=np.flatnonzero(labels==k)
        if not len(at):
            continue
        _,inv,n=np.unique(baseline[at],return_inverse=True,return_counts=True)
        midpoint=2*np.cumsum(n)-n
        group[at]=2*k+midpoint[inv]//len(at)
    return group


def assign(labels,baseline,valid,mask,seed):
    groups=strata(labels,baseline)
    out=np.broadcast_to(mask,(B,len(labels))).copy()
    rng=np.random.default_rng([42,18,3,*seed])
    movable=np.zeros(len(groups),bool)
    for c in np.unique(groups):
        idx=np.flatnonzero((groups==c)&valid)
        if len(idx) and 0<mask[idx].sum()<len(idx):
            movable[idx]=True
            out[1:,idx]=rng.permuted(out[1:][:,idx],axis=1)
        require((out[:,idx].sum(1)==mask[idx].sum()).all(),'stratum imbalance')
    require(np.array_equal(mask,out[0]) and not (out[:,~movable]!=mask[~movable]).any(),'frozen rows')
    return out,movable,groups


def location(events,t):
    """Row index at a scalar or array of exact integer lattice shifts."""
    return np.searchsorted(events,t,'left')+np.searchsorted(events,t,'right')


def aggregate(curves):
    points=np.unique(np.concatenate([p for p,_ in curves]))
    z=np.zeros((len(points)*2+1,len(NAMES)))
    after=z[2::2]
    at=z[1::2]
    for p,v in curves:
        require(v.shape==(len(p)*2+1,len(NAMES)) and (np.diff(p)>0).all(),'event contract')
        j=np.searchsorted(points,p)
        z[0]+=v[0]
        at[j]+=v[1::2]-v[:-1:2]
        after[j]+=v[2::2]-v[:-1:2]
    if len(points):
        after[:]=np.cumsum(after,axis=0)+z[0]
        at+=z[:-1:2]
    z[:,:2]/=len(curves)
    require(np.isfinite(z).all() and (z[:,2:]==np.rint(z[:,2:])).all(),'macro curve')
    return points,z


def summary(v):
    z=v.sum(0)
    z[...,:2]/=len(v)
    return z


def measure(x):
    return {k:(float(t) if i<2 else int(t)) for i,(k,t) in enumerate(zip(NAMES,x,strict=True))}


def original_refs(ds):
    old={r['arm']:r for r in csv_rows(HERE.parents[1]/'results/quality.csv') if r['dataset']==ds}
    p3=next(v for v in csv_rows(HERE.parent/'severity/results/comparison.csv')
            if v['dataset']==ds and v['arm']==REFERENCE[1])
    old[p3['arm']]=p3
    return {k:np.array([float(old[k][u]) for u in NAMES]) for k in REFERENCE}


def strict(z,ref):
    return (z[:,2]>ref[2]) & (z[:,3]<=ref[3]) & (z[:,1]>=ref[1]-TOL)


def runs(steps):
    """Maximal consecutive runs of point and open-interval states."""
    mask=np.asarray(steps,bool)
    bounds=np.diff(np.r_[False,mask,False].astype(np.int8))
    return list(zip(np.flatnonzero(bounds==1),np.flatnonzero(bounds==-1)-1,strict=True))


def direct(x,mask,labels,c,cm,t2,independent=True):
    # t2 is twice the offset to keep open half-step witnesses exact.
    values=2*x+mask*int(t2)
    cal=2*c+cm*int(t2)
    require(np.max(np.abs(values))<1<<53,'score out of exact rank range')
    flags=values>np.sort(cal)[len(cal)-len(cal)//20-1]
    pos=labels>0
    if independent:
        ap=average_precision_score(pos,values)
        au=roc_auc_score(pos,values)
    else:
        _,j=np.unique(-values,return_inverse=True)
        n=np.bincount(j)
        p=np.bincount(j[pos],minlength=len(n))
        P=p.cumsum()
        ap=(p*P/n.cumsum()).sum()/p.sum()
        au=((n-p)*(P-.5*p)).sum()/p.sum()/(n-p).sum()
    return np.array([ap,au,flags[labels==1].sum(),flags[~pos].sum(),flags[pos].sum()])


def verify_curve(y,h,s,hc,c,curve,sites,seed):
    p,v=curve
    for d in sites:
        np.testing.assert_allclose(direct(s,h,y,c,hc,2*int(d)),v[location(p,d)],atol=TOL,rtol=0.)
    witnesses=[(0,0)] if not len(p) else [(0,2*int(p[0])-1),(len(v)-1,2*int(p[-1])+1)]
    if len(p):
        for i in np.unique([0,len(p)-1,seed%len(p)]):
            witnesses.append((2*i+1,2*int(p[i])))
            if i+1<len(p):
                witnesses.append((2*i+2,int(p[i])+int(p[i+1])))
    for row,t in witnesses:
        np.testing.assert_allclose(direct(s,h,y,c,hc,t,False),v[row],atol=TOL,rtol=0.)
    return len(witnesses)+len(sites)


def records(ds,stamp):
    root=run_dir(parents(ds)[0])
    r=load(root/'accepted.json')
    require(r['configuration']==hashfile(root/'config.json') and r['scope']['stamp']==stamp['endpoint'],
            'P18b protocol')
    def signed(file):
        path=root/file
        require(hashfile(path)==r['files'][file]['sha256'],'P18b table mismatch')
        return path
    refs={(a['category'],a['signal'],a['kind'],a['high']):np.array([float(a[k]) for k in NAMES[:2]])
          for a in csv_rows(signed('quality.csv'))}
    phases=[]
    for ph in ('cal','test'):
        q,x,_=ep.prior.data(ph,ds,stamp['risk'])
        groups=Counter(v['group_id'] for v in q)
        risk=ep.MAP.fields(ph,ds,ep.MAP.check())[:,ep.prior.INDEX]
        raw=lattice(x[:,ep.p.HOST])
        labels=np.array([0 if not v['gold'] else 1 if v.get('micro') else 2 for v in q],np.int8)
        require(raw.shape==(len(q),20) and risk.shape==(len(q),4) and np.isfinite(risk).all() and
                (ph!='cal' or not labels.any()),'matched product shape')
        phases.append(SimpleNamespace(values=raw,labels=labels,cat=np.array([v['category'] for v in q]),
            flag=risk>=ep.T,q=q,unique=np.array([groups[v['group_id']]==1 for v in q]),
            groups=set(groups)))
    c,t=phases
    require(not c.groups&t.groups and set(c.cat)==set(t.cat),'phase overlap or missing product')
    normal,_=ep.prior.cohort(ds,'cal')
    for cat in sorted(set(t.cat)):
        it=t.cat==cat
        ic=c.cat==cat
        n=ep.prior.normal_response(ds,cat)
        require(len(n)==len(normal[cat]) and not (c.groups|t.groups)&{v['group_id'] for v in normal[cat]},
                'normal overlap')
        old=np.load(signed('masks-'+cat+'.npy'),mmap_mode='r',allow_pickle=False)
        require(old.shape==(len(SIGNAL),2,B,it.sum()) and np.array_equal(t.flag[it],old[:,1,0].T),
                'P18b assignment')
        yield cat,SimpleNamespace(raw=t.values[it],cal=c.values[ic],labels=t.labels[it],
               valid=t.unique[it],risk=t.flag[it],crisk=c.flag[ic],d=offsets(n),mu=n.mean(0),
               q=[v for v in t.q if v['category']==cat],refs=refs)


def matched_draws(item,signal,seed):
    labels=item.labels
    high=item.risk[:,signal]
    baseline=item.raw[:,ARMS.index('AP192')]
    masks,valid,groups=assign(labels,baseline,item.valid,high,seed)
    aligned=item.raw-item.d
    scores=np.column_stack((aligned,aligned+item.d[HIGH]))
    require(np.abs(scores).max()<1<<53,'loss of integer precision')
    est=ep.evaluate(labels>0,item.raw[:,LOW].astype(float),scores.astype(float),masks)
    est=est.reshape(B,len(GROUPS),len(ARMS),2)
    active=masks[1:]!=high
    return masks,groups,est,dict(n=len(labels),positive=int((labels>0).sum()),
        high=int(high.sum()),positive_high=int(high[labels>0].sum()),n_cal=len(item.cal),
        cal_high=int(item.crisk[:,signal].sum()),free=int(valid.sum()),
        free_pos=int(valid[labels>0].sum()),repeated=int((~item.valid).sum()),
        moved=float(active.sum(1).mean()),moved_pos=float(active[:,labels>0].sum(1).mean()))


def centers(item):
    return np.stack([item.d,np.zeros_like(item.d),*(np.full_like(item.d,item.d[j]) for j in
                    (HIGH,ARMS.index('B1'),ARMS.index('ST')))])


def product_result(ds,cat,s,item,seed,charts,tables,folder,files,verify):
    signal=SIGNAL[s]
    y=item.labels
    h=item.risk[:,s]
    hc=item.crisk[:,s]
    codes=centers(item)
    masks,groups,est,support=matched_draws(item,s,(DS.index(ds),seed,s))
    record=dict(dataset=ds,category=cat,signal=signal)
    name=f'{cat}-{signal}'
    ep.array_save(folder,files,'mask-'+name,masks,verify)
    ep.array_save(folder,files,'rank-'+name,est,verify)
    if not s:
        ep.array_save(folder,files,'labels-'+cat,np.column_stack([y,item.valid,groups]),verify)
    parent=ep.outcomes(item.raw/UNIT,item.mu)
    result=np.empty((len(TYPES),len(ARMS),len(NAMES)))
    ties=np.zeros(2)
    differences=np.zeros((2,len(ARMS)))
    audits=0
    counts=0
    for j,a in enumerate(ARMS):
        base=item.raw[:,LOW]
        x=np.where(h,item.raw[:,j]-item.d[j],base)
        c=np.where(hc,item.cal[:,j]-item.d[j],item.cal[:,LOW])
        p,v=curve=sweep(y,h,x,hc,c)
        audits+=verify_curve(y,h,x,hc,c,curve,np.unique(codes[:,j]),(seed+1)*109+37*s+17*j)
        counts+=len(p)
        charts[j].append(curve)
        result[:,j]=v[location(p,codes[:,j])]
        for i,t in enumerate(TYPES):
            score=x+h*codes[i,j]
            norm=c+hc*codes[i,j]
            cutoff=np.sort(norm)[len(c)-len(c)//20-1]
            cell=ep.decompose(y>0,h,score)
            require(abs(cell['auc']-result[i,j,1])<TOL,'AUROC partition')
            discrepancy=0.
            if i in (0,2):
                kind=(0 if i==0 else 1)
                previous=np.where(h,parent[kind][1][:,j],parent[kind][0])
                ref=item.refs[cat,signal,t,a]
                drift=np.array([average_precision_score(y>0,previous),roc_auc_score(y>0,previous)])-ref
                require(np.max(np.abs(drift))<TOL,'P18b reproduction')
                discrepancy=np.max(np.abs(result[i,j,:2]-ref))
                differences[kind,j]=discrepancy
                if i==0:
                    require(discrepancy<TOL,'P18b actual answer')
                elif discrepancy>=TOL:
                    ties[1]+=1
            tables['centers'].append(dict(**record,high_arm=a,kind=t,gap=codes[i,j]/UNIT,
                added=(codes[i,j]-item.d[j])/UNIT,cut=cutoff/UNIT,
                **measure(result[i,j]),max_rank_drift=discrepancy))
            tables['cells'].append(dict(**record,high_arm=a,kind=t,**cell))
    np.testing.assert_allclose(result[1:3,:,:2],est[0],rtol=0.,atol=TOL)
    tables['support'].append(dict(**record,order=keyset(item.q),**support,events=counts,audits=audits,
        actual_drift=float(differences[0].max()),aligned_drift=float(differences[1].max()),
        aligned_different=int(ties[1])))
    return est,result


def inference(ds,cat,draws,tables):
    # [signal, draw, offset, endpoint, metric], fixed common offset for both sides.
    diff=draws-draws[:,:,:,LOW:LOW+1]
    keep=[i for i in range(len(ARMS)) if i!=LOW]
    require(diff.shape==(len(SIGNAL),B,2,len(ARMS),2),'matched draws')
    for m,metric in enumerate(NAMES[:2]):
        block=diff[...,m]
        center=block.mean(1,keepdims=True)
        distance=np.abs(block-center)
        distribution=distance.max(axis=(0,2,3))
        family=len(keep)*len(GROUPS)*len(SIGNAL)
        for s,g,a in product(range(len(SIGNAL)),range(len(GROUPS)),keep):
            v=block[s,:,g,a]
            observed=v[0]
            d=distance[s,0,g,a]
            empirical=np.count_nonzero(distance[s,:,g,a]>=d-TOL)
            joint=np.count_nonzero(distribution>=d-TOL)
            require(1<=empirical<=joint<=B,'reassignment count')
            tables['residual'].append(dict(dataset=ds,category=cat,signal=SIGNAL[s],high_arm=ARMS[a],
                kind=GROUPS[g],metric=metric,point=observed,random=v[1:].mean(),excess=observed-v[1:].mean(),
                centered=d,family=family,trials=B,empirical=empirical,joint=joint,joint_fraction=joint/B))


def intersect(one,two):
    p=np.union1d(one[0],two[0])
    def lookup(curve):
        u,v=curve
        ix=np.empty(2*len(p)+1,np.int64)
        ix[0]=0
        ix[1::2]=location(u,p)
        ix[2::2]=2*np.searchsorted(u,p,'right')
        return v[ix]
    return p,lookup(one),lookup(two)


def row_at(events,values):
    """Summarize every interval and isolated point where the condition is true."""
    streaks=runs(values)
    unbounded=sum(i==0 or j==len(values)-1 for i,j in streaks)
    singles=sum(i==j and i%2==1 for i,j in streaks)
    lengths=[(int(events[j//2])-int(events[(i-1)//2]))/UNIT
             for i,j in streaks if i>0 and j<len(values)-1]
    return dict(segments=len(streaks),open_segments=len(streaks)-singles,points=singles,
                unbounded=unbounded,widest_bounded=max(lengths,default=0.))



def joint_curves(ds,s,curves,refs,tables,folder,files,verify):
    signal=SIGNAL[s]
    combined=[aggregate(v) for v in curves]
    for j,(u,v) in enumerate(combined):
        header=dict(dataset=ds,signal=signal,high_arm=ARMS[j])
        for name,arr in [('event',u),('curve',v)]:
            ep.array_save(folder,files,f'{name}-{signal}-{j:02}',arr,verify)
        require(v.shape==(2*len(u)+1,5),'complete offsets')
        for t in GRID:
            tables['grid'].append(dict(**header,t=t,**measure(v[location(u,int(t*UNIT))])))
        for k,m in enumerate(NAMES):
            best=(v[:,k].min() if m=='fp' else v[:,k].max())
            mask=np.abs(v[:,k]-best)<=TOL
            tables['envelope'].append(dict(**header,metric=m,events=len(u),
                first=u[0]/UNIT if len(u) else '',last=u[-1]/UNIT if len(u) else '',
                left=v[0,k],right=v[-1,k],low=v[:,k].min(),high=v[:,k].max(),best=best,
                **row_at(u,mask)))
        for name,ref in refs.items():
            for key,passed in [('strict',strict(v,ref)),('ap',v[:,0]>ref[0]+TOL)]:
                tables['limits'].append(dict(**header,reference=name,criterion=key,
                                             **row_at(u,passed)))
        p,y,z=intersect((u,v),combined[LOW])
        for rule in ('strict','ap','auroc'):
            if rule=='strict':
                win=(y[:,2]>z[:,2])&(y[:,3]<=z[:,3])&(y[:,1]>=z[:,1]-TOL)
            else:
                k=NAMES.index(rule)
                win=y[:,k]>z[:,k]+TOL
            tables['limits'].append(dict(**header,reference='same_gap_SETS_VLM',criterion=rule,
                                         **row_at(p,win)))
        for k,m in enumerate(NAMES):
            delta=y[:,k]-z[:,k]
            tables['advantage'].append(dict(**header,metric=m,low=delta.min(),high=delta.max(),
                left=delta[0],right=delta[-1],zero=delta[location(p,0)],
                positive=(delta>TOL).sum(),negative=(delta<-TOL).sum(),n=len(delta)))
        if j==LOW:
            np.testing.assert_allclose(y,z,atol=0,rtol=0)


def dataset(ds,ctrl,verify):
    start=time.time()
    cpu=time.process_time()
    label=TAG+ds
    definition=ctrl['definition']
    sources=parents(ds)
    scope=dict(stamp=ctrl['stamp'],dataset=ds,inputs={k:definition['inputs'][k] for k in sources})
    ids=[run_dir(k).name for k in sources]
    folder=run_dir(label) if verify else allocate(label,ids,**scope)
    cfg=load(folder/'config.json')
    require(cfg['run']==folder.name and cfg['parents']==ids and cfg['plan']==PLAN and
            cfg['scope']==scope and cfg['authorization']==AUTH and cfg['created']>=ctrl['sealed'],
            'offset run')
    files={}
    out=defaultdict(list)
    base=original_refs(ds)
    inputs=dict(records(ds,definition))
    require(len(inputs)=={'VisA':12,'MVTec':15,'KSDD2':1}[ds],'product coverage')
    macro=[]
    for s,signal in enumerate(SIGNAL):
        charts=[[] for _ in ARMS]
        averages=[]
        estimates=[]
        for seed,(cat,item) in enumerate(inputs.items()):
            est,vals=product_result(ds,cat,s,item,seed,charts,out,folder,files,verify)
            averages.append(vals)
            estimates.append(est)
        v=summary(np.stack(averages))
        for k,t in enumerate(TYPES):
            for j,a in enumerate(ARMS):
                out['quality'].append(dict(dataset=ds,signal=signal,high_arm=a,kind=t,**measure(v[k,j])))
        joint_curves(ds,s,charts,base,out,folder,files,verify)
        macro.append(np.mean(estimates,axis=0))
        print('processed',ds,signal,len(inputs),'products',len(files),'arrays',
              round(time.time()-start,3),'s',flush=True)
    macro=np.stack(macro)
    ep.array_save(folder,files,'rank-ALL',macro,verify)
    inference(ds,'ALL',macro,out)
    for cat in inputs:
        detail=np.stack([np.load(folder/f'rank-{cat}-{signal}.npy',allow_pickle=False) for signal in SIGNAL])
        inference(ds,cat,detail,out)
    require(len(out['quality'])==400 and len(out['limits'])==720 and
            len(out['centers'])==len(out['cells'])==400*len(inputs) and
            len(out['residual'])==(len(inputs)+1)*304,'offset table counts')
    for name,rows in out.items():
        files[name+'.csv']=checked_csv(folder/(name+'.csv'),rows,verify)
    target=folder/'accepted.json'
    agreed=dict(stamp=ctrl['stamp'],scope=scope,run=folder.name,config=hashfile(folder/'config.json'),files=files)
    require(all(hashfile(run_dir(k)/'accepted.json')==v for k,v in scope['inputs'].items()) and
            ctrl==check(),'sources changed')
    if not verify and not target.exists():
        put(target,dict(**agreed,started=start,elapsed=time.time()-start,cpu=time.process_time()-cpu,
                        sealed=time.time()),pretty=True)
    rec=load(target)
    require(all(rec[k]==v for k,v in agreed.items()),'offset receipt')
    print('verified',ds,folder.name,'seconds',round(time.time()-start,2),flush=True)


def publish(verify):
    ctrl=check()
    joint=defaultdict(list)
    for ds in DS:
        folder=run_dir(TAG+ds)
        rec=load(folder/'accepted.json')
        require(rec['stamp']==ctrl['stamp'] and rec['run']==folder.name and
                hashfile(folder/'config.json')==rec['config'] and rec['scope']['dataset']==ds,
                'wrong offset receipt')
        for k,v in rec['files'].items():
            path=folder/k
            require(hashfile(path)==v['sha256'],'corrupted offset evidence')
            if path.suffix=='.csv':
                records=csv_rows(path)
                require(len(records)==v['rows'] and all(r['dataset']==ds for r in records),
                        'wrong offset scope')
                if path.stem in ('centers','cells'):
                    records=[r for r in records if r['high_arm'] in ('ST','B1','SETS_VLM','ADORE_SINGLE')]
                elif path.stem=='residual':
                    records=[r for r in records if r['category']=='ALL' or r['high_arm'] in ('ST','B1')]
                joint[path.stem].extend(records)
        joint['receipts'].append(dict(dataset=ds,stamp=ctrl['stamp'],run=folder.name,files=len(rec['files']),
            accepted=hashfile(folder/'accepted.json'),elapsed=rec['elapsed'],cpu=rec['cpu']))
    for k,rows in joint.items():
        print(k,checked_csv(OUT/(k+'.csv'),rows,verify),flush=True)


def seal():
    require(not LOCK.exists() and not any((R/'control'/(TAG+ds+'-id')).exists() for ds in DS),
            'already started')
    spec=definition()
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_offset_sweep','test_common_shift'])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and not result.skipped and result.testsRun>=11 and
            definition()==spec,'common shift tests')
    put(LOCK,dict(definition=spec,stamp=digest(spec),sealed=time.time(),tests=result.testsRun),pretty=True)
    print('sealed offset analysis',check()['stamp'],flush=True)


if __name__=='__main__':
    ep.install()
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('seal','publish',*DS))
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    if args.mode=='seal':
        seal()
    elif args.mode=='publish':
        publish(args.verify)
    else:
        dataset(args.mode,check(),args.verify)

