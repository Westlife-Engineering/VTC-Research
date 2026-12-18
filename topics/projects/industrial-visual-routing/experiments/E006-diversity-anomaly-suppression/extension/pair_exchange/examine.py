"""Measure the V–S exchange relative to exactly the same S receivers and other allowed donors."""
from collections import defaultdict
from pathlib import Path
from itertools import product
import argparse
import os
import sys
import time
import unittest
import numpy as np
from common6 import DS,R,cohort,load,put,hashfile,require,run_dir,digest,keyset
from analysis6 import keyed,checked_csv
from statistics6 import read_calibration
from verification.archived import install
import swap

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
ROOT=R/'extension/pair_exchange'
LOCK=ROOT/'protocol.json'
sys.path.insert(0,str(DIR.parent/'reassignment'))
import assess_reassign as prev
from assess_reassign import p,rs
from authority import allocate,AUTH

NAME='specific-exchange-'
FOCUS=(1,2,4,8,16,24,32,39)
REPS=511
KEEP=8
Q=9
EPS=1.e-10
KINDS=p.KINDS
FILES=('PLAN.md','swap.py','test_swap.py','examine.py','rank_boot.py','../authority.py',
       '../reassignment/run_check.py','../reassignment/reassign.py','../route_statistics.py',
       '../../stats_bootstrap6.py','../transmission/thresholds.py')
BINDINGS=('sender','receiver','others')
INPUTS=tuple((s,d) for d in DS for s in ('cal','test'))


def parents(ds):
    return (p.tag('cal',ds),p.tag('test',ds),prev.NAME+ds)


def ref(kind):
    return 'Q10_'+('actual' if kind=='restore' else kind)


def spec():
    return dict(files={v:hashfile(DIR/v) for v in FILES},auth=AUTH,
        prior=prev.study.check(),kinds=list(KINDS),where=Q,formula=list(p.FORMULA),
        measurements=list(swap.STAT),seed=42,repeats=REPS,keep=KEEP,doses=list(FOCUS),
        inputs={k:hashfile(run_dir(k)/'accepted.json') for d in DS for k in parents(d)},
        calibration={d:hashfile(run_dir(p.tag('cal',d))/'cuts.json') for d in DS})


def check():
    lock=load(LOCK)
    require(lock['spec']==spec() and digest(lock['spec'])==lock['stamp'],'study changed')
    return lock['stamp']


def seal():
    source=spec()
    require(p.FORMULA[swap.V]=='V' and p.FORMULA[swap.S]=='SETS_VLM'
            and p.RECORDS[Q]==('model','RM1025','MS0025'),'hypothesis')
    suite=unittest.defaultTestLoader.loadTestsFromName('test_swap')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    require(not LOCK.exists() and len(result.skipped)==0 and result.wasSuccessful()
            and result.testsRun>=8 and spec()==source,'tests')
    put(LOCK,dict(spec=source,stamp=digest(source),sealed=time.time(),tests=result.testsRun))
    print('sealed',check())


def group(name,ds,stamp,verify,dependencies):
    h={k:hashfile(run_dir(k)/'accepted.json') for k in dependencies}
    scope=dict(dataset=ds,stamp=stamp,inputs=h)
    folder=run_dir(name) if verify else allocate(name,[run_dir(k).name for k in dependencies],**scope)
    c=load(folder/'config.json')
    require(c['scope']==scope and c['created']>=load(LOCK)['sealed'] and
            all(c['created']>=load(run_dir(k)/'accepted.json')['sealed'] for k in dependencies),
            'unverified predecessors')
    return folder,scope


def block(ds,cat,mode,k):
    return dict(dataset=ds,category=cat,design=mode,k=k)


def design(ds,query,folders,stamp,verify):
    choice,_,signals=p.read('test',ds,query)
    old=choice[:,Q]
    risk=signals[:,Q]
    support=[]
    plans={}
    sizes=[]
    for cat in sorted({row['category'] for row in query}):
        ix,eligible=p.region(query,cat)
        donor,score=old[ix],risk[ix]
        mu=p.normal_response(ds,cat).mean(0)
        bins=p.rank(mu,4)
        v,s,x=swap.strata(donor,eligible,bins)
        possible=min(len(v),len(s)) if bins[swap.V]==bins[swap.S] else 0
        limit=min(possible,len(x))
        row=dict(dataset=ds,category=cat,images=len(ix),pinned=int((~eligible).sum()),
             vbin=bins[swap.V],sbin=bins[swap.S],nv=len(v),ns=len(s),nx=len(x),
             capacity=possible,common=limit)
        for label,j in zip(('v','s','x'),(v,s,x),strict=True):
            if len(j):
                for code,value in zip(('min','q10','median','q90','max'),np.quantile(score[j],[0,.1,.5,.9,1]),strict=True):
                    row[label+'_'+code]=float(value)
        support.append(row)
        if not possible:
            continue
        require(limit>0 and len(ix)<2**15,'no paired control')
        table=swap.match(v,x,score)
        for method in swap.SELECTION:
            high=possible if method=='random' else limit
            for k in range(1,high+1):
                key=f'{cat}-{method}-{k:02}'
                seed=int(digest([42,'P14d',ds,cat,method,k])[:16],16)
                idx=swap.sample(v,s,x,table,np.random.default_rng(seed),k,method,REPS)
                a,b,c=idx.transpose(1,0,2)
                require(np.all(eligible[a]) and np.all(eligible[c]) and
                         np.all(donor[a]==swap.V) and np.all(donor[c]==swap.S),'donors')
                record=dict(**block(ds,cat,method,k),paired=int(k<=limit),seed=seed,
                    mean_v=score[a].mean(),mean_s=score[c].mean(),
                    gap_vs=np.abs(score[a]-score[c]).mean(),sha256=digest(idx.tolist()))
                if k<=limit:
                    require(np.all(eligible[b]) and np.all(bins[donor[b]]==bins[swap.V])
                           and (donor[b]!=swap.V).all() and (donor[b]!=swap.S).all(),'controls')
                    delta=np.abs(score[a]-score[b])
                    record.update(mean_x=score[b].mean(),gap_xs=np.abs(score[b]-score[c]).mean(),
                        mismatch=delta.mean(),worst=delta.max(),within_025=float((delta<=.25).mean()),
                        within_1=float((delta<=1.).mean()))
                sizes.append(record)
                path=folders/(key+'.npy')
                plans[key]=(cat,method,k,p.stable_array(path,idx,verify))
    require(sum(r['capacity'] for r in support)==dict(VisA=2,MVTec=13,KSDD2=39)[ds] and
            sum(r['common'] for r in support)==dict(VisA=2,MVTec=13,KSDD2=32)[ds],'support changed')
    files={k:checked_csv(folders/(k+'.csv'),v,verify) for k,v in
           [('support',support),('match',sizes)]}
    orders={key:sha for key,(_,_,_,sha) in plans.items()}
    token=p.fixed(folders/'routing.json',dict(stamp=stamp,order=keyset(query),run=folders.name,
                  files=files,orders=orders,design=digest(plans),native=digest(old.tolist())),verify)
    return old,plans,token


def statistics(vals,b):
    diff=vals-b
    lo,hi=np.quantile(diff,[.025,.975])
    return dict(reference=np.mean(b),mean=vals.mean(),delta=diff.mean(),q025=lo,q975=hi,
            sd=diff.std(ddof=1),above=int((diff>EPS).sum()),tie=int((abs(diff)<=EPS).sum()),reps=len(vals))


def subname(method,k,target):
    return f'{method}_{k}_{target}'


def score(ds,stamp,verify):
    start=time.time()
    root,scope=group(NAME+ds,ds,stamp,verify,parents(ds))
    q=cohort(ds,'test')[1]
    old,plan,control=design(ds,q,root,stamp,verify)
    require(control['sealed']>=load(root/'config.json')['created'],'routing must precede scoring')
    prev_stamp=prev.study.check()
    qq,original,done=prev.study.data('test',ds,prev_stamp)
    require(keyset(qq)==keyset(q),'query')
    prior=keyed(rs.read(prev.NAME+ds,'by_product',prev_stamp),'category','arm')
    uncut=run_dir(p.tag('cal',ds))/'cuts.json'
    require(hashfile(uncut)==done['cuts'],'wrong cutoff')
    cal=read_calibration(uncut)
    lookup={}
    summary=defaultdict(list)
    raw_cert={}
    all_cert={}
    subset={}
    for key,(cat,method,k,sha) in plan.items():
        if cat not in lookup:
            ix,eligible=p.region(q,cat)
            y=np.asarray([0 if not q[i]['gold'] else 1 if q[i].get('micro') else 2 for i in ix])
            x=original[ix,:len(p.ALL)]
            native=old[ix]
            mu=p.normal_response(ds,cat).mean(0)
            cut=cal.cuts[cat][ref('actual')]
            records={}
            for kind,v in zip(KINDS,p.responses(x,native[None],mu),strict=True):
                require(np.array_equal(v[:, :],original[ix,p.ARMS.index(ref(kind))][None]),'original score')
                base,parts=swap.score(v,y)
                accepted=prior[cat,ref(kind)]
                require(np.max(np.abs(base[0]-[float(accepted[m]) for m in swap.STAT]))<EPS,'metric')
                records[kind]=(v[0],base[0],parts[0])
            lookup[cat]=(x,y,native,mu,cut,records)
        x,y,native,mu,cut,records=lookup[cat]
        idx=prev.study.from_file(root,key,control['orders'])
        targets=swap.TARGETS[:1] if (idx[:,1]==-1).all() else swap.TARGETS
        raw=np.empty((len(targets),len(swap.DIRECTIONS),len(KINDS),REPS,2))
        for ti,t in enumerate(targets):
            for j,way in enumerate(swap.DIRECTIONS):
                new=swap.exchange(native,idx,t,way)
                values=p.responses(x,np.vstack((native,new)),mu)
                keep=ds=='KSDD2' and way=='both' and k in FOCUS
                if keep:
                    label=subname(method,k,t)
                    subset[label]=np.asarray([v[1:KEEP+1] for v in values])
                for h,(kind,arr) in enumerate(zip(KINDS,values,strict=True)):
                    v,baseline,parts=records[kind]
                    require(np.array_equal(arr[0],v),'lost native score')
                    scores=arr[1:]
                    estim,contrib=swap.score(scores,y)
                    raw[ti,j,h]=estim
                    info=dict(**block(ds,cat,method,k),target=t,direction=way,kind=kind)
                    for col,m in enumerate(swap.STAT):
                        summary['curve'].append(dict(**info,metric=m,**statistics(estim[:,col],baseline[col])))
                        if ti:
                            summary['contrast'].append(dict(**block(ds,cat,method,k),direction=way,kind=kind,
                               metric=m,**statistics(raw[0,j,h,:,col],estim[:,col])))
                    if kind in ('actual','restore'):
                        aux=swap.probes(scores,v,contrib,parts,y,[idx[:,ti],idx[:,2]],cut)
                        for label,stats in zip(BINDINGS,aux.mean(0),strict=True):
                            summary['contribution'].append(dict(**info,part=label,
                                **dict(zip(('positives','normal','delta_auc','delta_ap','delta_fp'),stats,strict=True))))
                        require(np.allclose(aux[:,:,2:4].sum(1),estim-baseline,rtol=0,atol=EPS),'rank attribution')
        filename='metrics-'+key
        raw_cert[filename]=p.stable_array(root/(filename+'.npy'),raw,verify)
        print(ds,key,len(targets),time.time()-start,flush=True)
    if ds=='KSDD2':
        require(len(subset)==29,'bootstrap roster')
        all_cert['scores']=p.stable_array(root/'scores.npy',np.stack(list(subset.values())),verify)
    files={key:checked_csv(root/(key+'.csv'),table,verify) for key,table in summary.items()}
    require(stamp==check(),'changed during scoring')
    p.fixed(root/'accepted.json',dict(**scope,run=root.name,order=keyset(q),routing=hashfile(root/'routing.json'),
            files=files,metrics=raw_cert,bootstrap=list(subset),arrays=all_cert),verify)
    print('accepted',ds,len(plan),sum(len(t) for t in summary.values()),time.time()-start,time.process_time())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('seal','run'))
    parser.add_argument('ds',nargs='?',choices=DS)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    install()
    if args.action=='seal':
        seal()
    else:
        require(args.ds in DS,'which population')
        score(args.ds,check(),args.verify)
