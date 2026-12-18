"""P14. Seal shuffled assignments before reading language scores in each partition."""
import argparse
import time
import unittest
import numpy as np

from common6 import digest, hashfile, load, put, require, run_dir
from verification.archived import install
import reassign as p
from authority import AUTH, allocate
from reassign import (ARMS, DIR, DS, KINDS, MODES, N, OUT, REPEATS, ROOT, SUB, SUBSET, cohort, fixed,
                      keyset, stable_array, tag)
from analysis6 import checked_csv
from statistics6 import calibrate, read_calibration, write_calibration
from development import collection

SPLITS=tuple((a,d) for a in ('cal','test') for d in DS)
LOCK=ROOT/'protocol.json'
FILES=('PLAN.md','run_check.py','test_reassign.py','reassign.py','assess_reassign.py',
       '../transmission/thresholds.py','../draw_run.py','../route_statistics.py',
       '../cross_audit.py','../conditional/resample.py','../adaptive/policy_run.py',
       '../adaptive/normal_support.py','../authority.py','../../mechanism6.py')
EXTRAS=('changed','gate_changed','changed_micro','delta_abs','risk_abs','area','all_cells',
        'rescued','lost','gain_area_up','loss_area_down','alarms_changed')
RESULT=(*p.metric.NAMES,*EXTRAS)
A=len(p.ALL)
B=A+len(p.CONTROL)


def spec():
    studies=(('dev','KSDD2'),*SPLITS)
    return dict(sources={f:hashfile(DIR/f) for f in FILES},authorization=AUTH,
                inputs={k:hashfile(run_dir(k)/'accepted.json') for ph,d in studies for k in p.dependencies(ph,d)},
                keys={tag(ph,d):keyset(cohort(d,ph)[1]) for ph,d in studies},arms=list(ARMS),
                design=p.result_names(),permutations=REPEATS,bootstrap=SUBSET,measures=list(RESULT),
                modes=list(MODES),kinds=list(KINDS),seed=42,reps=2000,
                development=hashfile(OUT/'development.csv'),inventory=hashfile(OUT/'inventory.csv'))


def check():
    f=load(LOCK)
    require(digest(f['spec'])==f['stamp'] and f['spec']['study']==spec(),'unverified reassignment')
    return f['stamp']


def design(phase,ds,cat,q,idx,folder=None,verify=False):
    rows=[]
    ix,keep=p.region(q,cat)
    all_choices=np.empty((len(SUB),REPEATS+1,len(ix)),np.uint8)
    for h,(r,i,j,mu,choice,codes,allowed,seed) in enumerate(p.layouts(phase,ds,cat,q,*idx)):
        require(SUB[h]==(i,j) and np.array_equal(ix,r) and np.array_equal(keep,allowed),'label access')
        all_choices[h]=choice
        fixed=0
        for k in np.unique(codes[allowed]):
            group=(codes==k)&allowed
            if np.unique(choice[0,group]).size<2:
                fixed+=int(group.sum())
        rows.append(dict(dataset=ds,phase=phase,category=cat,arm=p.PATHS[i],mode=MODES[j],n=len(ix),
                groups_pinned=int((~allowed).sum()),cells=len(np.unique(codes[allowed])),
                fixed_eligible=fixed,movable=int(allowed.sum())-fixed,seed=seed,
                route_digest=digest([int(v) for v in choice[0]])))
    if folder:
        sha=stable_array(folder/('route-'+cat+'.npy'),all_choices,verify)
        return rows,sha
    return all_choices


def subset(target,ix,h,outputs):
    i,j=SUB[h]
    if not j:
        for k in range(3):
            target[ix,A+3*i+k]=outputs[k][0]
    else:
        for k in range(3):
            require(np.array_equal(target[ix,A+3*i+k],outputs[k][0]),'reference drift across strata')
    base=B+h*len(p.OFFSET)
    for k,y in enumerate(outputs):
        target[ix,base+k*SUBSET:base+(k+1)*SUBSET]=y[1:SUBSET+1].T


def preview(verify):
    phase,ds='dev','KSDD2'
    q=cohort(ds,phase)[1]
    idx=p.read(phase,ds,q)
    routed=design(phase,ds,'surface',q,idx)
    x=p.old_scores(phase,ds,q,idx[0])
    mu=p.normal_response(ds,'surface').mean(0)
    block=np.full((len(q),len(ARMS)),np.nan)
    block[:,:A]=x
    for h,chosen in enumerate(routed):
        subset(block,np.arange(len(q)),h,p.responses(x,chosen[:SUBSET+1],mu))
    require(np.isfinite(block).all(),'incomplete preview')
    print(checked_csv(OUT/'development.csv',list(collection(q,block,ARMS)),verify))
    checked_csv(OUT/'inventory.csv',p.result_names(),verify)


def seal(parent):
    before=spec()
    preview(True)
    suite=unittest.defaultTestLoader.loadTestsFromName('test_reassign')
    tests=unittest.TextTestRunner(verbosity=2).run(suite)
    require(not LOCK.exists() and tests.wasSuccessful() and not tests.skipped and tests.testsRun>=10
            and before==spec(),'failed preflight')
    payload=dict(parent=parent,study=before,tests=tests.testsRun)
    put(LOCK,dict(spec=payload,stamp=digest(payload),sealed=time.time()))
    print('sealed',check(),flush=True)


def mask_tables(ds,q,ix):
    from mechanism6 import fraction_tables,order_tables
    from cache_maps import open_column,ORDERS
    orders=open_column(ds,'test','order')
    cols=[ORDERS.index(v) for v in p.FORMULA]
    fractions=np.zeros((len(ix),len(cols)))
    full=np.zeros(fractions.shape,bool)
    for j,i in enumerate(ix):
        if q[i].get('micro'):
            ranks=order_tables(orders[i].astype(np.int64),ORDERS.index('AP192'))[0]
            f,_,c=fraction_tables(ranks,*q[i]['target'])
            fractions[j],full[j]=f[cols,-1],c[cols,-1]
    return fractions,full


def measure(scores,cuts,labels,routes,mu,z,geometry):
    """Evaluate all permutations. New selection minus the native rule for alarm changes."""
    base=p.metric.metrics(scores,cuts,labels)
    micro=labels==1
    changed=routes!=routes[:1]
    # Endpoint substitution, conditional change, and distance from the native risk label.
    area,full=geometry
    ids=np.arange(len(labels))[None,:]
    covered=area[ids,routes]
    kept=full[ids,routes]
    flags=scores>cuts[:,None]
    new=flags&~flags[:1]&micro
    lost=~flags&flags[:1]&micro
    # Among changed selections, track how often the donor crosses z=2 and how far it moves.
    donor_gate,donor_risk=z
    extra=(changed.sum(1),donor_gate,changed[:,micro].sum(1),np.abs(mu[routes]-mu[routes[:1]]).sum(1),
           donor_risk,covered.sum(1),kept.sum(1),new.sum(1),lost.sum(1),
           (new&(covered>covered[:1]+1.e-10)).sum(1),(lost&(covered<covered[:1]-1.e-10)).sum(1),
           (flags!=flags[:1]).sum(1))
    require(np.array_equal(base[:,0]-base[0,0],extra[7]-extra[8]),'transfers')
    return np.column_stack((base,*extra))


def donor(choice,codes,eligible,seed,z,observed):
    # Replay the index permutation including repeated endpoint IDs, preserving the streams.
    rng=np.random.default_rng(seed)
    indices=np.broadcast_to(np.arange(len(z)),observed.shape).copy()
    for k in np.unique(codes[eligible]):
        pos=np.flatnonzero((codes==k)&eligible)
        if len(pos)>1:
            indices[1:,pos]=rng.permuted(indices[1:,pos],axis=1)
    require(np.array_equal(choice[indices],observed),'wrong donor replay')
    same=choice[indices]!=choice[None,:]
    return (same&((z[indices]>=2.)!=(z[None,:]>=2.))).sum(1), (np.abs(z[indices]-z[None,:])*same).sum(1)


def from_file(src,key,info):
    path=src/(key+'.npy')
    require(hashfile(path)==info[key],'unexpected file '+key)
    return np.load(path,allow_pickle=False,mmap_mode='r')


def run(phase,ds,stamp,verify):
    start=time.time()
    at=tag(phase,ds)
    deps=p.dependencies(phase,ds)
    test=phase=='test'
    if test:
        deps=(*deps,tag('cal',ds))
        cal=run_dir(deps[-1])
        prior=load(cal/'accepted.json')
        require(prior['stamp']==stamp and prior['phase']=='cal' and prior['dataset']==ds
                and hashfile(cal/'cuts.json')==prior['cuts'],'unverified calibration')
    parents={k:hashfile(run_dir(k)/'accepted.json') for k in deps}
    folder=run_dir(at) if verify else allocate(at,[run_dir(k).name for k in deps],experiment=stamp,
                   phase=phase,dataset=ds,parents_sha=parents,seal=hashfile(LOCK))
    cfg=load(folder/'config.json')
    require(cfg['scope']==dict(experiment=stamp,phase=phase,dataset=ds,parents_sha=parents,
            seal=hashfile(LOCK)) and cfg['created']>=load(LOCK)['sealed']
            and (not test or cfg['created']>=prior['sealed']),'split chronology')
    refs,q=cohort(ds,phase)
    idx=p.read(phase,ds,q)
    require(keyset(q)==load(LOCK)['spec']['study']['keys'][at],'query drift')
    routes={}
    strata=[]
    for cat in sorted(refs):
        details,receipt=design(phase,ds,cat,q,idx,folder,verify)
        strata.extend(details)
        routes['route-'+cat]=receipt
    strata_sha=checked_csv(folder/'strata.csv',strata,verify)
    locked=fixed(folder/'routing.json',dict(order=keyset(q),stamp=stamp,routes=routes,
               strata=strata_sha,run=folder.name),verify)
    require(locked['sealed']>=cfg['created'],'choice chronology')
    x=p.old_scores(phase,ds,q,idx[0])
    block=np.full((len(q),len(ARMS)),np.nan)
    block[:,:A]=x
    certificates={}
    radius=(len(SUB),len(KINDS),REPEATS+1)
    for cat in sorted(refs):
        ix,eligible=p.region(q,cat)
        mu=p.normal_response(ds,cat).mean(0)
        picks=from_file(folder,'route-'+cat,routes)
        cuts=np.empty(radius)
        if test:
            cuts=from_file(cal,'cuts-'+cat,prior['certificates'])
            scores=np.empty((*radius,len(RESULT)))
            labels=np.array([0 if not q[i]['gold'] else 1 if q[i].get('micro') else 2 for i in ix])
            geom=mask_tables(ds,q,ix)
        else:
            require(all(not q[i]['gold'] for i in ix),'calibration set')
        for h,layout in enumerate(p.layouts(phase,ds,cat,q,*idx)):
            jj,i,j,means,choice,codes,allowed,seed=layout
            require(np.array_equal(jj,ix) and np.array_equal(means,mu) and np.array_equal(choice,picks[h])
                    and np.array_equal(eligible,allowed),'locked layout')
            answers=p.responses(x[ix],picks[h],mu)
            subset(block,ix,h,answers)
            if test:
                z=donor(choice[0],codes,eligible,seed,idx[1][ix],choice)
            for k,raw in enumerate(answers):
                if not test:
                    rank=(95*len(ix)+99)//100-1
                    cuts[h,k]=np.partition(raw,rank,axis=1)[:,rank]
                else:
                    scores[h,k]=measure(raw,cuts[h,k],labels,choice,mu,z,geom)
        if test:
            key='measures-'+cat
            certificates[key]=stable_array(folder/(key+'.npy'),scores,verify)
        else:
            key='cuts-'+cat
            certificates[key]=stable_array(folder/(key+'.npy'),cuts,verify)
        print(phase,ds,cat,len(ix),time.time()-start,flush=True)
    require(np.isfinite(block).all(),'incomplete matrix')
    raw=stable_array(folder/'scores.npy',block,verify)
    if test:
        cutpath=cal/'cuts.json'
    else:
        frozen=calibrate(ds,q,block,arm_ids=ARMS)
        for cat in sorted(refs):
            full=from_file(folder,'cuts-'+cat,certificates)
            for h,(i,j) in enumerate(SUB):
                for k in range(4):
                    require(frozen.cuts[cat][ARMS[A+i*3+(k%3)]]==full[h,k,0],'original threshold')
                    j0=B+h*len(p.OFFSET)+k*SUBSET
                    require(np.array_equal([frozen.cuts[cat][a] for a in ARMS[j0:j0+SUBSET]],
                                           full[h,k,1:SUBSET+1]),'permuted cutoff')
        for i,(s,v,_) in enumerate(p.RECORDS):
            original=read_calibration(run_dir(p.source(s,phase,ds))/'cuts.json')
            require(all(frozen.cuts[c][ARMS[A+i*3]]==original.cuts[c][v] for c in refs),
                    'parent rule cutoff')
        cutpath=folder/'cuts.json'
        if not cutpath.exists() and not verify:
            write_calibration(cutpath,frozen)
            cutpath.chmod(0o400)
        require(read_calibration(cutpath)==frozen and not cutpath.stat().st_mode&0o222,'official cutoff')
    require(check()==stamp,'source drift')
    fixed(folder/'accepted.json',dict(stamp=stamp,phase=phase,dataset=ds,run=folder.name,
          order=keyset(q),certificates=certificates,parents=parents,cuts=hashfile(cutpath),scores=raw,
          routes=hashfile(folder/'routing.json'),measures=list(RESULT),arms=list(ARMS)),verify)
    print('accepted',at,folder.name,time.time()-start,time.process_time(),flush=True)


def data(phase,ds,stamp):
    q=cohort(ds,phase)[1]
    folder=run_dir(tag(phase,ds))
    r=load(folder/'accepted.json')
    require(r['order']==keyset(q) and r['stamp']==stamp and r['run']==folder.name and
            r['phase']==phase and r['dataset']==ds and tuple(r['arms'])==ARMS
            and all(hashfile(run_dir(k)/'accepted.json')==v for k,v in r['parents'].items())
            and hashfile(folder/'routing.json')==r['routes'],'wrong receipt')
    return q,from_file(folder,'scores',r),r


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('preview','seal','cal','test'))
    a.add_argument('ds',nargs='?',choices=DS)
    a.add_argument('--verify',action='store_true')
    args=a.parse_args()
    base=install()
    if args.action=='preview':
        preview(args.verify)
    elif args.action=='seal':
        seal(base)
    else:
        require(args.ds in DS,'choose a dataset')
        run(args.action,args.ds,check(),args.verify)
