"""P28d. Fixed change counts, nested doses, risk and answer matching."""
from argparse import ArgumentParser
import fcntl
import multiprocessing as mp
from pathlib import Path
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'tail_reassignment'))
from tx_pairs import assignments,STRATEGIES,DOSES,AUDIT_DOSES
import ta_interval as it
import ta_match as mt
from ta_interval import DS,REF,load,require,keyset,install,hashfile,read,cd,replay,p,TOL,TRAITS
from common6 import digest,sha

V,M,K=DS
PARENT=mt.FOLDER/'accepted.json'
SIGNED='0bc7e35f2be8bc8e7e163ddde5255f9ffe8299e603483407048fcfee46a0335d'
BASE=mt.FOLDER.parent.parent/'tail_exchange'
DEST=BASE/'paired'
OUT=HERE/'results/paired'
LABELS=('calibration','test','both')
PHASES=('cal','test')
RANK=('all','two','four','eight','sixteen','thirtytwo','sixtyfour','equal')
TESTS=('raw','full','over_G','over_W','raw_and_G','full_and_G')
FIELDS=('cal','test','cal_distance','test_distance')
FILES=('tx_run.py','tx_pairs.py','test_tx_pairs.py','test_tx_run.py','PLAN.md','../tail_reassignment/ta_interval.py',
       '../tail_reassignment/ta_match.py','../transmission/thresholds.py','../operations/control.py')
DRAWS=511
SEED=42
JOB=None


def input_data():
    original=load(PARENT)
    require(hashfile(PARENT)==SIGNED and original['protocol']==hashfile(mt.FOLDER/'protocol.json'),
           'signed P28c')
    info=load(mt.FOLDER/'protocol.json')
    require(all(hashfile(mt.HERE/file)==fp for file,fp in info['files'].items())and
            hashfile(it.DEST/'accepted.json')=='6f2978e3fe564a76d7947c2cf2eb39a5f93870b1ae6a22f2c63b53449140050c',
            'P28c receipts')
    design=load(it.DEST/'accepted.json')
    path=mt.OUT/'cases.csv'
    require(hashfile(path)==original['tables']['cases']['sha256'],'14 locations')
    cases=replay.csv_rows(path)
    require([v['case']for v in cases]==info['branches']and len(cases)==14 and
        cases[-1]['case']=='CQ01855','branch order')
    libraries={}
    proof={}
    for d in DS:
        root=it.DEST/d
        require(hashfile(root/'cohort.npz')==design['libraries'][d]['files']['cohort.npz'],'cohort')
        with np.load(root/'cohort.npz',allow_pickle=False)as f:
            cohort={k:f[k]for k in f.files}
        a,b=read(d,'cal'),read(d,'test')
        cal,test=a[0],b[0]
        for ph,rows in zip(PHASES,(cal,test),strict=True):
            require(keyset(rows)==info['libraries'][d]['order'][ph]and
                 np.array_equal(cohort[ph+'_ids'],[r['id']for r in rows])and
                 np.array_equal(cohort[ph+'_groups'],[r['group_id']for r in rows]),'source identity')
        y=cohort['labels']
        require(np.array_equal(y,[0 if not r['gold'] else 1 if r.get('micro') else 2 for r in test]),
               'labels')
        names=tuple(sorted(set((*REF,*(r[k]for r in cases for k in ('low','high'))))))
        proof[d]={ph:{k:sha(q[2][k].tobytes())for k in names}for ph,q in zip(PHASES,(a,b),strict=True)}
        library=dict(cal=(cal,a[2]),test=(test,b[2]),cohort=cohort)
        libraries[d]=library
    config=dict(authorization=replay.AUTH,files={k:hashfile(HERE/k)for k in FILES},match=SIGNED,
          interval=hashfile(it.DEST/'accepted.json'),proof=proof,branches=info['branches'],
          strategies=list(STRATEGIES),doses=list(DOSES),draws=DRAWS,conditions=list(TESTS),
          locations=list(LABELS),phases=list(PHASES),metrics=list(TRAITS),controls=list(REF),
          library_order=list(DS),seed=SEED,key=['case ID','dataset','phase','rank level'],
          rank=list(RANK),bitorder='little',numpy=np.__version__,python=sys.version.split()[0])
    return libraries,cases,config,original['files']


def equal_rank(scores,h,q):
    if q==0:
        return None
    require(0<q<len(RANK)and len(scores)==len(h)and h.any(),'ordinal scope')
    rank=np.searchsorted(np.sort(scores[h]),scores)
    if q!=len(RANK)-1:
        rank=(rank*(1<<q))//int(h.sum())
    return rank


def route(lib,d,ph,row,source,level,n):
    q,x=lib[ph]
    h,active=[np.unpackbits(f,count=len(q),bitorder='little').astype(bool)for f in
              (source[ph+'_H'],source[ph+'_U'][0])]
    risk=source[ph+'_risk']
    signal,t=cd.GATES[cd.NAMES.index(row['gate'])]
    require(signal!='all' and np.array_equal(h,risk>=t)and not (active&~h).any(),'signed gate')
    base=x[row['low']]
    upper=x[row['high']]
    g=np.where(h,upper,base)
    w=np.where(active,upper,base)
    bounds=equal_rank(g,h,level)
    key=(int(row['case'][2:]),DS.index(d),PHASES.index(ph),level)
    masks,diag,strata=assignments(q,h,active,risk,n,np.random.SeedSequence(SEED,spawn_key=key),bounds)
    verify_route(q,h,active,masks,diag,strata,bounds)
    return (base,upper,g,w),masks,diag,[dict(split=ph,**v)for v in strata]


def verify_route(q,h,actual,masks,diag,strata,bounds):
    count=diag['changed']
    require(masks.shape==count.shape+(len(q),) and masks.dtype==bool and
        np.array_equal((masks!=actual).sum(-1),count)and
        np.all(count==count[:1,:,:1])and np.all(masks.sum(-1)==actual.sum())and
        not masks[...,~h].any() and np.isfinite(diag['distance']).all(),'identical exchange volume')
    require(np.array_equal(count[0,:,0],[sum(r[k] for r in strata)for k in AUDIT_DOSES])and
        np.all((masks[:,:-1]==actual)|(masks[:,1:]!=actual)),'nested doses')
    if bounds is not None:
        for key in np.unique(bounds[h]):
            match=(bounds==key)&h
            require(np.all(masks[...,match].sum(-1)==actual[match].sum()),'matched G rank')
    cats=np.asarray([r['category'] for r in q])
    for k in np.unique(cats):
        take=cats==k
        freq=masks[...,take].sum(-1)
        moves=(masks[...,take]!=actual[take]).sum(-1)
        require(np.all(freq==actual[take].sum())and np.all(moves==moves[:1,:,:1]),'per-product volume')


def raw(d,v,ref):
    if d==K:
        return v[...,8]>ref[...,8]+TOL
    return (v[...,0]>ref[...,0])&(v[...,1]<=ref[...,1])&(v[...,7]>=ref[...,7]-TOL)


def product_scores(c,t,y,shape,pc,pt,level):
    rows=shape[0]
    # The original signed W and G are leading controls in addition to the permutations.
    # Rows 2..n contain the same draw ID across interventions.
    left,right,gate,actual=t
    scores=np.empty((rows,len(actual)),np.float64)
    scores[:2]=np.stack((gate,actual))
    scores[2:]=np.where(pt,right,left)
    if level:
        return scores,None
    l,r,g,w=c
    cal=np.empty((rows,len(w)),np.float64)
    cal[:2]=np.stack((g,w))
    cal[2:]=np.where(pc,r,l)
    return scores,cal


def decisions(d,lib,v,prod,test,base):
    c=lib['cohort']
    ev=it.compare_controls(d,v,prod,test,c['labels'],c['control_readings'],c['control_product'],base)
    actual=ev['raw']==cd.ev.FULL
    strict=(ev['packed'][:,-1]==p.ALL)&ev['spare']&ev['iso']&ev['omit'].all(1)
    g=raw(d,v,v[0])
    w=raw(d,v,v[1])
    require(strict[1]and g[1] and not g[0] and not w[1],'W/G controls')
    return np.stack((actual,strict,g,w,actual&g,strict&g),axis=-1),ev['raw'],ev['omit']


def compute(d,lib,row,level,source,n):
    data={}
    audit=[]
    cohort=lib['cohort']
    count=np.prod((len(STRATEGIES),len(DOSES),n)).item()
    conditions=LABELS if not level else ('test',)
    for ph in PHASES:
        if ph=='cal'and level:
            continue
        endpoint,mask,diag,bins=route(lib,d,ph,row,source,level,n)
        audit.extend(bins)
        data[ph]=endpoint
        data[ph+'_masks']=mask.reshape(count,-1)
        data[ph+'_extra']={ph+'_U':np.packbits(mask,axis=-1,bitorder='little'),
                        **{ph+'_'+k:v for k,v in diag.items()}}
    source_g,source_w=source['quality'][0,[2,0]]
    y=cohort['labels']
    prod=cohort['products']
    indices={ph:[np.flatnonzero([r['category']==k for r in lib[ph][0]])for k in prod]for ph in PHASES}
    controls=np.stack([lib['test'][1][k]for k in REF])
    out={k:v for ph in PHASES for k,v in data.get(ph+'_extra',{}).items()}
    # Work on one strategy and dose at a time. Only one sorting pass per pair of test arrays.
    batches=[]
    for i in range(0,count,n):
        chunk=slice(i,i+n)
        test,cal=product_scores(data.get('cal'),data['test'],y,(n+2,),None if level else data['cal_masks'][chunk],
                               data['test_masks'][chunk],level)
        vals=np.empty((len(conditions),n+2,len(prod),len(TRAITS)),np.float64)
        cuts=np.empty((n+2,len(prod)),np.float64)
        for k,(ci,ti) in enumerate(zip(indices['cal'],indices['test'],strict=True)):
            if level:
                cuts[:,k]=source['cuts'][0,0,k]
                cuts[0,k]=source['cuts'][0,2,k]
            else:
                cuts[:,k]=it.cutpoints(cal[:,ci])[0]
            actual=cuts[:,k].copy()
            actual[2:]=actual[1]
            yt=y[ti]
            scores=test[:,ti]
            orig=scores.copy()
            orig[2:]=orig[1]
            read_test=it.reading(scores,actual,yt)[0]
            if level:
                vals[0,:,k]=read_test
            else:
                vals[1,:,k]=read_test
                ranks=read_test[:,7:].copy()
                ranks[2:]=ranks[1]
                vals[0,:,k]=it.reading(orig,cuts[:,k],yt,ranks=ranks)[0]
                vals[2,:,k]=it.reading(scores,cuts[:,k],yt,ranks=read_test[:,7:])[0]
        require(np.array_equal(cuts[:2],source['cuts'][0,[2,0]]),'original thresholds')
        scores=it.combine(vals,int((y==1).sum()),factor=True)
        results=[]
        for j,cond in enumerate(conditions):
            samples=test
            if cond=='calibration':
                samples=test.copy()
                samples[2:]=test[1]
            flags,bits,leave=decisions(d,lib,scores[j],vals[j],samples,controls)
            it.readings_equal(scores[j,:2],np.stack((source_g,source_w)),'original W/G score')
            results.append((flags[2:],bits[2:],leave[2:]))
        flags,bits,leave=[np.stack(z,axis=1)for z in zip(*results,strict=True)]
        batches.append(dict(scores=scores[:,2:].transpose(1,0,2),products=vals[:,2:].transpose(1,0,2,3),
                     cuts=cuts[2:],flags=flags,bits=bits,omit=leave))
    for k,v in batches[0].items():
        out[k]=np.stack([a[k]for a in batches]).reshape(len(STRATEGIES),len(DOSES),*v.shape)
    out.update(original=np.stack((source_g,source_w)),base_cuts=source['cuts'][0,[2,0]],
               base_products=vals[0,:2],labels=y)
    return out,audit


def task(job):
    d,j,level=job
    libs,rows,hashes,verify,smoke=JOB
    row=rows[j]
    case=row['case']
    raw=f'{d}/{case}-L01.npz'
    folder=mt.FOLDER/raw
    require(hashfile(folder)==hashes[raw],'P28c score and assignment')
    with np.load(folder,allow_pickle=False)as src:
        source={key:src[key]for key in ('quality','cuts',*(ph+'_'+k for ph in PHASES for k in ('H','U','risk')))}
    out,audit=compute(d,libs[d],row,level,source,17 if smoke else DRAWS)
    key=f'{d}/{case}-{RANK[level]}.npz'
    fp=None if smoke else mt.f.archive(DEST/key,out,verify)
    records=[dict(case=case,dataset=d,rank=RANK[level],**r)for r in audit]
    print('assessed',key,out['flags'].shape,'passes',out['flags'][...,0].sum(),flush=True)
    return job,(key,fp,records)


def run_all(workers,verify,smoke):
    global JOB
    libs,rows,config,hashes=input_data()
    JOB=libs,rows,hashes,verify,smoke
    jobs=[(d,j,k)for j in range(len(rows))for k in range(len(RANK))for d in DS if d==K or not k]
    if smoke:
        jobs=[(d,13,0)for d in DS]+[(K,13,i)for i in (1,4,7)]
    else:
        replay.s.rs.fixed(DEST/'protocol.json',config,verify)
    try:
        with mp.get_context('fork').Pool(min(workers,len(jobs)))as pool:
            output=dict(pool.imap_unordered(task,jobs))
    finally:
        JOB=None
    files={v[0]:v[1]for v in output.values()}
    require(len(files)==len(jobs),'outputs')
    if not smoke:
        tables={k:replay.checked_csv(OUT/(k+'.csv'),z,verify)for k,z in (
            ('inventory',rows),('strata',[a for job in jobs for a in output[job][2]]))}
        replay.s.rs.fixed(DEST/'accepted.json',dict(protocol=hashfile(DEST/'protocol.json'),
                          files=files,tables=tables),verify)
    print('P28d',len(files),'archives','smoke' if smoke else 'verified' if verify else 'accepted',flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--workers',type=int,default=10)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    install()
    DEST.mkdir(exist_ok=True,parents=True)
    with (DEST/'control.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_all(args.workers,args.verify,args.smoke)
