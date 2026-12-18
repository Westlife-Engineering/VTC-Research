"""P27. Scan every 24-control pass and recover the tightest matched margins."""
from argparse import ArgumentParser
import multiprocessing as mp
import time
import numpy as np
from rp_summary import (c, overlap, checked_csv, csv_rows, BUNDLE, MAIN, PANEL, OUT, DS, V, M, K,
                        DIRECTIONS, CHUNKS, RISKS, REF, inventory, formula, read, install, require, load)
from rp_data import co, hf, TOL

RULES=PANEL[2:-1]
CONTEXT=None
COLUMNS=('micro','fp','auc','iso','micro_strict','fp_strict','micro_inclusive','fp_inclusive',
         'rounded_auc','omit_micro','omit_fp','omit_auc')
METRICS=tuple(d+'_'+k for d in (V,M) for k in COLUMNS)+('KSDD2_ap','KSDD2_rounded_ap')
DEST=OUT/'margins'


def matrix(f,z,axes,ref):
    line=f['line']
    t=z[f['state']]
    tests=f['diagnoses']
    result={}
    for d in DS:
        i=np.searchsorted(axes[d],t)
        q=f[d+'_counts'][line,i].astype(np.float64)
        v=f[d+'_rank'][line,i]
        r=ref[d]
        def add(k,x):
            result[d+'_'+k]=x
        if d==K:
            add('ap',v[:,1]-r['ap'][0].max())
            add('rounded_ap',v[:,4]-r['ap'][1].max())
            continue
        for j,(suffix,m,e) in enumerate((('',0,1),('_strict',5,6),('_inclusive',3,4))):
            add('micro'+suffix,q[:,m]-r['alarm'][j,0].max())
            add('fp'+suffix,r['alarm'][j,1].min()-q[:,e])
        add('auc',v[:,0]-r['auc'][0].max())
        add('rounded_auc',v[:,3]-r['auc'][1].max())
        add('iso',v[:,2]-r['iso'].max())
        worst=f[d+'_held'].min(1)
        for k,a in zip(('micro','fp','auc'),worst.T,strict=True):
            add('omit_'+k,a)
    require(set(result)==set(METRICS),'full margins')
    margins=np.column_stack([result[k]for k in METRICS])
    require(np.isfinite(margins).all()and margins.shape==(len(line),len(METRICS)),'finite margins')
    # Ties in AP are resolved from the stored exact integer decision, never from these FP64 gaps.
    require(np.all(margins[:,-2]>=-TOL) and np.all(margins[tests[:,1],-1]>=-TOL),'K AP sign')
    for b in (0,len(COLUMNS)):
        m=margins[:,b:b+len(COLUMNS)]
        require(np.all(m[:,0]>0)and np.all(m[:,1]>=0)and np.all(m[:,2]>=-TOL),'raw gap')
        require(np.all(m[tests[:,1],4:8:2]>0)and np.all(m[tests[:,1],5:8:2]>=0)
                and np.all(m[tests[:,1],8]>=-TOL),'rounded gap')
        require(np.all(m[tests[:,2]][:,[0,4,6]]>=2) and np.all(m[tests[:,2]][:,[1,5,7]]>=1),
                'alarm slack')
        require(np.all(m[tests[:,3],3]>0) and np.all(m[tests[:,4],9]>0) and
                np.all(m[tests[:,4],10]>=0) and np.all(m[tests[:,4],11]>=-TOL),'iso or omission')
    return margins


def one(name):
    stamp,refs,meta,art=CONTEXT
    root,h,z,axes=overlap.header(name,stamp)
    require(h['stats']['raw']>0 and overlap.hashfile(root/'accepted.json')==art['signals'][name],'scope')
    panel=read(name,meta)
    require(np.array_equal(panel['axis'],z),'shared axis')
    tally=np.zeros((len(DIRECTIONS),len(RULES)),np.int32)
    low=np.full((len(RULES),len(METRICS)),np.inf)
    high=-low
    samples=[]
    for a,b in CHUNKS:
        if not panel['counts'][a:b,2].any():
            continue
        rec,f=overlap.piece(root,h,a,b)
        with f:
            vals=matrix(f,z,axes,refs)
            line=f['line']+a
            state=f['state']
            diag=f['diagnoses']
            near=(f[V+'_retained']+f[M+'_retained'])>=26
            gates=np.column_stack((diag,near,diag[:,1]&near,diag[:,2]&near,diag[:,7]&near))
            require(len(vals)==rec['stats']['raw'] and gates.shape[1]==len(RULES),'panel grid')
            for j,keep in enumerate(gates.T):
                if keep.any():
                    match=vals[keep]
                    tally[:,j]+=np.bincount(line[keep],minlength=len(DIRECTIONS)).astype(np.int32)
                    low[j]=np.minimum(low[j],match.min(0))
                    high[j]=np.maximum(high[j],match.max(0))
            for k in np.flatnonzero(diag[:,10]):
                i,t=int(line[k]),int(state[k])
                samples.append(dict(signal=name,arm=f'HF{DIRECTIONS[i]+1:05d}',row=i,state=t,
                                    left=z[t-1],right=z[t],full=int(diag[k,11]),
                                    **dict(zip(METRICS,vals[k],strict=True))))
    require(np.array_equal(tally,panel['counts'][:,2:-1]),'each winning state')
    return name,tally.sum(0),low,high,samples


def records(k,n,x,y):
    for j,rule in enumerate(RULES):
        if n[j]:
            yield dict(signal=k,rule=rule,states=n[j],**{'min_'+a:v for a,v in zip(METRICS,x[j],strict=True)},
                       **{'max_'+a:v for a,v in zip(METRICS,y[j],strict=True)})


def run(workers,verify,smoke):
    global CONTEXT
    install()
    stamp=c.check()
    art=inventory(stamp)
    meta=load(BUNDLE/'accepted.json')
    require(meta['spec']==formula(stamp),'panels')
    ref=hf.evidence()[4]
    CONTEXT=stamp,ref,meta,art
    targets=[k for k in RISKS if load(overlap.run_dir(overlap.TAG)/'signals'/k/'accepted.json')['stats']['raw']]
    if smoke:
        targets=['MS0296','MS0556','MS1339','mean4']
    count=np.zeros(len(RULES),np.int64)
    worst=np.full((len(RULES),len(METRICS)),np.inf)
    best=-worst
    points=[]
    groups=[]
    start=time.time()
    with mp.get_context('fork').Pool(workers) as pool:
        for i,(k,n,x,y,r) in enumerate(pool.imap(one,targets),1):
            count+=n
            worst=np.minimum(worst,x)
            best=np.maximum(best,y)
            groups.extend(records(k,n,x,y))
            points.extend(r)
            if i%50==0 or i in (1,len(targets)):
                print(i,len(targets),int(count[0]),len(points),round(time.time()-start,1),flush=True)
    require(len(points)==count[RULES.index('all12_iso_omit')] and
          sum(x['full']for x in points)==count[RULES.index(MAIN)],'exhaustive points')
    print('min',list(records('all',count,worst,best))[-1],flush=True)
    if smoke:
        return
    require(c.check()==stamp and all(a==art['stats'][k]for k,a in zip(RULES,count,strict=True)),
            'signed totals')
    def write(name,items):
        info=checked_csv(DEST/(name+'.csv'),items,verify)
        require(info['bytes']<4900000,'oversize '+name)
        print(name,info,flush=True)
    write('overall',list(records('all',count,worst,best)))
    write('all12_iso_omit',points)
    for rule in RULES:
        rows=[k for k in groups if k['rule']==rule]
        if rows:
            write(rule+'_range',rows)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--workers',type=int,default=8)
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    run(args.workers,args.verify,args.smoke)
