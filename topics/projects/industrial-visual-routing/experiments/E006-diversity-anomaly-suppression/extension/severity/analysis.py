"""Paired tests of upper-tail selection and crossed layer pooling."""
import argparse
import os
import time

from analysis6 import checked_csv
from common6 import DS, csv_rows, digest, hashfile, load, put, require, run_dir
import risk as r
from experiment import tag, check, data, install, read_calibration
from policy_statistics import estimates, REPS, SEED
from paired_subset import paired

P2='Q29_align1_avg'
MEAN='DET_post_three_6_0'


def contrasts():
    return dict(primary=[(a,'AP192') for a in r.PRIMARY],
         offsets=[z for a in r.PRIMARY for z in ((a,'ONLY_'+a),('REM_'+a,'AP192'),(a,'REM_'+a))],
         previous=[(a,P2) for a in r.PATHS if a!=P2],
         experts=[(a,'AnomalyDINO672') for a in r.DETECTORS],
         mean6=[(a,MEAN) for a in r.DETECTORS if a!=MEAN],
         profile=[(a,a.rsplit('_',1)[0]+'_avg') for a,v in r.ACTIVE.items() if v['scale']],
         background=[(a,a[:-1]+'0') for a in r.DETECTORS if a.endswith('_1')])


def folder(ds):
    return r.RUN/'statistics'/ds


def read(ds,key):
    loc=folder(ds)
    rec=load(loc/'accepted.json')
    path=loc/(key+'.csv')
    require(rec['stamp']==check() and rec['files'][key]['sha256']==hashfile(path)
            and rec['parents']=={tag(p,ds):hashfile(run_dir(tag(p,ds))/'accepted.json')
                                 for p in ('cal','test')},'severity table')
    return csv_rows(path)


def run(ds,verify,stat_only=False):
    install()
    stamp=check()
    start=time.time()
    cpu=time.process_time()
    cq,cs,_=data('cal',ds)
    tq,ts,_=data('test',ds)
    where=run_dir(tag('cal',ds))/'cuts.json'
    require(hashfile(where)==load(run_dir(tag('test',ds))/'accepted.json')['cuts'],'calibration freeze')
    cal=read_calibration(where)
    if not stat_only:
        out=estimates(ds,r.ARM_IDS,cq,cs,tq,ts,cal,r.ADDED,r.PATHS,(*r.PRIMARY,*r.DIAG))
        suffix='accepted'
    else:
        out={'planned':paired(ds,r.ARM_IDS,cq,cs,tq,ts,cal,contrasts())}
        suffix='planned'
    files={key:checked_csv(folder(ds)/(key+'.csv'),rows,verify) for key,rows in out.items()}
    meta=dict(stamp=stamp,files=files,dataset=ds,seed=SEED,repetitions=REPS,
              parents={tag(p,ds):hashfile(run_dir(tag(p,ds))/'accepted.json') for p in ('cal','test')})
    dest=folder(ds)/(suffix+'.json')
    if not verify and not dest.exists():
        put(dest,dict(**meta,start=start,end=time.time(),cpu_seconds=time.process_time()-cpu))
    require(all(load(dest)[k]==v for k,v in meta.items()) and check()==stamp,'statistics drift')
    print('verified severity',ds,suffix,digest(meta),time.time(),flush=True)


def planned(ds):
    from analysis6 import keyed
    folder0=folder(ds)
    rec=load(folder0/'planned.json')
    full=load(folder0/'accepted.json')
    require(rec['stamp']==check() and rec['parents']==full['parents'] and rec['seed']==full['seed']==SEED
            and rec['repetitions']==full['repetitions']==REPS and
            rec['files']['planned']['sha256']==hashfile(folder0/'planned.csv'),'planned estimates')
    rows=csv_rows(folder0/'planned.csv')
    gaps=keyed(read(ds,'gaps'),'arm','reference','metric')
    checked=0
    for row in rows:
        key=(row['arm'],row['reference'],row['metric'])
        if key in gaps:
            require(all(gaps[key][k]==row[k] for k in ('delta','low','high','valid')),'resample drift')
            checked+=1
    require(checked>=6*(len(r.DETECTORS)+len(r.PRIMARY)),'too few paired checks')
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--paired',action='store_true')
    ap.add_argument('--audit',action='store_true')
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    if args.audit:
        from cross_audit import audit
        install()
        ds=args.dataset
        audit(ds,r.ARM_IDS,*data('cal',ds)[:2],*data('test',ds)[:2],lambda k: read(ds,k))
        print('matched paired rows',len(planned(ds)))
    else:
        run(args.dataset,args.verify,args.paired)
