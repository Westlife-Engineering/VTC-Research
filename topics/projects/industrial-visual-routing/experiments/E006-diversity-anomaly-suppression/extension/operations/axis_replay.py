"""P30–32 complete, per-point matched resampling of archived conditional selections."""
from argparse import ArgumentParser
from dataclasses import replace
import fcntl
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
import numpy as np

import axis_fold as fold
from axis_fold import P,NREF,require,digest,hashfile,run_dir,load
from authority import allocate,AUTH
from statistics6 import _calibration
from stats_bootstrap6 import SEED,REPS
from common6 import put

FILES=('axis_replay.py','axis_fold.py','axis_draw.py','test_axis_replay.py','control.py','../authority.py',
       '../gate_limits/rebuild.py','../route_statistics.py','../conditional/resample.py',
       '../../stats_bootstrap6.py','../../statistics6.py','../adaptive/normal_support.py',
       '../adaptive/policy_run.py')


def name(t,d):
    return t.TAG+'-all-paired-'+d


def protocol(t):
    return t.ROOT/'all-paired.json'


def design(stage,t,ex,draw):
    return dict(study=stage,authorization=AUTH,documents={k:hashfile(t.HERE/k)for k in ('REPLAY.md','PLAN.md')},
        implementation={k:hashfile(P/k)for k in FILES},source=hashfile(ex.DEST/'accepted.json'),
        inputs={tag:hashfile(run_dir(tag)/'accepted.json')for tag in
           (t.TAG,*['tri-frontier-paired-'+d for d in t.DS])},
        aligned=list(t.REF),seed=SEED,repetitions=REPS,tile=draw.TILE,
        location=['axis','line','state','drop_fp','drop_both'],outcomes=list(draw.FIELDS),
        original=[*t.co.DESCRIPTION,*t.co.RANKS])


def check(stage,t,ex,draw):
    spec=load(protocol(t))
    require(spec['stamp']==digest(spec['design'])==digest(design(stage,t,ex,draw)),'paired protocol drift')
    return spec['stamp']


def verify_sample(stage,t,d,draw,read,loc,actions,cal,test,order,index,tables):
    """Independent, direct gate assembly, through E006's original sorted-input path."""
    points=np.unique(np.linspace(0,len(loc)-1,min(len(loc),9),dtype=np.int64))
    answers=[]
    width=len(cal.samples)+len(test.samples)
    for selected in points:
        axis,k,state=loc[selected,:3]
        row=read(t.NAMES[axis],fold.fields(stage,d))
        z,side=fold.concatenate(stage,d,row)
        lo,u,b=actions[k]
        action=np.where(z>=row['joint'][state],np.where(side,u,b),lo)
        require(len(action)==width,'gate length')
        answers.append(action)
    arms=tuple('test_'+str(i)for i in points)
    def assemble(part,idx):
        s=part.scores[np.arange(len(idx)),np.stack(answers)[:,idx]].T
        return replace(part,scores=np.ascontiguousarray(s),arm_ids=arms)
    c,q=assemble(cal,order[0]),assemble(test,order[1])
    cuts=_calibration(d,c)
    prior,_=t.s.rs.evaluate(c,q,cuts.cuts,0,len(arms))
    actual=draw.gather(tables,index[:,NREF+points],d==t.K)
    for val,i in zip(actual,([4]if d==t.K else [0,1,3]),strict=True):
        require(np.array_equal(val,prior[i].T),'legacy paired replay mismatch '+str(i))
    return points.tolist()


def source(stage,t,ex,smoke):
    if smoke:
        parent=ex.authenticate(False)
        store={}
        grid={}
        for key in smoke:
            arrays,_,_=ex.build(parent,key)
            n=len(arrays['state'])
            require(n>0,'smoke axis has no selected points '+key)
            use=np.unique(np.linspace(0,n-1,min(n,27),dtype=np.int64))
            subset=set(('line','state','drop_fp','drop_both',*(d+s for d in t.DS for s in
                  ('_counts','_rank','_min','_minimum'))))
            store[key]={k:(v[use] if k in subset else v)for k,v in arrays.items()}
            grid[key]=dict(states=len(use))
        return grid,lambda k,labels:{u:store[k][u]for u in labels}
    _,rec=ex.check()
    return rec['grid'],lambda k,labels:ex.read(k,rec,labels)


def compute(task,stage,t,d,stamp,ex,draw,grid,read,columns,actions,folder,workers,verify,index_only):
    base=time.time()
    cal,test,order=fold.scores(t,d,columns)
    parts=fold.products(cal,test,order)
    idx,loc,expected,least=fold.make_index(stage,t,d,actions,grid,read,parts)
    owners,slots=fold.reduce_columns(idx[:,NREF:])
    codes=[v.codes() for v in parts]
    print('folded',stage,d,len(loc),len(owners),[len(x)for x in codes],sum(map(len,codes)),
            'seconds',round(time.time()-base,1),flush=True)
    require(len(loc)>0 and len(owners)>0,'no points')
    files=draw.publish(folder,dict(index=idx,owners=owners,slots=slots,loc=loc,expected=expected,least=least,
            **{f'code{i:02}':a for i,a in enumerate(codes)}),verify)
    spec=dict(stamp=stamp,dataset=d,arm_ids=list(columns),categories=list(test.products),
           cal=cal.sha256,test=test.sha256,index=files,columns=len(loc),distinct=len(owners),
           product_sizes=[len(x)for x in codes])
    draw.fixed(folder/'folded.json',spec,verify)
    if index_only:
        return
    for part in parts:
        part.table.clear()
    tag=digest(spec)
    ksdd=d==t.K
    tree=draw.stream(parts,codes,folder,tag,ksdd,workers,verify)
    tables=draw.load_products(folder,tag,codes,tree,ksdd)
    ref,err=draw.verify_points(t,d,tables,idx,expected,least)
    print('observed',stage,d,err,flush=True)
    checks=verify_sample(stage,t,d,draw,read,loc,actions,cal,test,order,idx,tables)
    out=draw.evaluate(t,d,idx,owners,tables,workers)
    hashes=draw.publish(folder,dict(**out,reference=ref),verify)
    rec=dict(run=folder.name,spec=spec,products=tree,arrays=hashes,probe=checks,deviation=err,
         folded=hashfile(folder/'folded.json'))
    if task!='smoke':
        rec['config']=hashfile(folder/'config.json')
        require(check(stage,t,ex,draw)==stamp,'updated source')
    draw.fixed(folder/'accepted.json',rec,verify)
    print('verified',stage,d,'smoke'if task=='smoke'else verify,'paired',len(loc),len(owners),
          int(out['counts'][:,0].max()),round(time.time()-base,2),'s',flush=True)


def reopen(t,d,stamp,draw,fields=None):
    folder=run_dir(name(t,d))
    rec=load(folder/'accepted.json')
    cfg=load(folder/'config.json')
    spec=rec['spec']
    require(spec['dataset']==d and rec['config']==hashfile(folder/'config.json')
            and rec['run']==cfg['run']==folder.name and cfg['scope']['stamp']==spec['stamp']==stamp and
            rec['folded']==hashfile(folder/'folded.json')and all(load(folder/'folded.json')[k]==v for k,v in spec.items()),
            'signed paired summary')
    files={**spec['index'],**rec['arrays']}
    keys=fields or files
    return rec,draw.reopen(folder,{k:files[k]for k in keys})


def run(args):
    stage=args.stage
    t,ex,columns,actions=fold.binding(stage)
    t.install()
    import axis_draw as draw
    require(os.environ['CUDA_VISIBLE_DEVICES']==''and 1<=args.workers<=32,'CPU only')
    if args.job=='smoke':
        require(args.axes and not args.verify,'smoke axes')
        grid,read=source(stage,t,ex,args.axes)
        for d in (args.ds or t.DS):
            with TemporaryDirectory(prefix=stage+'-fold-',dir=t.R/'tmp')as p:
                compute('smoke',stage,t,d,'smoke',ex,draw,grid,read,columns,actions,Path(p),
                            args.workers,False,args.index_only)
        return
    require(not args.ds and not args.axes,'no selection for official read')
    grid,read=source(stage,t,ex,None)
    if args.job=='seal':
        info=design(stage,t,ex,draw)
        draw.fixed(protocol(t),dict(stamp=digest(info),design=info),args.verify)
        print(stage,check(stage,t,ex,draw),sum(v['states'] for v in grid.values()),flush=True)
        return
    d=args.job
    stamp=check(stage,t,ex,draw)
    folder=run_dir(name(t,d))if args.verify else allocate(name(t,d),
          [run_dir(k).name for k in (t.TAG,'tri-frontier-paired-'+d)],dataset=d,stamp=stamp)
    with (folder/'paired.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        compute(args.job,stage,t,d,stamp,ex,draw,grid,read,columns,actions,folder,
                args.workers,args.verify,args.index_only)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('stage',choices=tuple(fold.STUDIES))
    ap.add_argument('job',choices=('seal','smoke','VisA','MVTec','KSDD2'))
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--index-only',action='store_true')
    ap.add_argument('--axes',nargs='+')
    ap.add_argument('--ds',nargs='+',choices=('VisA','MVTec','KSDD2'))
    run(ap.parse_args())
