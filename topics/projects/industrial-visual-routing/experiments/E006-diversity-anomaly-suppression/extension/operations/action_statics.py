"""Second, common comparison on a fixed set of six constant actions. Leave the 24-way test intact."""
from argparse import ArgumentParser
import fcntl
from importlib import import_module
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
from common6 import R, require, digest, hashfile, load, run_dir
import paired_panels as pp

HERE=Path(__file__).resolve().parent
STAGES={'P47':('dual_scale','du'),'P48':('suppression_mixture','sm'),'P49':('low_crossing','lc')}
STATIC=('X_RO_2_LR','X_RO_2_FO','X_OO_8_FR','X_OO_8_FO','A5_side_3','A5_side_5')
FIELDS=('extra','combined','micro','fp','AUROC','only_fp')
BATCH=512
CTX=None


def source(stage):
    name,prefix=STAGES[stage]
    sys.path.insert(0,str(HERE.parent/name))
    ix=import_module(prefix+'_index')
    replay=import_module(prefix+'_replay')
    ix.install()
    require(tuple(ix.STATIC)==STATIC and tuple(ix.DS)==pp.DS and ix.draw.DRAWS==2001,'common reference list')
    return ix,replay


def design(stage,d,ix,replay):
    return dict(stage=stage,dataset=d,statics=list(STATIC),columns=list(FIELDS),draws=2000,
               inputs={name:hashfile(run_dir(tag)/'accepted.json') for name,tag in (
                   ('index',ix.tag(d)),('bootstrap',replay.boot.tag(d)),('joint',replay.joint.tag(d)))},
               program=hashfile(Path(__file__)),panels=hashfile(HERE/'paired_panels.py'),
               draw=hashfile(HERE/'axis_draw.py'))


def folder(stage,d):
    return R/'extension'/STAGES[stage][0]/'common'/d


def read(stage,d,fields=('counts','observed','bits'),modules=None):
    ix,replay=modules or source(stage)
    directory=folder(stage,d)
    report=load(directory/'accepted.json')
    require(report['design']==design(stage,d,ix,replay),'common static provenance')
    return report,ix.draw.reopen(directory,{name:report['files'][name]for name in fields})


def pool(tables,ids,den):
    """Tables are in the signed product order. Draw zero is the original sample."""
    require(len(tables)==len(ids)==len(den),'number of categories')
    if len(tables)==1:
        return (tables[0][ids[0]],)
    tp=np.zeros((ids.shape[1],2001),np.int32)
    fp=np.zeros_like(tp)
    rank=np.zeros_like(tp,dtype=np.float64)
    for x,idx,v in zip(tables,ids,den,strict=True):
        sample=x[idx]
        tp+=sample&255
        fp+=(sample>>8)&255
        rank+=(sample>>16)/v
    return tp,fp,rank/len(tables)


def one(start):
    arrays,idx,den,control,fixed,combined,draw,mask=CTX
    ids=idx[:,start:start+BATCH]
    scores=pool(arrays,ids,den)
    standard=draw.compare(scores,control)
    own=draw.compare(scores,fixed)
    both=draw.compare(scores,combined)
    short=lambda x: x[:,1:].sum(1,dtype=np.int16)
    require(standard[:,0].all()and np.array_equal(both,standard&own) and
            np.array_equal(np.packbits(standard[:,1:],axis=1),mask[start:start+len(standard)]),
            'first 24 or intersection')
    if len(combined)==1:
        facets=[np.full(len(standard),-1,np.int16)]*4
    else:
        a=scores[0]>combined[0]
        b=scores[1]<=combined[1]
        c=scores[2]-combined[2]>=-1e-14
        facets=[short(v)for v in (a,b,c,a&~b&c)]
    counts=np.column_stack([short(own),short(both),*facets])
    return start,counts,both[:,0],np.packbits(both[:,1:],axis=1)


def run(stage,d,verify,workers):
    global CTX
    begin=time.monotonic()
    ix,replay=source(stage)
    draw=ix.draw
    directory=folder(stage,d)
    if not verify:directory.mkdir(parents=True,exist_ok=True)
    with (directory/'run.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=design(stage,d,ix,replay)
        rec,x=ix.read_index(d,('index','owners','slots','static'))
        tables,den=replay.boot.read(d)
        _,y=replay.joint.read(d,('mask','counts'))
        n=len(x['owners'])
        require(n==len(y['mask'])and np.array_equal(x['slots'][x['owners']],np.arange(n)) and
                x['static'].shape==(len(tables),6)and x['index'].shape==(len(tables),len(x['slots'])+24),
                'complete static index')
        arr=[np.vstack(parts) for parts in tables]
        codes=x['index'][:,24+x['owners'].astype('i8')]
        require([len(a)for a in arr]==rec['shapes']and
                all(max(c.max(),q.max())<len(v)for c,q,v in zip(codes,x['static'],arr,strict=True)),
                'draw vector layout')
        original=pool(arr,x['index'][:,:24],den)
        static=pool(arr,x['static'],den)
        old=draw.reference(d,ix.REF)
        for v,k in zip(original,(4,)if d=='KSDD2'else(0,1,3),strict=True):
            require(np.array_equal(v,old[k].T),'control draw alignment')
        standard=draw.extrema(original,np.arange(24))
        extra=draw.extrema(static,np.arange(6))
        combined=draw.extrema([np.vstack((a,b))for a,b in zip(original,static)],np.arange(30))
        CTX=arr,codes,den,standard,extra,combined,draw,y['mask']
        data=dict(counts=np.empty((n,len(FIELDS)),np.int16),observed=np.empty(n,bool),
                  bits=np.empty((n,250),np.uint8))
        done=0
        with mp.get_context('fork').Pool(workers) as workers_pool:
            for start,counts,observed,packed in workers_pool.imap(one,range(0,n,BATCH)):
                require(start==done,'continuous slot coverage')
                dest=slice(start,start+len(counts))
                done+=len(counts)
                data['counts'][dest]=counts
                data['observed'][dest]=observed
                data['bits'][dest]=packed
                if done%(BATCH*100)==0 or done==n:
                    print('combined',stage,d,done,n,round(time.monotonic()-begin,2),flush=True)
        CTX=None
        require(done==n and np.all(data['counts'][:,1]<=y['counts'][:,0]) and
                np.all((data['bits']&y['mask'])==data['bits'])and
                np.array_equal(pp.POPCOUNT[data['bits']].sum(1),data['counts'][:,1]),'joint counter coverage')
        files=draw.publish(directory,data,verify)
        report=dict(design=spec,files=files,slots=n,positions=len(x['slots']),
                    reference=[list(map(float,v[:,0]))for v in static],
                    peak=int(data['counts'][:,1].max()),original=int(data['observed'].sum()))
        require(spec==design(stage,d,ix,replay),'input drift')
        draw.fixed(directory/'accepted.json',report,verify)
        print('accepted',stage,d,verify,digest(report),report['peak'],report['original'],n,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=tuple(STAGES))
    parser.add_argument('dataset',choices=pp.DS)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 1<=args.workers<=8,'CPU static comparison')
    run(args.stage,args.dataset,args.verify,args.workers)
