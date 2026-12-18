"""Draw-wise comparisons with every simplification, and bitwise recovery of all parent wins."""
from argparse import ArgumentParser
import os,time
import numpy as np
import sp_index as ix
from sp_index import (pos,DS,REF,NR,LABELS,ROOT,HERE,draw,pp,hashfile,require,digest,load,run_dir,allocate,s)
from sp_bootstrap import joint,boot
import sp_compare as native

NAMES=('observ','vs24','over','under','facets','average')
BYTES=('vs24','over','under')
SOURCES=('sp_outcomes.py','sp_compare.cpp','sp_compare.py','test_sp_compare.py','sp_bootstrap.py',
         '../tri_everywhere/te_joint.py','../operations/axis_draw.py','../authority.py')
BLOCK=1024
WORK=None


def tag(d):
    return 'structure-outcomes-'+d


def antecedents(d):
    return ['conditional-standardization-all-paired-'+d]+[
        src+'-'+layer+'-'+d for src in ('everywhere','surface','range') for layer in ('index','joint')]


def spec(d):
    return dict(code={k:hashfile(HERE/k)for k in SOURCES},authorization=ix.AUTH,roles=list(LABELS),
                dataset=d,block=BLOCK,fields=list(NAMES),kernel=native.kernel()[1],
                inputs={n:hashfile(run_dir(n)/'accepted.json')for n in
                        [pos.TAG,ix.tag(d),boot.tag(d),'tri-frontier-paired-'+d,*antecedents(d)]})


def historic(d,loc):
    expected=np.empty((len(loc),250),np.uint8)
    names=antecedents(d)
    for study in range(4):
        ids=np.flatnonzero(loc[:,0]==study)
        require(len(ids)==pos.COUNT[study],'P35 incoming positions')
        original=loc[ids,1]
        if not study:
            folder=run_dir(names[0])
            rec=load(folder/'accepted.json')
            src=draw.reopen(folder,dict(slots=rec['spec']['index']['slots'],mask=rec['arrays']['mask']))
            expected[ids]=src['mask'][src['slots'][original]]
        else:
            f=run_dir(names[2*study-1])
            g=run_dir(names[2*study])
            slots=draw.reopen(f,dict(slots=load(f/'accepted.json')['files']['slots']))['slots'][original]
            meta=load(g/'accepted.json')
            block=meta['spec']['block']
            for tile,take in pp.groups(slots//block):
                a=tile*block
                folder=g/'tiles'/f'{a:08d}'
                path=folder/'accepted.json'
                require(meta['tiles'][str(a)]==hashfile(path),'P35 historic outcomes')
                mask=draw.reopen(folder,dict(mask=load(path)['files']['mask']))['mask']
                expected[ids[take]]=mask[slots[take]-a]
    return expected


def one(job):
    start=time.process_time()
    a,b=job
    dataset,stamp,idx,ptr,den,refs,folder,rates,control,verify=WORK
    out=native.evaluate(np.ascontiguousarray(idx[a:b]),ptr,den,refs)
    require(set(out)==set(NAMES) and np.isfinite(out['observ']).all() and np.isfinite(out['average']).all(),
            'P35 outputs')
    require(np.array_equal(out['vs24'][:,0],control[a:b])and
            np.array_equal(pp.POPCOUNT[out['vs24'][:,0]].sum(1),rates[a:b]),'P35 original route bitmaps')
    require(not (out['over']&out['under']).any() and not out['over'][:,0].any()
            and not out['under'][:,0].any(),'P35 directional order')
    root=folder/'tiles'/f'{a:08d}'
    files={k:s.rs.stable_array(root/(k+'.npy'),out[k],verify) for k in NAMES}
    marker=root/'accepted.json'
    s.rs.fixed(marker,dict(stamp=stamp,first=a,stop=b,files=files),verify)
    return str(a),hashfile(marker),time.process_time()-start


def run(d,workers,verify):
    global WORK
    start=time.time()
    settings=spec(d)
    stamp=digest(settings)
    record,x=ix.read_index(d,('index',))
    paths,r=pos.read(('loc','owner','slot','rates'))
    old=historic(d,r['loc'])
    control=old[r['owner']]
    rates=r['rates'][r['owner'],DS.index(d)]
    require(np.array_equal(control[r['slot']],old) and record['paths']==paths['paths']==len(rates),
            'P35 historical draw tables disagree')
    n=record['paths']
    tables,den=boot.read(d)
    pt=joint.expand_ptr(tables)
    index=x['index']
    raw=joint.gather(tables,index[:,:len(REF)],den)
    prior=draw.reference(d,REF)
    require(all(np.array_equal(v,prior[k].T) for v,k in zip(raw,[4]if d==pos.K else [0,1,3],strict=True)),
            'P35 24-control bootstrap')
    refs=joint.reference(raw)
    dest=run_dir(tag(d))if verify else allocate(tag(d),[run_dir(k).name for k in settings['inputs']],
            stamp=stamp,dataset=d)
    active=index[:,len(REF):].T.reshape(n,NR,len(pt))
    WORK=d,stamp,active,pt,den,refs,dest,rates,control,verify
    tasks=[(a,min(a+BLOCK,n))for a in range(0,n,BLOCK)]
    print('ready',d,len(old),n,len(tasks),round(time.time()-start,2),flush=True)
    cpu=0.; proof={}
    try:
        for j,(key,sig,delta)in enumerate(draw.pool_map(one,tasks,workers),1):
            cpu+=delta
            proof[key]=sig
            if j%10==0 or j==1:
                print('completed',d,j,len(tasks),round(cpu,2),round(time.time()-start,2),flush=True)
    finally:
        WORK=None
    require(settings==spec(d)and len(proof)==len(tasks),'P35 outcome coverage')
    data=dict(spec=settings,paths=n,matched=len(old),run=dest.name,
              config=hashfile(dest/'config.json'),tiles=proof)
    s.rs.fixed(dest/'accepted.json',data,verify)
    print('accepted',verify,d,stamp,round(time.time()-start,2),flush=True)


def read(d,names=NAMES):
    dest=run_dir(tag(d))
    mark=load(dest/'accepted.json')
    require(mark['spec']==spec(d) and mark['config']==hashfile(dest/'config.json')and mark['run']==dest.name,
            'P35 draw receipt')
    sig=digest(mark['spec'])
    out={}
    n=mark['paths']
    for a in range(0,n,BLOCK):
        loc=dest/'tiles'/f'{a:08d}'
        p=loc/'accepted.json'
        b=min(n,a+BLOCK)
        rec=load(p)
        require(hashfile(p)==mark['tiles'][str(a)]and rec['stamp']==sig and
                (a,b)==(rec['first'],rec['stop']),'P35 draw tile')
        for k,v in draw.reopen(loc,{f:rec['files'][f]for f in names}).items():
            if k not in out:
                out[k]=np.empty((n,*v.shape[1:]),v.dtype)
            out[k][a:b]=v
    return mark,out


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('dataset',choices=DS)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==''and 1<=args.workers<=16,'CPU')
    pos.install()
    run(args.dataset,args.workers,args.verify)
