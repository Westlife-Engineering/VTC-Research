"""Complete P33 replay, one stored bootstrap vector per product score column."""
from argparse import ArgumentParser
from hashlib import sha256
import fcntl
import os
import shutil
import time
import numpy as np

import te_index as g
from te_index import (t,DS,REF,s,ROOT,AUTH,allocate,load,hashfile,digest,run_dir,require,draw)
import te_alarms as alerts
import te_precision as precision

WIDTH=2048
JOB=None
SRC=('te_bootstrap.py','te_alarms.py','te_alarms.cpp','test_te_alarms.py','te_precision.py',
     'te_precision.cpp','test_te_precision.py','te_index.py','../operations/axis_draw.py',
     '../../stats_bootstrap6.py','../operations/control.py','../authority.py')


def tag(d):
    return 'everywhere-bootstrap-'+d


def spec(d):
    return dict(version=g.check(),dataset=d,authorization=AUTH,numpy=np.__version__,
          code={k:hashfile(g.HERE/k)for k in SRC},index=hashfile(run_dir(g.tag(d))/'accepted.json'),
          profile=precision.signature()if d==t.K else alerts.prepare(),seed=draw.SEED,reps=draw.REPS,
          width=WIDTH,encoding='fp64-ap'if d==t.K else 'u32=micro+256*fp+65536*twice_roc',
          controls=hashfile(run_dir('tri-frontier-paired-'+d)/'accepted.json'))


def relative(i,a):
    return f'groups/{i:02d}/{a:07d}'


def batches(sizes):
    return [(i,a,min(size,a+WIDTH))for i,size in enumerate(sizes)for a in range(0,size,WIDTH)]


def build(job):
    start=time.process_time()
    i,a,b=job
    d,parts,codes,weights,folder,signature,verify=JOB
    loc=relative(i,a)
    path=folder/loc
    proof=path.with_suffix('.json')
    array=path.with_suffix('.npy')
    key=dict(source=signature,category=i,first=a,stop=b)
    if not verify and proof.exists():
        rec=load(proof)
        require(rec['key']==key and rec['data']==hashfile(array),'resumed draw')
    else:
        require(shutil.disk_usage(ROOT).free>10*2**30,'actual disk headroom')
        sub=codes[i][a:b]
        if d==t.K:
            out=precision.compute(parts[i],sub,weights[i][1])
            require(np.isfinite(out).all(),'AP finite')
        else:
            out=alerts.compute(parts[i],sub,weights[i])
        require(out.shape==(b-a,draw.DRAWS)and out.dtype==(np.float64 if d==t.K else np.uint32),'encoded shape')
        data=s.rs.stable_array(array,out,verify)
        s.rs.fixed(proof,dict(key=key,data=data),verify)
    return loc,hashfile(proof),time.process_time()-start


def check(d):
    path=run_dir(tag(d))
    rec=load(path/'accepted.json')
    require(rec['spec']==spec(d) and rec['config']==hashfile(path/'config.json')and
            rec['run']==path.name and rec['den']==hashfile(path/'roc_denominator.npy'),'draw source')
    return path,rec


def read(d):
    """Return a list of product lists. Retain the NPY mmaps for downstream pointer access."""
    folder,rec=check(d)
    sizes=rec['sizes']
    paths=[[]for _ in sizes]
    jobs=batches(sizes)
    signature=digest(rec['spec'])
    require(len(jobs)==len(rec['blocks']),'tile coverage')
    for i,a,b in jobs:
        key=relative(i,a)
        path=folder/key
        meta=path.with_suffix('.json')
        r=load(meta)
        file=path.with_suffix('.npy')
        require(r['key']==dict(source=signature,category=i,first=a,stop=b) and
                hashfile(meta)==rec['blocks'][key]and hashfile(file)==r['data'],'tile source')
        values=np.load(file,allow_pickle=False,mmap_mode='r')
        require(values.flags.c_contiguous and values.shape==(b-a,draw.DRAWS)
            and values.dtype==(np.float64 if d==t.K else np.uint32),'array layout')
        paths[i].append(values)
    den=np.load(folder/'roc_denominator.npy',allow_pickle=False)
    require(den.dtype==np.int32 and den.shape==(len(paths),draw.DRAWS),'rank denominators')
    return paths,den


def run(d,workers,verify):
    global JOB
    start=time.time()
    inputs=spec(d)
    stamp=digest(inputs)
    rec,x=g.read_index(d,fields=['index',*['code%02d'%i for i in range({t.V:12,t.M:15,t.K:1}[d])]])
    c,q,seq,parts,*_=g.library(d)
    codes=[x['code%02d'%i]for i in range(len(parts))]
    require(rec['cal']==c.sha256 and rec['test']==q.sha256 and
          [z.category for z in parts]==rec['categories'] and rec['shapes']==[len(v)for v in codes],'index alignment')
    states=draw.state_order(parts)
    weights=[alerts.weights(part,rng)for part,rng in zip(parts,states,strict=True)]
    probes=[]
    for i,(part,code,state,w) in enumerate(zip(parts,codes,states,weights,strict=True)):
        ids=np.unique(np.r_[x['index'][i,:len(REF)],np.linspace(0,len(code)-1,10,dtype=int)])
        earlier=draw.estimates(part,code[ids],state,d==t.K)
        if d==t.K:
            here=precision.compute(part,code[ids],w[1])
            require(np.array_equal(here.view(np.uint64),earlier['rank'].view(np.uint64)),'bitwise AP')
        else:
            here=alerts.compute(part,code[ids],w)
            u,v,z=alerts.expand(here,w)
            require(np.array_equal(earlier['alarms'][:,:,0],u)and np.array_equal(earlier['alarms'][:,:,1],v)and
                np.array_equal(earlier['rank'].view(np.uint64),z.view(np.uint64)),'bitwise count and AUROC probe')
        probes.append(dict(columns=ids.tolist(),stamp=sha256(here.tobytes()).hexdigest()))
    folder=(run_dir(tag(d))if verify else allocate(tag(d),
            [run_dir(g.tag(d)).name,run_dir('tri-frontier-paired-'+d).name],stamp=stamp,dataset=d))
    den=s.rs.stable_array(folder/'roc_denominator.npy',np.stack([w[3]for w in weights]),verify)
    print('validated',d,len(probes),sum(len(x['columns'])for x in probes),time.time()-start,flush=True)
    JOB=d,parts,codes,weights,folder,stamp,verify
    tasks=batches(rec['shapes'])
    rows={}
    cpu=0.
    try:
        for k,(name,proof,elapsed)in enumerate(draw.pool_map(build,tasks,workers),1):
            rows[name]=proof
            cpu+=elapsed
            if k<=2 or k%40==0 or k==len(tasks):
                print('tiles',k,len(tasks),name,'cpu',round(cpu,1),'wall',round(time.time()-start,1),flush=True)
    finally:
        JOB=None
    require(len(rows)==len(tasks) and spec(d)==inputs,'all draw blocks')
    s.rs.fixed(folder/'accepted.json',dict(run=folder.name,config=hashfile(folder/'config.json'),spec=inputs,
          sizes=rec['shapes'],probes=probes,blocks=rows,den=den),verify)
    print('accepted',d,verify,stamp,round(time.time()-start,1),flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('dataset',choices=DS)
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--workers',type=int,default=3)
    args=ap.parse_args()
    g.install()
    require(os.environ['CUDA_VISIBLE_DEVICES']==''and 1<=args.workers<=20,'CPU workers')
    with (ROOT/('draw-'+args.dataset+'.lock')).open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.dataset,args.workers,args.verify)
