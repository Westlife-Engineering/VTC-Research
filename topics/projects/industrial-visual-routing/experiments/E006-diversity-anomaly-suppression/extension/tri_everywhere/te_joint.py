"""P33. Pool paired product draws exactly, with every control and every full location retained."""
from argparse import ArgumentParser
import ctypes as ct
import fcntl
import os
from pathlib import Path
import resource
import subprocess
import time
from tempfile import TemporaryDirectory
import numpy as np

import te_index as g
import te_bootstrap as boot
from te_index import (REF,DS,t,s,draw,ROOT,AUTH,allocate,load,digest,hashfile,run_dir,require)

FILES=('te_joint.py','te_joint.cpp','test_te_joint.py','te_bootstrap.py','te_index.py',
    '../operations/axis_draw.py','../operations/axis_fold.py','../concentration/cp_stats.py')
BLOCK=8192
CTX=None
FN=None


def prepare():
    global FN
    source=g.HERE/'te_joint.cpp'
    flags=boot.alerts.FLAGS
    binary=boot.alerts.shutil.which('g++')
    info=dict(compiler=binary,version=subprocess.check_output([binary,'--version'],text=True).splitlines()[0],
                source=hashfile(source),flags=list(flags))
    dest=g.ROOT/('joint-'+digest(info)+'.so')
    if not dest.exists():
        with TemporaryDirectory(dir=ROOT)as temp:
            out=Path(temp)/'joint.so'
            subprocess.run([binary,*flags,str(source),'-o',str(out)],check=True)
            out.chmod(0o500)
            try:
                os.link(out,dest)
            except FileExistsError:
                require(hashfile(dest)==hashfile(out),'joint binary')
    fn=ct.CDLL(str(dest)).joint_outcomes
    def p(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype,flags=('C_CONTIGUOUS','ALIGNED'))
    fn.argtypes=[ct.c_int]*3+[p(k)for k in (np.uintp,np.int32,np.uint16,np.uint16,np.float64,np.int16,np.uint8)]
    fn.restype=ct.c_int
    FN=fn
    return dict(**info,binary=hashfile(dest))


def tag(d):
    return 'everywhere-joint-'+d


def spec(d):
    return dict(dataset=d,authorization=AUTH,index=g.check(),columns=list(draw.FIELDS),
        reference=list(REF),bits='big, 2000 draws excluding observed',block=BLOCK,
        compiler=prepare(),files={k:hashfile(g.HERE/k)for k in FILES},parents={k:hashfile(run_dir(k)/'accepted.json')
           for k in (g.tag(d),boot.tag(d),'tri-frontier-paired-'+d)})


def reference(v):
    host=[i for i,k in enumerate(REF)if k not in ('DINO192','PC_MAP_1','PC_MAP_5')]
    require(len(host)==21 and len(REF)==24,'host')
    full=draw.extrema(v,np.arange(24))
    partial=draw.extrema(v,host)
    targets=[np.vstack((f,a,b))for f,a,b in zip(v,full,partial,strict=True)]
    if len(targets)==1:
        targets=[np.zeros((26,2001)),np.zeros((26,2001)),*targets]
    out=tuple(np.ascontiguousarray(val,dtype)for val,dtype in zip(targets,(np.uint16,np.uint16,np.float64),strict=True))
    require(all(val.shape==(26,2001)and np.array_equal(val,term)for val,term in
            zip(out,targets,strict=True)),'reference packing')
    return out


def expand_ptr(tables):
    """Each address is taken from a validated, live and read-only contiguous NPY array."""
    pointers=[]
    for table in tables:
        addresses=[]
        for block in table:
            require(block.shape[1]==2001 and block.flags.c_contiguous and block.flags.aligned and
               block.dtype==(np.float64 if len(tables)==1 else np.uint32),'pointer layout')
            addresses.append(block.ctypes.data+np.arange(len(block),dtype=np.uintp)*block.strides[0])
        pointers.append(np.concatenate(addresses))
    return pointers


def gather(tables,ids,den):
    slices=[]
    for table,cols in zip(tables,ids,strict=True):
        slices.append(np.stack([table[k//boot.WIDTH][k%boot.WIDTH]for k in cols]))
    if len(tables)==1:
        return (slices[0],)
    x=np.stack(slices)
    return (np.sum(x&255,axis=0,dtype=np.int32),np.sum((x>>8)&255,axis=0,dtype=np.int32),
            np.sum((x>>16)/den[:,None,:],axis=0)/len(tables))


def evaluate(ids,pointers,den,refs):
    n=ids.shape[1]
    raw=np.empty((n,30),dtype=np.int16)
    mask=np.empty((n,250),np.uint8)
    require(all(col.dtype.kind=='u' for col in ids),'nonnegative index')
    addr=np.column_stack([p[col]for p,col in zip(pointers,ids,strict=True)])
    require(FN is not None and den.shape==(len(pointers),2001) and
        addr.shape==(n,len(pointers)) and all(x.shape==(26,2001)for x in refs),'joint layout')
    status=FN(n,len(pointers),int(len(pointers)==1),addr,den,*refs,raw,mask)
    require(status==0,'joint kernel '+str(status))
    each=raw[:,:24]
    counts=np.column_stack((raw[:,24:26],each[:,REF.index('AP192')],raw[:,26:30],each.min(1)))
    require(np.all(counts[:,0]<=counts[:,1])and np.all(counts[:,0]<=counts[:,-1])
          and np.array_equal(np.unpackbits(mask,axis=1).sum(1),counts[:,0]),'joint acceptance')
    return dict(counts=counts,against=each.copy(),mask=mask)


def one(job):
    start=time.process_time()
    a,b=job
    tables,den,index,owners,ptr,refs,raw,folder,stamp,verify=CTX
    dest=folder/'tiles'/f'{a:08d}'
    path=dest/'accepted.json'
    meta=dict(stamp=stamp,first=a,stop=b)
    if not verify and path.exists():
        rec=load(path)
        require(rec['spec']==meta,'tile restart')
        draw.reopen(dest,rec['files'])
    else:
        ids=index[:,len(REF)+owners[a:b]]
        x=evaluate(ids,ptr,den,refs)
        pos=np.unique(np.array([0,(b-a)//2,b-a-1]))
        validate=draw.compare_all(gather(tables,ids[:,pos],den),raw,REF)
        require(all(np.array_equal(x[k][pos],w)for k,w in zip(('counts','against','mask'),validate,strict=True)),
                 'comparison with Python')
        files=draw.publish(dest,x,verify)
        s.rs.fixed(path,dict(spec=meta,files=files),verify)
    return str(a),hashfile(path),time.process_time()-start


def sizes(n):
    return [(a,min(a+BLOCK,n))for a in range(0,n,BLOCK)]


def read(d,requested=('counts','against')):
    folder=run_dir(tag(d))
    rec=load(folder/'accepted.json')
    require(rec['spec']==spec(d)and rec['run']==folder.name and rec['config']==hashfile(folder/'config.json'),
            'source binding')
    n=rec['unique']
    tasks=sizes(n)
    require(len(tasks)==len(rec['tiles']),'full paired grid')
    out={}
    for a,b in tasks:
        base=folder/'tiles'/f'{a:08d}'
        mark=load(base/'accepted.json')
        require(rec['tiles'][str(a)]==hashfile(base/'accepted.json')and
              mark['spec']==dict(stamp=digest(rec['spec']),first=a,stop=b),'joint tile')
        for k,v in draw.reopen(base,{k:mark['files'][k]for k in requested}).items():
            if k not in out:
                out[k]=np.empty((n,v.shape[1]),v.dtype)
            out[k][a:b]=v
    return rec,out


def run(d,workers,verify):
    global CTX
    start=time.time()
    inputs=spec(d)
    stamp=digest(inputs)
    rec,x=g.read_index(d,['index','owners'])
    count=sum(len(range(0,n,boot.WIDTH))for n in rec['shapes'])
    current,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    needed=count+256
    if current<needed:
        resource.setrlimit(resource.RLIMIT_NOFILE,(needed,hard))
    tables,den=boot.read(d)
    idx=x['index']
    owners=x['owners']
    ptr=expand_ptr(tables)
    raw=gather(tables,idx[:,:len(REF)],den)
    old=draw.reference(d,REF)
    require(all(np.array_equal(v,old[k].T)for v,k in zip(raw,([4]if d==t.K else [0,1,3]),strict=True)),
            'original draw comparison')
    require(np.array_equal(np.asarray([len(v)for v in ptr]),rec['shapes']) and
           len(owners)==rec['distinct']and np.all(owners>=0)and owners.max()<g.TOTAL,'reference indexes')
    controls=reference(raw)
    folder=run_dir(tag(d))if verify else allocate(tag(d),[run_dir(k).name for k in inputs['parents']],
                  dataset=d,stamp=stamp)
    print('ready',d,len(owners),len(tables),count,time.time()-start,flush=True)
    CTX=tables,den,idx,owners,ptr,controls,raw,folder,stamp,verify
    tasks=sizes(len(owners))
    proofs={}
    cpu=0.
    try:
        for j,(k,value,dt)in enumerate(draw.pool_map(one,tasks,workers),1):
            proofs[k]=value
            cpu+=dt
            if j<=3 or j%25==0 or j==len(tasks):
                print('tile',d,j,len(tasks),round(cpu,1),round(time.time()-start,1),flush=True)
    finally:
        CTX=None
    require(inputs==spec(d) and len(proofs)==len(tasks),'source coverage')
    s.rs.fixed(folder/'accepted.json',dict(spec=inputs,unique=len(owners),run=folder.name,
          config=hashfile(folder/'config.json'),tiles=proofs),verify)
    print('accepted',d,verify,stamp,round(time.time()-start,1),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('dataset',choices=DS)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']==''and 1<=args.workers<=24,'CPU only')
    g.install()
    with (ROOT/('joint-'+args.dataset+'.lock')).open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.dataset,args.workers,args.verify)
