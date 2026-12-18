"""P29c exact 4- and 7-coordinate maxima and constructive dominance witnesses."""
from argparse import ArgumentParser
from contextlib import contextmanager
import ctypes
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import tf_extract as ex
from tf_extract import td,DS,V,M,K,KEYS,require,hashfile,load,read,TOTAL

HERE=Path(__file__).resolve().parent
ROOT=ex.DEST.parent
DEST=ROOT/'maxima'
OUT=HERE/'results'
BASE=tuple(('VisA_micro','VisA_fp','MVTec_micro','MVTec_fp','VisA_auc','MVTec_auc','KSDD2_ap'))
FLAGS=('drop_fp','drop_both','full_U_W2','full_all','drop_all','inside','control','single_factor')
NAMES=('alarm','within_alarm','joint')
BASIS=10**12
COMPILE=('g++','-std=c++17','-O3','-shared','-fPIC','-Wall','-Wextra','-Werror')
SOURCES=('skyline.cpp','tf_skyline.py','test_tf_skyline.py','tf_extract.py','PLAN.md')


@contextmanager
def native():
    with TemporaryDirectory(prefix='vtc-e006-p29c-',dir='/tmp')as folder:
        lib=Path(folder)/'skyline.so'
        subprocess.run([*COMPILE,str(HERE/'skyline.cpp'),'-o',str(lib)],check=True)
        dll=ctypes.CDLL(str(lib))
        i=ctypes.c_int32
        ix=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        data=np.ctypeslib.ndpointer(dtype=np.int64,ndim=2,flags='C_CONTIGUOUS')
        dll.order7.argtypes=[data,i,ix]
        dll.order7.restype=None
        dll.maxima.argtypes=[data,ix,i,ix]
        dll.maxima.restype=ctypes.c_int
        dll.antichain.argtypes=[data,ix,i,i]
        dll.antichain.restype=ctypes.c_int
        yield dll


def order(data,dll):
    require(data.ndim==2 and data.shape[1]==7 and len(data)<2**31,'bounds')
    ix=np.empty(len(data),np.int32)
    dll.order7(data,len(data),ix)
    return ix


def witness(data,ix,key,column,dom):
    pos=np.flatnonzero(dom>=0)
    require(np.isin(dom[pos],ix,kind='table').all(),'witness in group')
    for start in range(0,len(pos),120000):
        sl=pos[start:start+120000]
        a=data[dom[sl]]
        b=data[ix[sl]]
        if column==2:
            require(np.array_equal(a[:,:4],b[:,:4]),'local group')
        n=4 if column==1 else 7
        require(np.all(a[:,:n]>=b[:,:n]) and np.all(np.any(a[:,:n]>b[:,:n],axis=1)),
                     'witness '+key)


def solve(data,ix,dll):
    out=np.empty((len(ix),4),np.int32)
    require(dll.maxima(data,ix,len(ix),out)==0,'descending order')
    primary=ix==out[:,0]
    first=np.ones(len(ix),bool)
    for a in range(0,len(ix),120000):
        b=min(len(ix),a+120000)
        v=data[ix[a:b]]
        require(np.array_equal(v,data[out[a:b,0]]),'readout tie')
        first[max(a,1):b]=np.any(data[ix[max(0,a-1):b-1],:4]!=v[int(a==0):,:4],axis=1)
    require(np.all(primary[first]),'first within group')
    for column,key in enumerate(NAMES,1):
        dom=out[:,column]
        witness(data,ix,key,column,dom)
        undominated=ix[(dom<0)&(first if column==1 else primary)]
        require(dll.antichain(data,undominated,len(undominated),column)==0,'maxima '+key)
    require(np.all((out[:,2]<0)|(out[:,3]>=0)) and
            np.all((out[:,1]>=0)|(out[:,2]>=0)|(out[:,3]<0)),'joint maxima consistency')
    return out,first


def matrix(record):
    arr=np.empty((TOTAL,7),np.int64)
    code=np.empty(TOTAL,np.int64)
    flags={k:np.empty(TOTAL,bool)for k in (*FLAGS,'two','three','four')}
    bounds=[0]
    fields=('code','actions','over_W2B',*FLAGS,V+'_counts',M+'_counts',*(d+'_rank'for d in DS))
    for i,k in enumerate(KEYS):
        block=read(k,record,fields)
        a=bounds[-1]
        b=a+len(block['code'])
        bounds.append(b)
        code[a:b]=block['code']
        for f in FLAGS:
            flags[f][a:b]=block[f]
        for n,role in enumerate(('two','three'),2):
            flags[role][a:b]=block['actions']==n
        flags['four'][a:b]=block['over_W2B']==1
        for j,d in enumerate((V,M)):
            arr[a:b,2*j:2*j+2]=block[d+'_counts'][:,:2]
            arr[a:b,2*j+1]*=-1
        vals=np.column_stack([block[d+'_rank'][:,int(d==K)]for d in DS])
        require(((vals>=0)&(vals<=1)).all(),'ranks')
        arr[a:b,4:]=np.rint(vals*BASIS).astype(np.int64)
        if (i+1)%25==0:
            print('loaded',i+1,b,flush=True)
    require(b==TOTAL and flags['two'].sum()+flags['three'].sum()==TOTAL and
        flags['four'].sum()==1315 and flags['drop_both'].sum()==389856,'census')
    return arr,code,flags,np.asarray(bounds,dtype=np.int32)


def groups(flags):
    yield 'all',None
    for key in ('drop_both','two','three','control','single_factor','full_all','four'):
        yield key,flags[key]
    yield 'own_multiple',~(flags['single_factor']|flags['control'])
    yield 'own_three',flags['three']&~flags['control']
    yield 'own_three_drop',flags['three']&~flags['control']&flags['drop_both']


def contract():
    return dict(extract=hashfile(ex.DEST/'accepted.json'),code={k:hashfile(HERE/k)for k in SOURCES},
                build=list(COMPILE),compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
                titles=list(BASE),orientation=[1,-1,1,-1,1,1,1],basis=BASIS,methods=list(NAMES),
                order=list(KEYS),slots=['representative','alarm_witness','within_alarm_witness','joint_witness'])


def points(v):
    return dict(zip(BASE,[int(v[0]),int(-v[1]),int(v[2]),int(-v[3]),*(float(k/BASIS)for k in v[4:])],strict=True))


def summary(title,data,code,ix,first,out,flags):
    selectors=dict(total=np.ones(len(ix),bool),**{k:out[:,j]<0 for j,k in enumerate(NAMES,1)})
    counts=[]
    bucket=np.cumsum(first,dtype=np.int32)
    for label,x in selectors.items():
        idx=ix[x]
        keys=bucket[x]
        n=int(bool(len(keys)))+np.count_nonzero(keys[1:]!=keys[:-1])
        record=dict(group=title,comparison=label,states=len(idx),assignments=len(np.unique(code[idx])),
                    readouts=np.count_nonzero(ix[x]==out[x,0]),alarms=n)
        if len(idx):
            lo,hi=data[idx].min(0),data[idx].max(0)
            # Oriented ranges: best is high in each coordinate, including negative FP.
            for h,u in (('best',hi),('worst',lo)):
                record.update({key+'_'+h:val for key,val in points(u).items()})
        else:
            record.update({key+'_'+h:'' for h in ('best','worst')for key in BASE})
        record.update({k:np.count_nonzero(v[idx])for k,v in flags.items()})
        counts.append(record)
    if title=='all':
        require(counts[0]['assignments']==ex.UNIQUE,'distinct assignments')
    return counts


def check():
    rec=load(DEST/'accepted.json')
    require(rec['config']==contract()and hashfile(OUT/'maxima.csv')==rec['summary']['sha256']
         and hashfile(DEST/'positions.npz')==rec['positions'],'maxima sources')
    return rec


def result(name,rec):
    where=DEST/(name+'.npz')
    require(hashfile(where)==rec['groups'][name],'maxima data')
    with np.load(where,allow_pickle=False)as f:
        return f['ix'],f['comparisons']


def run(verify):
    td.install()
    start=time.time()
    ref=ex.check()
    design=contract()
    data,code,flags,bounds=matrix(ref)
    print('matrix',len(data),time.time()-start,flush=True)
    fp=td.p.compress(DEST/'positions.npz',dict(bounds=bounds),verify)
    docs={}
    records=[]
    with native()as dll:
        ordered=order(data,dll)
        print('ordered',len(data),round(time.time()-start,1),flush=True)
        for group,select in groups(flags):
            ix=ordered if select is None else ordered[select[ordered]]
            out,first=solve(data,ix,dll)
            batch=summary(group,data,code,ix,first,out,flags)
            records.extend(batch)
            docs[group]=td.p.compress(DEST/(group+'.npz'),dict(ix=ix,comparisons=out),verify)
            print(group,[(v['states'],v['assignments'],v['readouts'],v['alarms'])for v in batch],
                  round(time.time()-start,1),flush=True)
    overview=td.checked_csv(OUT/'maxima.csv',records,verify)
    require(contract()==design,'unchanged')
    td.s.rs.fixed(DEST/'accepted.json',dict(config=design,positions=fp,summary=overview,groups=docs),verify)
    print('accepted',verify,round(time.time()-start,1),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    run(parser.parse_args().verify)
