"""P35 matched counterfactuals, compressed by bit-identical local calibration and test scores."""
from argparse import ArgumentParser
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import os,time
import numpy as np
import sp_positions as pos
from sp_positions import (s,DS,REF,R,ROOT,HERE,AUTH,LABELS,TRIPLES,COLUMNS,fold,draw,prior,h,pp,
      run_dir,require,load,digest,hashfile,install,allocate,keyset,checked_csv)

LOCK=ROOT/'index.json'
FILES=('sp_index.py','test_sp_index.py','../signal_range/sr_index.py','../threshold_surface/su_index.py',
       '../centering/center.py','../operations/axis_fold.py','../operations/axis_draw.py',
       '../concentration/cp_replay.py','../authority.py','../../statistics6.py')
WIN=('ST','A5_side_1','A5_side_3','A5_side_5')
BACKGROUND=(2,6)
ADJUST=tuple((TRIPLES[k][0],TRIPLES[k][j])for k in BACKGROUND for j in (1,2)) + (
    (WIN[0],WIN[2]),(WIN[3],WIN[2]))
NR=len(LABELS)


def tag(d):
    return 'structure-index-'+d


def spec():
    return dict(files={k:hashfile(HERE/k)for k in FILES},columns=list(COLUMNS),
                centers=list(map(list,ADJUST)),formula='base + (mean[chosen]-mean[base])',
                phases=['cal','test'],roles=list(LABELS),paths=hashfile(run_dir(pos.TAG)/'accepted.json'),
                normal=hashfile(run_dir(s.NORMAL)/'accepted.json'),dependencies={d:
                    hashfile(run_dir(prior.tag(d))/'accepted.json')for d in DS},authorization=AUTH)


def check():
    old=load(LOCK)
    require(old['spec']==spec()and old['stamp']==digest(old['spec']),'P35 source drift')
    return old['stamp']


def mapping(line):
    low,up,b=TRIPLES[int(line)]
    require(line in BACKGROUND and b==WIN[2],'matched B')
    def projected(origin,target):
        return len(COLUMNS)+ADJUST.index((origin,target))
    l,u,y=[COLUMNS.index(x)for x in (low,up,b)]
    st,one,three,five=[COLUMNS.index(x)for x in WIN]
    require(y==three,'3x3')
    W=(l,u,y)
    fixed=(W,(l,u,l),(l,l,y),(l,u,u),(l,y,y),(l,y,u),(l,u,st),(l,u,one),(l,u,five),
           (l,l,l),(u,u,u),(y,y,y),(l,projected(low,up),projected(low,b)),
           (l,u,projected(WIN[0],b)),(l,u,projected(WIN[3],b)))
    cal=fixed+(W,fixed[6],W,fixed[8])
    test=fixed+(fixed[6],W,fixed[8],W)
    require(len(cal)==len(test)==NR==19,'role count')
    return np.array((cal,test),np.uint8)


@lru_cache(maxsize=1)
def normal():
    return s.library()


def library(d):
    c,t,seq,parts,_,_=prior.library(d,signals=False)
    result=[]
    support=normal()
    for part in parts:
        mean=support[d,part.category][0].mean(0)
        shifted=[]
        for origin,target in ADJUST:
            delta=mean[s.STATIC.index(target)]-mean[s.STATIC.index(origin)]
            shifted.append(part.values[:,COLUMNS.index(origin)]+delta)
        v=np.column_stack((part.values,*shifted))
        require(np.isfinite(v).all() and v.dtype==np.float64 and np.array_equal(
                v[:,:len(COLUMNS)].view(np.uint64),part.values.view(np.uint64)),'P35 controls and means')
        result.append(replace(part,values=np.ascontiguousarray(v),reps=fold.canonical(v),table={}))
    return c,t,seq,result


def bytes_for(x,seq):
    """Select original global image columns in the product's ID-sorted order."""
    byte,bit=np.divmod(seq,8)
    packed=x['mask']
    relevant,back=np.unique(byte,return_inverse=True)
    # Return product-local keys and the inverse byte order. Do not let other products affect grouping.
    flags=(128>>bit).astype(np.uint8)
    keep=np.zeros(len(relevant),np.uint8)
    np.bitwise_or.at(keep,back,flags)
    return relevant,back,flags,keep


def local_paths(x,seq):
    relevant,back,flags,keep=bytes_for(x,seq)
    ids=np.empty(len(x['line']),np.uint32)
    codes={}
    for start in range(0,len(ids),4096):
        stop=min(start+4096,len(ids))
        masks=(x['mask'][start:stop][:,:,relevant]&keep).copy(order='C')
        for j,mask in enumerate(masks):
            key=(int(x['line'][start+j]),mask.tobytes())
            ids[start+j]=codes.setdefault(key,len(codes))
    line=np.array([key for key,_ in codes],np.int16)
    buf=np.frombuffer(b''.join(k for _,k in codes),np.uint8).reshape(len(codes),2,-1)
    branch=np.empty((len(codes),len(seq)),np.uint8)
    for first in range(0,len(codes),2048):
        high,up=((buf[first:first+2048,:,back]&flags)>0).transpose((1,0,2))
        require(np.all(high>=up),'subset')
        branch[first:first+2048]=np.where(up,1,np.where(high,2,0))
    return ids,line,branch


def product(part,x,offset):
    reuses,line,branch=local_paths(x,part.seq+offset)
    ids=np.empty((len(line),NR),np.uint32)
    mapping_by_line={k:mapping(k)for k in BACKGROUND}
    cols=np.arange(len(part.seq))
    phase=(cols>=part.n).astype(np.int32)
    refs=np.array([part.register(v)for v in part.reps[:len(REF)]],np.uint32)
    for key in BACKGROUND:
        ids0=np.flatnonzero(line==key)
        maps=mapping_by_line[key]
        for first in range(0,len(ids0),128):
            ii=ids0[first:first+128]
            chosen=maps[phase[None,None,:],np.arange(NR)[None,:,None],branch[ii,None,:]]
            packets=part.reps[chosen,cols]
            require(np.array_equal(part.values[cols,chosen].view(np.uint64),
                                  part.values[cols,packets].view(np.uint64)),'P35 FP64 equivalence')
            for j,a in enumerate(packets):
                ids[ii[j]]=[part.register(v)for v in a]
    table=part.codes()
    require(table.dtype==np.uint8,'P35 score alphabet')
    return refs,ids[reuses],table,len(line)


def seal(verify):
    paths,x=pos.read(('owner','line','ends'))
    require(len(x['owner'])==paths['paths'] and x['ends'][-1]==16399,'P35 population')
    v=spec()
    s.rs.fixed(LOCK,dict(spec=v,stamp=digest(v)),verify)
    print('signed P35',check(),len(x['owner']),flush=True)


def build(d,verify):
    start=time.monotonic()
    stamp=check()
    paths,x=pos.read(('owner','line','ends','mask','loc'))
    old=load(run_dir(prior.tag(d))/'accepted.json')
    c,t,seq,parts=library(d)
    require(old['cal']==c.sha256 and old['test']==t.sha256 and [v.category for v in parts]==old['categories'],
            'P37 order and original controls')
    folder=run_dir(tag(d))if verify else allocate(tag(d),
        [paths['run'],old['run'],run_dir(s.NORMAL).name],stamp=stamp,dataset=d)
    hashes={}
    def save(k,v):
        hashes[k]=s.rs.stable_array(folder/(k+'.npy'),v,verify)
    ind=2*DS.index(d)
    offset=0 if not ind else int(x['ends'][ind-1])
    require(len(c.samples)==x['ends'][ind]-offset and len(t.samples)==x['ends'][ind+1]-x['ends'][ind],
            'P35 local offsets')
    n=paths['paths']
    index=np.empty((len(parts),len(REF)+n*NR),np.uint32)
    sizes=[]; actions=[]
    for k,part in enumerate(parts):
        ref,result,table,m=product(part,x,offset)
        index[k,:len(REF)]=ref
        index[k,len(REF):]=result.ravel()
        save('code%02d'%k,table)
        sizes.append(len(table))
        actions.append(m)
        del table
        part.table.clear()
        print('product',d,part.category,m,sizes[-1],round(time.monotonic()-start,1),flush=True)
    save('index',index)
    record=dict(stamp=stamp,run=folder.name,config=hashfile(folder/'config.json'),dataset=d,
                cal=c.sha256,test=t.sha256,categories=[part.category for part in parts],paths=n,
                roles=list(LABELS),shapes=sizes,actions=actions,files=hashes)
    require(stamp==check(),'P35 source changed')
    s.rs.fixed(folder/'accepted.json',record,verify)
    print('accepted',d,verify,sum(sizes),round(time.monotonic()-start,2),flush=True)


def read_index(d,fields=None):
    folder=run_dir(tag(d))
    row=load(folder/'accepted.json')
    require(row['stamp']==check()and row['dataset']==d and row['roles']==list(LABELS)
        and row['run']==folder.name and row['config']==hashfile(folder/'config.json'),'P35 index')
    return row,draw.reopen(folder,{k:row['files'][k]for k in (row['files'] if fields is None else fields)})


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=['seal',*DS])
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU')
    install()
    if args.action=='seal':
        seal(args.verify)
    else:
        build(args.action,args.verify)
