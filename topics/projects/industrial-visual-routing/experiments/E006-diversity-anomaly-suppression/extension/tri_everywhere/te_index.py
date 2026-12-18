"""P33 index of every P29 full point. Exact FP64 comparisons are local to each product."""
from argparse import ArgumentParser
import fcntl
import os
from pathlib import Path
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'three_actions'),str(HERE.parent/'operations')]
import tri_collect as tc
import tri_data as t
from tri_data import (require,install,s,cd,cm,keyset,load,run_dir,hashfile,digest,DS,REF)
import axis_fold as fold
import axis_draw as draw
from authority import AUTH,allocate
from statistics6 import _prepare

ROOT=t.R/'extension/tri_everywhere'
LOCK=ROOT/'index.json'
KEYS=tuple(t.keyname(i,j)for i,j in t.KEYS)
COLUMNS=tuple(dict.fromkeys((*REF,*t.CHOICES)))
ACTIONS=np.asarray([[COLUMNS.index(k)for k in row]for row in t.TRIPLES],np.int32)
SIDES=np.vstack((ACTIONS,ACTIONS[:,[0,2,1]]))
TOTAL=12848475
SEGS=73133
FILES=('PLAN.md','te_index.py','test_te_index.py','../three_actions/tri_data.py','../three_actions/tri_select.py',
       '../three_actions/tri_collect.py','../concentration/cp_replay.py','../gate_limits/rebuild.py',
       '../operations/axis_fold.py','../operations/axis_draw.py','../operations/control.py',
       '../authority.py','../../statistics6.py')
SOURCE=(t.TAG,cd.TAG)
require(KEYS==tc.KEYS and len(COLUMNS)<256 and len(SIDES)==23580 and len(REF)==fold.NREF,'axis layout')


def tag(d):
    return 'everywhere-index-'+d


def spec():
    return dict(files={k:hashfile(HERE/k)for k in FILES},parents={k:hashfile(run_dir(k)/'accepted.json')
       for k in SOURCE},grid=hashfile(tc.ROOTDIR/'accepted.json'),order=list(KEYS),
       target='spare_iso_omit',labels=list(COLUMNS),points=TOTAL,intervals=SEGS,actions=digest(SIDES.tolist()),
       authorization=AUTH)


def check():
    rec=load(LOCK)
    require(rec['stamp']==digest(spec())==digest(rec['spec']),'index seal')
    return rec['stamp']


def seal(verify):
    parent=tc.check()
    require(parent['columns']['counts'][tc.PANEL.index('spare_iso_omit')]==TOTAL,'P29 states')
    design=spec()
    s.rs.fixed(LOCK,dict(spec=design,stamp=digest(design)),verify)
    print('index signed',check(),flush=True)


def library(d):
    rows,maps=[],[]
    from cp_replay import read
    folder=run_dir(cd.TAG)
    rec=load(folder/'inputs.json')
    require(hashfile(folder/'inputs.json')==load(folder/'accepted.json')['inputs']
       and hashfile(folder/'inputs.npz')==rec['indicators'],'visual evidence')
    with np.load(folder/'inputs.npz',allow_pickle=False)as f:
        for phase in ('cal','test'):
            q,_,scores=read(d,phase)
            prefix=phase+'-'+d
            require(keyset(q)==rec['order'][prefix]and set(COLUMNS)<=set(scores),'FP64 row order')
            x=np.stack([scores[a]for a in COLUMNS],1)
            v=_prepare(d,phase,q,x,COLUMNS,{})
            seq=np.argsort([r['id']for r in q],kind='stable')
            require(np.array_equal(v.scores,x[seq]),'sorted FP64')
            trigger=f[prefix+'-trigger']
            concentration=f[prefix+'-values']
            require(trigger.shape==(len(t.NAMES),len(q))and trigger.dtype==np.bool_ and
                concentration.shape==(len(q),len(cm.NAMES)),'gate shape')
            rows.append(v)
            maps.append((seq,trigger,concentration))
    cal,test=rows
    require(not (cal.groups&test.groups or cal.ids&test.ids) and cal.products.keys()==test.products.keys(),
         'split integrity')
    (a,h,z),(b,g,y)=maps
    order=[a,b+len(cal.samples)]
    parts=fold.products(cal,test,order)
    return cal,test,order,parts,np.column_stack((h,g)),np.row_stack((z,y))


def spans(parent,key):
    path=tc.ROOTDIR/(key+'.npz')
    require(hashfile(path)==parent['grid'][key]['files'],'P29 indexed panel')
    with np.load(path,allow_pickle=False)as f:
        z=f['z']
        cuts=f['cuts']
        which=tc.PANEL.index('spare_iso_omit')
        r=cuts[cuts[:,1]==which][:,[0,2,3]].astype(np.int32)
        width=r[:,2]-r[:,1]+1
        require(np.all(width>0)and np.all(r[:,1]>=0)and np.all(r[:,2]<len(z)) and
            np.array_equal(np.bincount(r[:,0],weights=width,minlength=len(SIDES)),f['counts'][:,which])
            and np.isposinf(z[-1])and np.all(z[:-1]<z[1:]),'closed intervals')
        return z,r


def expand(spans):
    width=spans[:,2]-spans[:,1]+1
    ends=np.cumsum(width,dtype=np.int64)
    starts=ends-width
    state=np.arange(int(ends[-1]),dtype=np.int32)+np.repeat(spans[:,1]-starts,width).astype(np.int32)
    line=np.repeat(spans[:,0],width)
    return line,state


def register(part,h,cp,u,groups,actions,out):
    """H outside uses L, inside uses upper for CP >= u, other otherwise."""
    chosen=h[part.seq]
    v=cp[part.seq]
    ordered=np.sort(v[chosen])
    local=np.searchsorted(ordered,u,side='left')
    true=part.reps
    for line,a,b in groups:
        l,x,y=actions[line]
        low=np.where(chosen,true[y],true[l])
        high=np.where(chosen,true[x],true[l])
        changes=np.r_[a,a+1+np.flatnonzero(local[a+1:b]!=local[a:b-1])]
        stop=np.r_[changes[1:],b]
        ids=np.empty(len(changes),np.uint32)
        for left in range(0,len(changes),256):
            z=changes[left:left+256]
            values=np.where(v[None,:]>=u[z,None],high[None,:],low[None,:])
            ids[left:left+len(z)]=[part.register(row)for row in values]
        out[a:b]=np.repeat(ids,stop-changes)


def recover(part,codes,cols,h,v,u,gates):
    full=np.where(h[part.seq][None,:],np.where(v[part.seq][None,:]>=u[:,None],
            gates[:,1,None],gates[:,2,None]),gates[:,0,None])
    expected=part.values[np.arange(len(part.seq)),full]
    actual=part.recover(codes[cols]).T
    require(np.array_equal(actual.view(np.uint64),expected.view(np.uint64)),'direct gate replay')


def build(d,verify):
    parent=tc.check()
    stamp=check()
    start=time.time()
    path=run_dir(tag(d))if verify else allocate(tag(d),[run_dir(k).name for k in SOURCE],dataset=d,stamp=stamp)
    cal,test,order,parts,trigger,values=library(d)
    index=np.empty((len(parts),len(REF)+TOTAL),np.uint32)
    for i,part in enumerate(parts):
        index[i,:len(REF)]=[part.register(x)for x in part.reps[:len(REF)]]
    offsets=[0]
    samples=[]
    runs=0
    for j,key in enumerate(KEYS):
        axis,r=spans(parent,key)
        a=offsets[-1]
        if not len(r):
            offsets.append(a)
            continue
        runs+=len(r)
        line,state=expand(r)
        end=a+len(line)
        offsets.append(end)
        g,w=t.KEYS[j]
        h=trigger[g]
        cp=values[:,w]
        u=axis[state]
        groups=fold.runs(line)
        pos=np.unique(np.linspace(0,len(line)-1,5,dtype=int))
        for i,part in enumerate(parts):
            local=index[i,len(REF)+a:len(REF)+end]
            register(part,h,cp,u,groups,SIDES,local)
            samples.append((i,g,w,local[pos].copy(),u[pos],SIDES[line[pos]]))
        print('indexed',d,key,len(r),end,[len(v.table)for v in parts],round(time.time()-start,1),flush=True)
    require(offsets[-1]==TOTAL and runs==SEGS,'all P29 sites')
    hashes=draw.publish(path,dict(index=index,offsets=np.asarray(offsets,np.int64)),verify)
    local=[]
    for i,part in enumerate(parts):
        codes=part.codes()
        for k,g,w,cols,u,gates in samples:
            if k==i:
                recover(part,codes,cols,trigger[g],values[:,w],u,gates)
        require(index[i].max()+1==len(codes),'codebook')
        hashes['code%02d'%i]=s.rs.stable_array(path/('code%02d.npy'%i),codes,verify)
        local.append(len(codes))
        part.table.clear()
    valid,slots=fold.reduce_columns(index[:,len(REF):])
    hashes.update(draw.publish(path,dict(owners=valid,slots=slots),verify))
    info=dict(stamp=stamp,dataset=d,run=path.name,config=hashfile(path/'config.json'),cal=cal.sha256,
          test=test.sha256,categories=list(test.products),shapes=local,distinct=len(valid),files=hashes)
    require(stamp==check(),'index source')
    s.rs.fixed(path/'accepted.json',info,verify)
    print('verified',d,verify,sum(local),len(valid),round(time.time()-start,2),flush=True)


def read_index(d,fields=None):
    path=run_dir(tag(d))
    rec=load(path/'accepted.json')
    require(rec['dataset']==d and rec['stamp']==check()and rec['run']==path.name and
        rec['config']==hashfile(path/'config.json'),'index metadata')
    out=draw.reopen(path,{k:rec['files'][k]for k in(fields or rec['files'])})
    return rec,out


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=['seal',*DS])
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    install()
    ROOT.mkdir(exist_ok=True,parents=True)
    with (ROOT/(args.action+'.lock')).open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal(args.verify)if args.action=='seal'else build(args.action,args.verify)
