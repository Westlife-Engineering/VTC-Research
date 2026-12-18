"""Collect all P29 transitions and remove duplicate assignments for W-only criteria."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import multiprocessing as mp
import time
import numpy as np

import tri_select as ts
import tri_identify as ident
import tri_engine as te
from tri_data import (DS,V,M,K,REF,TOL,require,load,digest,keyset,hashfile,cd,cm,run_dir,OUT,ROOT,
                      TAG,HERE,TRIPLES,CHUNKS,p,s,install,checked_csv,NAMES,COUNT,IDS,ev,AUTH,cp)
from tri_select import run
from tri_identify import KEYS
from common6 import sha

PANEL=te.PANEL
COLUMNS=len(PANEL)
BASE=tuple((*te.ORIGINAL,'drop_fp','drop_both'))
TRACK=('spare_iso_omit','drop_fp','drop_both',*te.EXTRA[2:])
ROOTDIR=ROOT/'panels'
BIND=('tri_identify.py','test_tri_identify.py','tri_collect.py','tri_select.py',
      '../concentration/cp_masks.py','../operations/control.py')
FIRST=2*COUNT
POOL=None


def validation():
    stamp=run.check()
    base,meta,grid=ts.read_parent(stamp,'complete')
    require(set(grid['grid'])==set(KEYS)and sum(1 for k in KEYS if k.startswith('H13'))==9,
            '117 signed cells')
    return stamp,base,grid


def spec(stamp):
    return dict(stamp=stamp,authorization=AUTH,scan=hashfile(run_dir(TAG)/'accepted.json'),
           scripts={k:hashfile(HERE/k)for k in BIND},masks=hashfile(ident.m.DEST/'accepted.json'),
           order=list(KEYS),panels=list(PANEL),controls=list(REF),columns=list(TRACK),invariant=list(BASE),
           sides=list(ts.td.LABEL),trials=COUNT)


def block(folder,stamp,a,b,ah,receipt,m):
    doc,signature=ts.receipt_for(folder,stamp,a,b,ah,receipt)
    n=b-a
    with ts.open_piece(folder,a,doc)as f:
        cnt,runs,cuts,ct,hist,fail=[f[k]for k in ('counts','runs','spans','control','histogram','failed')]
    require(cnt.shape==runs.shape==(2*n,COLUMNS)and ct.shape==(2*n,24)and hist.shape==(2*n,25)
         and fail.shape==(2*n,27)and np.all(hist.sum(1)==m)and np.array_equal(ct.sum(1),hist@np.arange(25))
         and np.array_equal(hist[:,24],cnt[:,te.RAW])and np.all(fail<=cnt[:,te.RAW,None])
         and np.all(ct>=cnt[:,te.RAW,None]),'P29 contingency')
    require(all(int(x)==doc['stats'][k]for k,x in zip(PANEL,cnt.sum(0),strict=True)),
            'block signed successes')
    cuts[:,0]=a+cuts[:,0]%n+(cuts[:,0]//n)*COUNT
    pos=np.r_[a:b,a+COUNT:b+COUNT]
    return doc,pos,(cnt,runs,ct,hist,fail),cuts


def cells(stamp,base,scan,key,lookup,cols):
    folder,ah,axis,cell=ts.axes(base,stamp,key,scan)
    gid,ids,used,_=lookup
    z=axis['joint']
    m=len(z)
    require(np.array_equal(axis['used'],used)and
            np.array_equal(z,np.unique(np.concatenate([axis[d]for d in DS])))and
            np.isposinf(z[-1])and np.array_equal(axis['inside'],20*np.minimum(used,used[0,0]-used)>=used[0,0]),
            'P28 mask comparison')
    domain=np.zeros(FIRST,np.int32)
    slabs=[np.zeros((FIRST,i),np.int32)for i in (COLUMNS,COLUMNS,24,25,27)]
    pieces=[]
    total=Counter()
    for a,b in CHUNKS:
        doc,ix,fields,cut=block(folder,stamp,a,b,ah,cell,m)
        for dest,value in zip(slabs,fields,strict=True):
            dest[ix]=value
        pieces.append(cut)
        total.update(doc['stats'])
        total['bytes']+=doc['bytes']
    cnt,runs,ct,hist,fail=slabs
    require(total==cell['stats']and total['states']==FIRST*m,'P29 cell')
    cuts=np.vstack(pieces)
    cuts=cuts[np.lexsort((cuts[:,2],cuts[:,1],cuts[:,0]))]
    i,j,lo,hi=cuts.T
    require(np.all((lo<=hi)&(lo>=0)&(hi<m))and
            np.all((i[:-1]!=i[1:])|(j[:-1]!=j[1:])|(hi[:-1]+1<lo[1:])),'maximal intervals')
    side,row=divmod(i,COUNT)
    def pool(value):
        return np.bincount(i*COLUMNS+j,weights=value,minlength=FIRST*COLUMNS).reshape(FIRST,-1).astype(np.int32)
    require(np.array_equal(cnt,pool(hi-lo+1))and np.array_equal(runs,pool(None)),'rebuilt counts')
    center=np.column_stack([np.zeros(2,np.int32),axis['inside'].cumsum(1,dtype=np.int32)])
    middle=pool(center[side,hi+1]-center[side,lo])
    start=np.zeros_like(cnt,bool)
    stop=np.zeros_like(cnt,bool)
    start[i[lo==0],j[lo==0]]=True
    stop[i[hi==m-1],j[hi==m-1]]=True
    require(np.array_equal(start[:COUNT],stop[COUNT:])and np.array_equal(start[COUNT:],stop[:COUNT]),
            'same orientation boundaries')
    for u,v in (('inside','spare_iso_omit'),('inside_drop','drop_both'),
                ('inside_U_W2','full_U_W2'),('inside_all','full_all'),
                ('inside_drop_U_W2','drop_U_W2'),('inside_drop_all','drop_all')):
        require(np.array_equal(cnt[:,PANEL.index(u)],middle[:,PANEL.index(v)]),'interior '+u)
    tri=(used[0,0]<ident.N)&(IDS[:,0]!=IDS[:,2])&(IDS[:,1]!=IDS[:,2])
    tri=np.tile(tri,2)
    domain,per_span=ident.dedup(key,lookup,cuts,cols)
    distinct=pool(per_span)
    require(np.all(distinct<=cnt)and np.all(distinct<=domain[:,None]),'deduplicated support')
    only_three=tri[:,None]*(cnt-start.astype(np.int32)-stop.astype(np.int32))
    require(np.all(only_three>=0)and np.all(only_three<=cnt),'third arm actually used')
    # Distinct representatives count only W-invariant properties. Keep the trivial
    # columns out of the public table to prevent confusion with comparator-specific tests.
    unique=distinct[:,[PANEL.index(k)for k in BASE]]
    return dict(z=z,used=used,domain=domain,counts=cnt,runs=runs,only_three=only_three,
           middle=middle,unique=unique,cuts=cuts,start=start,stop=stop,control=ct,
           histogram=hist,failed=fail,eligible=tri,mask=ids)


def job(key):
    stamp,base,scan,look,cols,verify,trial=POOL
    start=time.monotonic()
    a=cells(stamp,base,scan,key,look[key],cols)
    proof=None if trial else p.compress(ROOTDIR/(key+'.npz'),a,verify)
    value=dict(files=proof,states=int(len(a['z'])*FIRST),segments=len(a['cuts']),
               representatives=int(a['domain'].sum()),real=int(a['eligible'].sum())*(len(a['z'])-2))
    scores={k:a[k].sum(0)for k in ('counts','runs','only_three','middle','unique')}
    print(key,value['segments'],value['representatives'],round(time.monotonic()-start,2),flush=True)
    return key,value,scores


def reduce(n,verify,trial):
    global POOL
    if trial:
        stamp=run.check()
        base=run_dir(TAG)
        jobs=['H13-CP30','H04-CP48','H03-CP30']
        scan=dict(grid={k:hashfile(base/'cells'/k/'accepted.json')for k in jobs})
    else:
        stamp,base,scan=validation()
        jobs=KEYS
    look,cols,expected=ident.census()
    POOL=stamp,base,scan,look,cols,verify,trial
    try:
        with mp.get_context('fork').Pool(min(n,len(jobs)))as pool:
            res={k:(value,stats)for k,value,stats in pool.imap_unordered(job,jobs)}
    finally:
        POOL=None
    require(len(res)==len(jobs),'all cells')
    if trial:
        return
    summary={k:sum(res[y][1][k]for y in jobs).tolist()for k in next(iter(res.values()))[1]}
    census={k:sum(v[k]for v,_ in res.values())for k in ('states','segments','representatives','real')}
    require(census['states']==run.TOTAL and census['representatives']==expected['all']
         and summary['counts']==[scan['stats'][q]for q in PANEL],'entire sweep')
    receipt=dict(design=spec(stamp),columns=summary,census=census,identities=expected,
                 grid={k:v for k,(v,_)in res.items()})
    s.rs.fixed(ROOTDIR/'accepted.json',receipt,verify)
    print('accepted',verify,census,expected,flush=True)


def read(key,receipt):
    path=ROOTDIR/(key+'.npz')
    require(hashfile(path)==receipt['grid'][key]['files'],'panel '+key)
    with np.load(path,allow_pickle=False)as f:
        return {k:f[k] for k in f.files}


def check():
    stamp,_,scan=validation()
    doc=load(ROOTDIR/'accepted.json')
    require(doc['design']==spec(stamp) and doc['columns']['counts']==[scan['stats'][k]for k in PANEL],
            'P29 reduced signature')
    return doc


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--workers',type=int,default=8)
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    install()
    reduce(args.workers,args.verify,args.smoke)
