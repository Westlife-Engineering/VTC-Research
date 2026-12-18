"""P28. Rebuild per-direction counts and intervals from all signed sweep blocks."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import multiprocessing as mp
import time
import numpy as np
import cp_masks as masks
import cp_run as cr
from cp_run import (cc,cd,cm,DS,V,M,K,ROOT,OUT,TAG,PAIRS,NAMES,s,p,load,run_dir,hashfile,co,pr,
                    require,install,checked_csv,csv_rows,CHUNKS,REF,DIRECTIONS,hf)
PANEL=cc.PANEL
NR=len(PAIRS)
SIDE=cc.DIRECTION
RAW=PANEL.index('raw')
FULL=PANEL.index('spare_iso_omit')
NEW=PANEL.index('new_full')
IMPROVE=PANEL.index('full_improve_H')
BUNDLE=ROOT/'panels'
KEYS=tuple(cr.name(i,j)for i,j in np.ndindex(masks.DIMS))
GRID=None


def check(stamp):
    base=run_dir(TAG)
    art=load(base/'accepted.json')
    require(art['stamp']==stamp and art['run']==base.name and art['inputs']==hashfile(base/'inputs.json')
        and set(art['grid'])==set(KEYS) and art['stats']['states']==cr.TOTAL,'sweep receipts')
    return art


def spec(stamp):
    return dict(stamp=stamp,code=hashfile(__file__),mask=hashfile(masks.DEST/'accepted.json'),
            parent=hashfile(run_dir(TAG)/'accepted.json'),panels=list(PANEL),sides=list(SIDE),
            controls=list(REF),order=list(KEYS),middle_denominator=20)


def ab(stamp,key,expected):
    folder=run_dir(TAG)/'cells'/key
    path=folder/'accepted.json'
    doc=load(path)
    require(hashfile(path)==expected and doc['key']==key and doc['stamp']==stamp
         and set(doc['pieces'])=={str(a)for a,_ in CHUNKS}and
         hashfile(folder/'axes.npz')==doc['axis'],'cell signature')
    with np.load(folder/'axes.npz',allow_pickle=False)as f:
        z=f['joint']
        axes={d:f[d]for d in DS}
    require(np.array_equal(z,np.unique(np.concatenate(list(axes.values())))) and
         np.isposinf(z[-1])and len(z)*2*NR==doc['stats']['states'],'native grids')
    return folder,doc,z,axes


def piece(folder,doc,a,b):
    rec=folder/f'{a:04}.json'
    path=rec.with_suffix('.npz')
    res=load(rec)
    require(hashfile(rec)==doc['pieces'][str(a)]and res['scope']==dict(key=doc['key'],first=a,
       stop=b,stamp=doc['stamp'],axes=doc['axis'],spot=res['scope']['spot'])
       and res['bytes']==path.stat().st_size and hashfile(path)==res['sha256'],'signed block')
    return res,np.load(path,allow_pickle=False)


def support(k,bank):
    a,b=bank['offset'][k:k+2]
    return (bank['id'][a:b].reshape(2,-1),bank['used'][a:b].reshape(2,-1))


def aggregate(f,a,b,m):
    n=b-a
    local={k:f[k] for k in ('line','state','diagnoses','joint_first','joint_values','extra_first',
              'extra_values',V+'_failure',M+'_failure',V+'_retained',M+'_retained')}
    counts,cuts=cc.spans(local,m,a,b)
    require(np.array_equal(counts,f['counts'])and np.array_equal(cuts,f['spans']),'recover all spans')
    diag=local['diagnoses']
    row=local['line'].astype(np.int32)
    state=local['state'].astype(np.int32)
    extra=np.searchsorted(local['extra_first'],row*m+state,side='right')-1
    added=local['extra_values'][extra]
    require(np.array_equal(added[:,3],diag[:,-1]&added[:,2]),'full improvement')
    raw=((a+row%n)+(row//n)*NR).astype(np.int32)
    # All successful raw decisions remain addressable without unpacking the native score cubes.
    checks=np.column_stack((diag,added)).astype(bool)
    flags=np.packbits(checks,axis=-1,bitorder='little').view('<u2').ravel()
    source=local['joint_first'].astype(np.int64)
    labels=local['joint_values'][:,3]
    many=np.diff(source,append=2*n*m)
    control=np.stack([np.bincount((source//m)//n,weights=many*((labels&bit)>0),minlength=2)
                      for bit in cd.ev.BITS],axis=1).astype(np.int32)
    histogram=np.bincount((source//m)//n*25+cd.ev.pop(labels),weights=many,minlength=50).reshape(2,25).astype(np.int32)
    require(np.array_equal(control.sum(1),histogram@np.arange(25)) and
        np.array_equal(histogram[:,24],counts.reshape(2,n,-1)[:,:,RAW].sum(1)),'control incidence')
    omit=[]
    for d,num in ((V,12),(M,15)):
        mask=local[d+'_failure']
        omit.extend(np.bincount(row//n,weights=(mask>>j)&1,minlength=2) for j in range(num))
    failed=np.stack(omit,axis=1).astype(np.int32)
    cuts[:,0]=(a+cuts[:,0]%n)+(cuts[:,0]//n)*NR
    return counts.reshape(2,n,-1),cuts,raw,state,flags,control,histogram,failed


def one(key):
    stamp,bank,manifest,source,verify=GRID
    k=KEYS.index(key)
    folder,doc,z,axes=ab(stamp,key,source[key])
    ids,used=support(k,bank)
    m=len(z)
    active=int(used[0,0])
    require(used.shape==(2,m)and np.all(used.sum(0)==active)and
           int(manifest[k]['trigger'])==active and
           manifest[k]['axis_sha256']==sha256(z.astype('<f8',copy=False).tobytes()).hexdigest(),'trigger axis')
    groups=[]
    stats=Counter()
    for a,b in CHUNKS:
        rec,f=piece(folder,doc,a,b)
        with f:
            arrays=aggregate(f,a,b,m)
        require(all(v==rec['stats'][key]for key,v in zip(PANEL,arrays[0].sum((0,1)),strict=True)),
           'signed block counts')
        groups.append(arrays)
        stats.update(rec['stats'])
        stats['bytes']+=rec['bytes']
    require(stats==doc['stats'],'cell totals')
    stacks=list(zip(*groups,strict=True))
    cnt=np.concatenate(stacks[0],1)
    cuts,line,state,flags=[np.concatenate(v)for v in stacks[1:5]]
    control,histogram,failed=[np.sum(v,axis=0)for v in stacks[5:]]
    cuts=cuts[np.lexsort((cuts[:,2],cuts[:,1],cuts[:,0]))]
    i,j,l,u=cuts.T
    require(np.all((u>=l)&(l>=0)&(u<m))and
        np.all((i[1:]!=i[:-1])|(j[1:]!=j[:-1])|(l[1:]>u[:-1]+1)),'interval inventory')
    side,row=divmod(i,NR)
    keyloc=(side,row,j)
    all_states=np.zeros_like(cnt)
    middle=np.zeros_like(cnt)
    runs=np.zeros_like(cnt)
    np.add.at(all_states,keyloc,u-l+1)
    population=((20*used>=active)&(20*(active-used)>=active))
    prefix=np.column_stack((np.zeros(2,np.int32),population.cumsum(1,dtype=np.int32)))
    np.add.at(middle,keyloc,prefix[side,u+1]-prefix[side,l])
    np.add.at(runs,keyloc,1)
    require(np.array_equal(cnt,all_states)and np.all(middle<=cnt)and len(line)==cnt[:,:,RAW].sum(),'state check')
    gated=np.zeros((2,NR,len(PANEL)),bool)
    fixed=np.zeros_like(gated)
    gated[keyloc]=False
    for x,cond in ((gated,np.where(side==0,l==0,u==m-1)),(fixed,np.where(side==0,u==m-1,l==0))):
        x[side[cond],row[cond],j[cond]]=True
    require(np.array_equal(gated[0],gated[1]) and np.array_equal(fixed[0],fixed[1]) and
        not fixed[:,:,RAW].any() and not gated[:,:,-4:].any(),'two matched endpoints')
    require(np.array_equal(cnt[:,:,NEW],cnt[:,:,FULL]*(~gated[:,:,FULL])) and
           np.array_equal(cnt[:,:,PANEL.index('new24')],cnt[:,:,RAW]*(~gated[:,:,RAW])),'novelty vs H')
    sort=np.argsort(line.astype(np.int64)*m+state)
    cols=dict(axis=z,counts=cnt,runs=runs,middle=middle,cuts=cuts,gated=gated[0],fixed=fixed[0],
          control=control,histogram=histogram,failed=failed,line=line[sort].astype(np.uint16),
          state=state[sort].astype(np.uint16),flags=flags[sort])
    fp=p.compress(BUNDLE/(key+'.npz'),cols,verify)
    return key,fp,len(cuts),cnt.sum((0,1)),middle.sum((0,1))


def reduce(workers,verify,smoke=False):
    global GRID
    install()
    stamp=cr.check()
    bank=masks.read(stamp)
    table=csv_rows(OUT/'masks.csv')
    require(tuple(x['key']for x in table)==KEYS,'table order')
    if smoke:
        jobs=['H03-CP30','H13-CP15','H01-CP01','H03-CP15','H08-CP21']
        source={n:hashfile(run_dir(TAG)/'cells'/n/'accepted.json')for n in jobs}
    else:
        art=check(stamp)
        jobs=KEYS
        source=art['grid']
    GRID=stamp,bank,table,source,verify
    keys={}
    nr=0
    total=np.zeros(len(PANEL),np.int64)
    central=total.copy()
    begin=time.time()
    with mp.get_context('fork').Pool(workers)as pool:
        for i,(key,proof,n,h,u) in enumerate(pool.imap_unordered(one,jobs),1):
            keys[key]=proof
            nr+=n
            total+=h
            central+=u
            if i==1 or i%50==0 or i==len(jobs):
                print(i,key,nr,total[RAW],total[FULL],total[IMPROVE],round(time.time()-begin,1),flush=True)
    if not smoke:
        require(all(total[j]==art['stats'][k] for j,k in enumerate(PANEL)) and cr.check()==stamp,'P28 totals')
        s.rs.fixed(BUNDLE/'accepted.json',dict(spec=spec(stamp),files=keys,segments=nr,
              total=total.tolist(),central=central.tolist()),verify)
    print('middle',dict(zip(PANEL,central,strict=True)),flush=True)


def read(key,meta):
    path=BUNDLE/(key+'.npz')
    require(hashfile(path)==meta['files'][key],'reduced panel')
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k]for k in f.files}


if __name__=='__main__':
    arg=ArgumentParser()
    arg.add_argument('--workers',type=int,default=9)
    arg.add_argument('--smoke',action='store_true')
    arg.add_argument('--verify',action='store_true')
    q=arg.parse_args()
    reduce(q.workers,q.verify,q.smoke)
